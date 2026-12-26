"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example a copy of
``os.environ``) against them, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys must be
  shell-style names (``[A-Za-z_][A-Za-z0-9_]*``).
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  Double-quoted values understand ``\\"``, ``\\\\`` and ``\\n`` escapes.
  For an unquoted value, a ``#`` preceded by whitespace starts a comment.
- The trailing comment may carry ``type: int``, ``type: bool``, ``type: url``,
  ``type: secret`` or ``type: str`` (the default), and the word ``optional`` to
  mark a key that may be absent.  Every other key is required.

Findings
--------
:func:`check_env_contract` reports, sorted by kind (in :data:`KINDS` order) and
then key:

- ``missing_key``: a required key absent from the candidate;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not match its annotated type.

Masking
-------
Values of ``type: secret`` keys and of keys whose name looks sensitive (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every message, so raw
secrets never reach diagnostic output.  :class:`EnvVarSpec` also keeps its
example value out of ``repr``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "mask_value",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; fixed so it leaks no length.
MASK = "******"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` so a spec
    can be logged without leaking it.
    """

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``message`` never contains an unmasked secret."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Return a plain-text report, one finding per line."""
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{finding.kind}] {finding.message}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_KEY``...)."""
    parts = name.upper().split("_")
    return any(part in _SENSITIVE_PARTS for part in parts)


def mask_value(value: str, secret: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when ``secret``."""
    return MASK if secret else repr(value)


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into the unquoted value and what follows."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            following = rest[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated {quote} quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, tail = _parse_quoted(rest, line_no)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a line without ``=``, an invalid key, a duplicate key,
            an unterminated quote or an unknown ``type:`` annotation.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep:
            raise ValueError(f"line {line_no}: expected KEY=value")
        if not _KEY.fullmatch(name):
            raise ValueError(f"line {line_no}: invalid key {name!r}")
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(rest, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        var_type = annotation.group(1).lower() if annotation else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=_OPTIONAL.search(comment) is None,
            default=value,
            line=line_no,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _is_url(value: str) -> bool:
    parts = urlsplit(value)
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if var_type == "url":
        return _is_url(value.strip())
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime environment mapping of key to string value.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvContractFinding(MISSING_KEY, name, f"required key {name!r} is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.secret)
            findings.append(
                EnvContractFinding(
                    TYPE_MISMATCH,
                    name,
                    f"key {name!r} expects {spec.type}, got {shown}",
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(candidate[name], is_sensitive_name(name))
            findings.append(
                EnvContractFinding(
                    EXTRA_KEY,
                    name,
                    f"key {name!r} is not documented in .env.example (value {shown})",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
