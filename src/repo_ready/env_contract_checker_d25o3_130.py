"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`ContractFinding`:

- ``missing``: a required key that the mapping does not contain;
- ``extra``: a key the mapping contains but the contract does not document;
- ``type_mismatch``: a value that does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and
``\\n`` escapes are understood).  A ``#`` starts an inline comment when it
follows a closing quote or begins a bare value or follows whitespace in it.

An inline comment may carry an annotation::

    PORT=8000            # type: int
    DEBUG="false"        # type: bool
    API_URL=https://x.io # type: url
    DB_PASSWORD=         # type: secret
    SENTRY_DSN=          # type: url optional

The type is one of ``str`` (the default), ``int``, ``bool``, ``url`` and
``secret``.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``secret`` or whose
name looks sensitive (see :func:`is_sensitive`); such values are rendered as
:data:`MASK`.  Example values from the contract are kept out of ``repr``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS = (MISSING, EXTRA, TYPE_MISMATCH)

TYPES = ("str", "int", "bool", "url", "secret")
MASK = "***"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "AUTH",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)
_SENSITIVE_SUFFIXES = ("APIKEY", "PASSWORD", "SECRET", "TOKEN")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` contract."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return is_sensitive(self.name, self.type)


@dataclass(frozen=True, order=True)
class ContractFinding:
    """A single contract violation; ``message`` is already masked."""

    key: str
    kind: str
    message: str


def is_sensitive(name: str, type_: str = "str") -> bool:
    """Return whether values of ``name`` must be masked in diagnostics."""
    if type_ == "secret":
        return True
    words = [word for word in re.split(r"[^A-Z0-9]+", name.upper()) if word]
    return any(
        word in _SENSITIVE_WORDS or word.endswith(_SENSITIVE_SUFFIXES)
        for word in words
    )


def mask_value(name: str, value: str, type_: str = "str") -> str:
    """Return ``value`` quoted for display, or :data:`MASK` if sensitive."""
    return MASK if is_sensitive(name, type_) else repr(value)


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {number}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key}")
        example, comment = _split_value(rest.lstrip(), number)
        specs[key] = _build_spec(key, example, comment, number)
    return specs


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ("'", '"'):
        value, tail = _read_quoted(rest, number)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.rstrip(), ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _read_quoted(rest: str, number: int) -> tuple[str, str]:
    """Read a quoted value starting at ``rest[0]``; return it and the tail."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in _ESCAPES:
            chars.append(_ESCAPES[rest[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {number}: unterminated quoted value")


def _build_spec(key: str, example: str, comment: str, number: int) -> EnvVarSpec:
    match = _TYPE_RE.search(comment)
    type_ = match.group(1).lower() if match else "str"
    if type_ not in TYPES:
        raise ValueError(f"line {number}: unknown type {type_!r} for {key}")
    return EnvVarSpec(
        name=key,
        type=type_,
        required=_OPTIONAL_RE.search(comment) is None,
        line=number,
        example=example,
    )


def _matches_type(value: str, type_: str) -> bool:
    if type_ == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if type_ == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_ == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_ == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[ContractFinding]:
    """Compare ``env`` with ``contract`` (``.env.example`` text or parsed specs).

    Optional keys that are absent or empty are not type-checked.  Findings are
    sorted by key, then kind.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[ContractFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    ContractFinding(
                        name, MISSING, f"missing required key {name} (type: {spec.type})"
                    )
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not spec.required and value == "":
            continue
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec.type)
            findings.append(
                ContractFinding(
                    name, TYPE_MISMATCH, f"{name}: expected {spec.type}, got {shown}"
                )
            )
    for name in env:
        if name not in specs:
            findings.append(ContractFinding(name, EXTRA, f"undocumented key {name}"))
    return sorted(findings)


def format_findings(findings: list[ContractFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    if not findings:
        return "environment matches contract"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
