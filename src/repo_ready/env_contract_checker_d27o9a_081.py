"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) against them, returning an :class:`EnvContractReport` whose
findings are sorted by key and kind:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a documented key whose value does not match its type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting the
``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  A ``#`` preceded by whitespace
after a bare value, or anywhere after a closing quote, starts an inline
comment, which may carry annotations:

- ``type: <name>`` where ``<name>`` is ``str`` (the default), ``int``,
  ``bool``, ``url`` or ``secret``;
- ``optional``: the key may be absent from the candidate.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the offending line number.

Masking
-------
Values of keys annotated ``type: secret`` or whose name looks sensitive (it
contains ``SECRET``, ``TOKEN``, ``PASSWORD``, ``PASSWD``, ``PWD``, ``KEY``,
``APIKEY``, ``CREDENTIAL(S)``, ``PRIVATE``, ``AUTH``, ``SESSION``, ``COOKIE``,
``SALT`` or ``DSN`` as an underscore-separated word, case-insensitively) are
replaced by :data:`MASK` in every finding message, so raw secret values never
appear in diagnostics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvContractReport",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive",
    "parse_env_example",
]

MASK = "<redacted>"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]\w*)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"(?:^|_)(?:SECRET|TOKEN|PASSWORD|PASSWD|PWD|KEY|APIKEY|CREDENTIALS?|PRIVATE"
    r"|AUTH|SESSION|COOKIE|SALT|DSN)(?:_|$)",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str = field(repr=False)
    type: str = "str"
    required: bool = True
    line: int = 0


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted findings of :func:`check_env_contract`."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def keys(self, kind: str) -> list[str]:
        """Return the keys of all findings of ``kind``, in report order."""
        return [finding.key for finding in self.findings if finding.kind == kind]

    def render(self) -> str:
        """Return a human-readable, masked summary of the report."""
        if self.ok:
            return "env contract OK"
        return "\n".join(str(finding) for finding in self.findings)


def is_sensitive(name: str, spec: EnvVarSpec | None = None) -> bool:
    """Return whether the value of ``name`` must be masked in diagnostics."""
    return (spec is not None and spec.type == "secret") or bool(_SENSITIVE_RE.search(name))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {number}: expected KEY=value, got {raw.strip()!r}")
        if name in specs:
            raise ValueError(f"line {number}: duplicate key {name!r}")
        default, comment = _split_value(rest.lstrip(), number)
        specs[name] = EnvVarSpec(
            name=name,
            default=default,
            type=_annotated_type(comment, number),
            required=not _OPTIONAL_RE.search(comment),
            line=number,
        )
    return specs


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> EnvContractReport:
    """Validate ``env`` against ``contract`` (``.env.example`` text or parsed specs).

    Undocumented keys are reported unless ``allow_extra`` is true.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(EnvFinding("missing", name, "required key is not set"))
            continue
        value = _require_str(name, env[name])
        if not _matches_type(spec.type, value):
            shown = _display(name, value, spec)
            findings.append(
                EnvFinding("type_mismatch", name, f"expected {spec.type}, got {shown}")
            )
    if not allow_extra:
        for name in env:
            if name not in specs:
                shown = _display(name, _require_str(name, env[name]), None)
                findings.append(
                    EnvFinding("extra", name, f"undocumented key (value {shown})")
                )
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return EnvContractReport(tuple(findings))


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into the unquoted value and its inline comment."""
    if rest[:1] == "'":
        end = rest.find("'", 1)
        if end < 0:
            raise ValueError(f"line {number}: unterminated single-quoted value")
        return rest[1:end], _trailing_comment(rest[end + 1 :], number)
    if rest[:1] == '"':
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == "\\" and index + 1 < len(rest) and rest[index + 1] in _ESCAPES:
                chars.append(_ESCAPES[rest[index + 1]])
                index += 2
                continue
            if char == '"':
                return "".join(chars), _trailing_comment(rest[index + 1 :], number)
            chars.append(char)
            index += 1
        raise ValueError(f"line {number}: unterminated double-quoted value")
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.rstrip(), ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _trailing_comment(tail: str, number: int) -> str:
    tail = tail.strip()
    if not tail:
        return ""
    if not tail.startswith("#"):
        raise ValueError(f"line {number}: unexpected text after quoted value")
    return tail[1:]


def _annotated_type(comment: str, number: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str"
    type_name = match.group(1).lower()
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"line {number}: unsupported type {match.group(1)!r}")
    return type_name


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"value of {name!r} must be a string, got {type(value).__name__}")
    return value


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(_URL_SCHEME_RE.fullmatch(parts.scheme)) and bool(parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def _display(name: str, value: str, spec: EnvVarSpec | None) -> str:
    return MASK if is_sensitive(name, spec) else repr(value)
