"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning sorted :class:`EnvFinding` records.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single
quoted (taken literally) or double quoted (``\\\\``, ``\\"`` and ``\\n``
escapes are honoured); an unquoted value ends at a ``#`` that starts it or
follows whitespace, so ``KEY= # type: secret`` documents an empty value.
The trailing comment may carry annotations:

- ``type: int``, ``type: bool``, ``type: url`` or ``type: secret`` declares
  the value type (default: any string);
- ``optional`` marks the key as not required (default: required).

For example ``PORT=8080  # type: int, optional``.  A malformed line, an
unterminated quote, an unknown type or a duplicate key raises
:class:`ValueError` naming the 1-based line number.

Findings
--------
Each finding has a ``kind`` (one of :data:`KINDS`), the ``key`` concerned and a
``message``.  Findings are sorted by key, then kind.  Values of keys annotated
``type: secret`` or whose name looks sensitive (see :func:`is_sensitive_name`)
are replaced by :data:`MASK` in every message, so raw secrets never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Finding kinds, in report order for a given key.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement shown instead of a sensitive value; it does not reveal length.
MASK = "******"

_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASS(?:PHRASE)?$|PWD|TOKEN|API_?KEY|ACCESS_?KEY"
    r"|PRIVATE|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|SIGNING|(?:^|_)KEY$",
    re.IGNORECASE,
)
_ESCAPES = {"\\": "\\", '"': '"', "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key; ``type`` is one of :data:`TYPES` or ``None``."""

    name: str
    type: str | None = None
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never holds a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, spec: EnvSpec | None = None) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    if (spec is not None and spec.type == "secret") or is_sensitive_name(name):
        return MASK
    return repr(value)


def _parse_double_quoted(rest: str, lineno: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 0
    while index < len(rest):
        char = rest[index]
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        if char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split ``raw`` into ``(value, trailing comment text)``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], lineno)
    elif raw.startswith("'"):
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for {name}")
        specs[name] = EnvSpec(
            name=name,
            type=value_type,
            required=not _OPTIONAL_RE.search(comment),
            default=value,
            line=lineno,
        )
    return specs


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLEANS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec] | str, env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against ``specs`` (or ``.env.example`` text).

    Reports required keys absent from ``env``, keys in ``env`` that the
    contract does not document, and values that do not match their type.
    """
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding(MISSING, name, f"{name} is required but not set")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    name,
                    f"{name}={shown} is not a valid {spec.type}",
                )
            )
    for name in env:
        if name not in specs:
            findings.append(
                EnvFinding(EXTRA, name, f"{name} is set but not documented")
            )
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return findings


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line; no findings give ``""``."""
    return "\n".join(str(finding) for finding in findings)
