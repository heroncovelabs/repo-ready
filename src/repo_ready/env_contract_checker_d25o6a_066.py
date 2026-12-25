"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of
:class:`EnvVarSpec`; :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it and returns a sorted list of
:class:`EnvFinding`:

- ``missing``: a required key that the candidate does not define;
- ``extra``: a candidate key that the example does not document;
- ``type_mismatch``: a value that does not match the annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\"``, ``\\\\`` and
``\\n`` escapes are decoded); a ``#`` inside quotes is part of the value.  A
trailing comment, introduced by ``#`` after a quoted value or by whitespace
followed by ``#`` after a bare value, may carry annotations:

- ``type: int|bool|url|secret`` sets the expected type (default: any string);
- the word ``optional`` marks the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming only the line number, never the line content.

Masking
-------
Values of keys annotated ``type: secret`` or whose name looks sensitive (see
:data:`SENSITIVE_NAME_PATTERN`) are replaced by :data:`MASK` in every finding
message, so raw secrets never reach diagnostic output.  Example defaults are
excluded from :class:`EnvVarSpec` ``repr`` for the same reason.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SENSITIVE_NAME_PATTERN",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")
SENSITIVE_NAME_PATTERN = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|COOKIE|SALT|SIGNING",
    re.IGNORECASE,
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: Optional[str] = None
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return SENSITIVE_NAME_PATTERN.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(text: str, lineno: int) -> Tuple[str, str]:
    chars: List[str] = []
    i = 1
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            nxt = text[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        if ch == '"':
            return "".join(chars), text[i + 1 :]
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(text: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing comment)``."""
    stripped = text.strip()
    if stripped.startswith('"'):
        value, rest = _parse_double_quoted(stripped, lineno)
    elif stripped.startswith("'"):
        end = stripped.find("'", 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, rest = stripped[1:end], stripped[end + 1 :]
    else:
        # Search the unstripped text so ``KEY= # note`` is a comment but
        # ``KEY=#fff`` is a value.
        match = re.search(r"\s#", text)
        if match is None:
            return stripped, ""
        return text[: match.start()].strip(), text[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
            default=value,
        )
    return specs


def _type_error(var_type: Optional[str], value: str) -> Optional[str]:
    """Return why ``value`` does not match ``var_type``, or ``None``."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not (parts.scheme and parts.netloc):
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[EnvFinding]:
    """Validate ``candidate`` against ``specs``; findings sorted by key and kind."""
    findings: List[EnvFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"{name}: value must be a string")
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding("type_mismatch", name, f"{name}: {reason}, got {shown}")
            )
    for name in candidate:
        if name not in specs:
            findings.append(
                EnvFinding("extra", name, f"{name}: key is not documented in .env.example")
            )
    return sorted(findings, key=lambda f: (f.key, f.kind))


def format_findings(findings: List[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{f.kind}: {f.message}" for f in findings)
