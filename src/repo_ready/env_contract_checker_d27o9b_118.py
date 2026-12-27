"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvEntry`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- entries are ``KEY=value`` with an optional leading ``export``;
- values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t``);
- an inline comment starts with ``#`` after whitespace (or right after a
  closing quote) and may carry a type annotation ``# type: int``, where the
  type is one of ``int``, ``bool``, ``url`` or ``secret``;
- every documented key is required unless its inline comment contains the
  word ``optional`` (``# type: int, optional``).

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming only the line number, so placeholder values never leak into errors.

Diagnostics
-----------
- ``missing_key``: a required key absent from the candidate mapping;
- ``extra_key``: a candidate key the contract does not document;
- ``type_mismatch``: a value that does not match the annotated type.

Values in diagnostic messages are shown masked as ``"****"`` when the key is
annotated ``secret`` or its name looks sensitive (``PASSWORD``, ``TOKEN``,
``SECRET``, ``KEY``, ...).  Extra keys never include their value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|TOKEN|CREDENTIAL|PRIVATE|AUTH|(^|_)KEY($|_)|APIKEY|DSN)",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}

_KIND_ORDER = {"missing_key": 0, "extra_key": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: Optional[str]
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)

    def __repr__(self) -> str:
        default = MASK if self.sensitive else repr(self.default)
        return (
            f"EnvEntry(name={self.name!r}, default={default}, type={self.type!r}, "
            f"required={self.required!r}, line={self.line!r})"
        )


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics, masking it when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_quoted(rest: str, lineno: int) -> tuple:
    quote = rest[0]
    chars: List[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == quote:
            return "".join(chars), rest[i + 1 :]
        if quote == '"' and ch == "\\" and i + 1 < len(rest):
            nxt = rest[i + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            i += 2
            continue
        chars.append(ch)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> tuple:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, tail = _parse_quoted(rest, lineno)
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: Dict[str, EnvEntry] = {}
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
        if key in entries:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unsupported type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            name=key,
            default=value,
            type=value_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return entries


def _is_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(parts.netloc)


def _type_error(value_type: Optional[str], value: str) -> Optional[str]:
    """Return a description of why ``value`` fails ``value_type``, if it does."""
    if value_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if value_type == "url" and not _is_url(value.strip()):
        return "expected a URL with scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    contract: Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``candidate`` against ``contract``; return sorted diagnostics."""
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    diagnostics: List[Diagnostic] = []
    for name, entry in contract.items():
        if name not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic("missing_key", name, "required key is not set")
                )
            continue
        value = candidate[name]
        problem = _type_error(entry.type, value)
        if problem is not None:
            shown = mask_value(value, entry.sensitive)
            diagnostics.append(
                Diagnostic("type_mismatch", name, f"{problem} ({entry.type}), got {shown}")
            )
    for name in candidate:
        if name not in contract:
            diagnostics.append(
                Diagnostic("extra_key", name, "key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda d: (_KIND_ORDER[d.kind], d.key))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line; ``"OK"`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(d) for d in diagnostics)
