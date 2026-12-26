"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`;
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it and returns a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be wrapped in single or double quotes; anything after the closing
  quote must be whitespace or a comment.  Unquoted values end at the first
  ``#`` preceded by whitespace.
- A trailing comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``, e.g. ``PORT=8080  # type: int optional``.  Keys are required
  unless marked ``optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the offending line number.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value that does not match its annotated
type).  The value of any key annotated ``secret`` or whose name looks sensitive
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) is replaced by :data:`MASK` in every
message, so raw secrets never reach logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    key: str
    example: str = field(repr=False)
    type: Optional[str] = None
    required: bool = True
    line: int = 0

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True, order=True)
class Diagnostic:
    """A single contract violation; ``message`` never holds a secret value."""

    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a secret."""
    return bool(_SENSITIVE_RE.search(key))


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        value, tail = rest[1:end], rest[end + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into an ordered ``{key: EnvSpec}`` mapping."""
    specs: Dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(match.group("rest"), lineno)
        type_match = _TYPE_RE.search(comment)
        type_ = type_match.group("type").lower() if type_match else None
        if type_ is not None and type_ not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_!r} for {key!r}")
        specs[key] = EnvSpec(
            key=key,
            example=value,
            type=type_,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return specs


def _matches_type(value: str, type_: str) -> bool:
    if type_ == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if type_ == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_ == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    return value != ""  # secret: any non-empty value


def _show(value: str, secret: bool) -> str:
    return MASK if secret else repr(value)


def check_env_contract(
    spec: Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``candidate`` against ``spec``; return diagnostics sorted by key."""
    diagnostics: List[Diagnostic] = []
    for key, entry in spec.items():
        if key not in candidate:
            if entry.required:
                diagnostics.append(
                    Diagnostic(key, "missing", "required key is not set")
                )
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"value for {key!r} must be a string")
        if entry.type is None or (value == "" and not entry.required):
            continue
        if not _matches_type(value, entry.type):
            diagnostics.append(
                Diagnostic(
                    key,
                    "type_mismatch",
                    f"expected {entry.type}, got {_show(value, entry.secret)}",
                )
            )
    for key in candidate:
        if key not in spec:
            value = candidate[key]
            diagnostics.append(
                Diagnostic(
                    key,
                    "extra",
                    f"undocumented key (value {_show(value, is_sensitive_name(key))})",
                )
            )
    return sorted(diagnostics)


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line; an empty list renders as ``"OK"``."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
