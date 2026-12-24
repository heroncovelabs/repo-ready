"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted tuple of :class:`Diagnostic`;
:func:`format_diagnostics` renders them as text.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- an entry is ``KEY=value``, optionally prefixed with ``export``;
- values may be bare, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes);
- a trailing comment starts with ``#`` after a quoted value, or with ``#``
  preceded by whitespace after a bare value;
- the trailing comment may carry an annotation ``type: int|bool|url|secret``
  and the word ``optional``, e.g. ``PORT=8080  # type: int, optional``.

Every documented key is required unless annotated ``optional``.  Malformed
lines, invalid key names, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Diagnostics and masking
-----------------------
``missing`` reports a required key absent from the candidate, ``undocumented``
a candidate key the contract does not declare, and ``type_mismatch`` a value
that does not satisfy its annotated type.  Diagnostics only ever hold a
display form of a value: values of ``secret``-annotated keys and of keys with a
sensitive-looking name (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) are replaced
by :data:`MASK`, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"
TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"\s#")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_NAME_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|SESSION|COOKIE|SALT|SIGNATURE|DSN",
    re.IGNORECASE,
)
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
_CODE_ORDER = {"missing": 0, "undocumented": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # Example values may themselves be secrets; keep them out of reprs.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``value`` is already masked where needed."""

    code: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret."""
    return _SENSITIVE_NAME_RE.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return the display form of ``value``: :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(text: str, lineno: int) -> tuple[str, str]:
    """Parse ``text`` after an opening ``"``; return (value, remainder)."""
    chars: list[str] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        if char == '"':
            return "".join(chars), text[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment)."""
    if rest.startswith('"'):
        value, remainder = _parse_double_quoted(rest[1:], lineno)
    elif rest.startswith("'"):
        end = rest.find("'", 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated single-quoted value")
        value, remainder = rest[1:end], rest[end + 1 :]
    else:
        match = _INLINE_COMMENT_RE.search(rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    remainder = remainder.strip()
    if remainder and not remainder.startswith("#"):
        raise ValueError(f"line {lineno}: unexpected text after quoted value")
    return value, remainder[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {lineno}: expected KEY=value")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: invalid key name {key!r}")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest.strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        kind = type_match.group(1).lower() if type_match else "str"
        if kind not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {kind!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=kind,
            required=_OPTIONAL_RE.search(comment) is None,
            line=lineno,
            default=value,
        )
    return specs


def _matches_type(value: str, kind: str) -> bool:
    if kind == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if kind == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if kind == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if kind == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> tuple[Diagnostic, ...]:
    """Validate ``candidate`` against ``specs``; return sorted diagnostics."""
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                Diagnostic(
                    "undocumented",
                    name,
                    "key is not documented in .env.example",
                    # Undocumented values have no known type: always mask.
                    MASK,
                )
            )
    return tuple(sorted(diagnostics, key=lambda d: (d.key, _CODE_ORDER[d.code])))


def format_diagnostics(diagnostics: tuple[Diagnostic, ...] | list[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
