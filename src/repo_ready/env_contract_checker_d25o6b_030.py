"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into ``EnvSpec``
entries. Supported syntax:

- blank lines and full-line comments (``# ...``);
- an optional ``export`` prefix, ``KEY=value`` pairs, and quoted values
  (``"..."`` or ``'...'``; ``#`` inside quotes is literal);
- inline comments after unquoted or quoted values;
- inline type annotations ``# type: int|bool|url|secret``, and ``# optional``
  to mark an empty entry as not required.

A key is required unless its example value is empty or it carries
``# optional``. A key is secret when it is annotated ``secret`` or its name
looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...).

``validate_env_contract(spec, candidate)`` compares a candidate mapping with
the spec and reports missing required keys, extra undocumented keys, and type
mismatches. Diagnostics never contain raw values of secret or sensitive keys:
such values are rendered as ``MASK``. Output is deterministic (sorted keys).
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractError",
    "EnvContractReport",
    "EnvSpec",
    "TypeMismatch",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env_contract",
]

MASK = "***"
TYPES = ("int", "bool", "url", "secret")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "session",
    "token",
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.\-]*")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_TYPE_ANNOTATION_RE = re.compile(r"(?:^|\s)type\s*:\s*(\S+)", re.IGNORECASE)
_OPTIONAL_ANNOTATION_RE = re.compile(r"(?:^|\s)optional(?:\s|$)", re.IGNORECASE)


class EnvContractError(ValueError):
    """Raised for malformed ``.env.example`` content.

    Messages cite line numbers and key names only, never raw values.
    """


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    line: int
    required: bool = True
    type_name: str | None = None
    secret: bool = False


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its documented type.

    ``shown`` is the masked rendering of the value (``MASK`` for secrets).
    """

    name: str
    expected: str
    shown: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of validating a candidate mapping against an ``EnvSpec`` list."""

    missing_required: tuple[str, ...] = ()
    extra_undocumented: tuple[str, ...] = ()
    type_mismatches: tuple[TypeMismatch, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not (self.missing_required or self.extra_undocumented or self.type_mismatches)

    def render(self) -> str:
        """Return a deterministic, value-free text summary of the findings."""
        if self.ok:
            return "env contract: ok"
        lines = ["env contract: violations found"]
        lines.extend(f"missing required: {name}" for name in self.missing_required)
        lines.extend(f"extra undocumented: {name}" for name in self.extra_undocumented)
        lines.extend(f"type mismatch: {m.name} expected {m.expected}, got {m.shown}" for m in self.type_mismatches)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return the displayable form of ``value`` for variable ``name``.

    Secret-annotated or sensitive-named values are always masked; other values
    are shown quoted so that whitespace and empty strings are visible.
    """
    if secret or is_sensitive_name(name):
        return MASK
    return repr(value)


def _split_value(rest: str, line_no: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, inline comment or None)."""
    stripped = rest.lstrip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        i = 1
        chars: list[str] = []
        while i < len(stripped):
            ch = stripped[i]
            if ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] in (quote, "\\"):
                chars.append(stripped[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        trailing = stripped[i + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
        comment = trailing[1:] if trailing else None
        return "".join(chars), comment

    match = re.search(r"(?:^|\s)#", rest)
    if match:
        value = rest[: match.start()].strip()
        comment = rest[match.end() :]
    else:
        value = rest.strip()
        comment = None
    return value, comment


def parse_env_example(text: str) -> list[EnvSpec]:
    """Parse ``.env.example`` text into ``EnvSpec`` entries in file order.

    Raises ``EnvContractError`` on malformed lines, unknown type annotations,
    or duplicate keys.
    """
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, eq, rest = line.partition("=")
        name = name.strip()
        if not eq or not _KEY_RE.fullmatch(name):
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        if name in seen:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")
        seen.add(name)

        value, comment = _split_value(rest, line_no)
        type_name: str | None = None
        optional = False
        if comment is not None:
            type_match = _TYPE_ANNOTATION_RE.search(comment)
            if type_match:
                type_name = type_match.group(1).lower()
                if type_name not in TYPES:
                    raise EnvContractError(f"line {line_no}: unknown type annotation for {name}")
            optional = _OPTIONAL_ANNOTATION_RE.search(comment) is not None

        specs.append(
            EnvSpec(
                name=name,
                line=line_no,
                required=not optional and value == "",
                type_name=type_name,
                secret=type_name == "secret" or is_sensitive_name(name),
            )
        )
    return specs


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def validate_env_contract(spec: list[EnvSpec], candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` with ``spec`` and report every violation.

    Empty values count as absent for required keys. Empty optional values are
    not type-checked. Keys in ``candidate`` that are not documented are reported
    by name only.
    """
    documented = {entry.name: entry for entry in spec}

    missing = sorted(
        entry.name
        for entry in spec
        if entry.required and candidate.get(entry.name, "") == ""
    )
    extra = sorted(key for key in candidate if key not in documented)

    # Values of secret or sensitive keys are masked wherever they would be
    # displayed, including when copied verbatim into another key.
    secret_values = {
        candidate[key]
        for key in candidate
        if candidate[key] != "" and (is_sensitive_name(key) or (key in documented and documented[key].secret))
    }

    mismatches: list[TypeMismatch] = []
    for entry in sorted(spec, key=lambda e: e.name):
        value = candidate.get(entry.name)
        if not entry.type_name or not value:
            continue
        if not _matches_type(entry.type_name, value):
            shown = MASK if value in secret_values else mask_value(entry.name, value, entry.secret)
            mismatches.append(TypeMismatch(name=entry.name, expected=entry.type_name, shown=shown))

    return EnvContractReport(
        missing_required=tuple(missing),
        extra_undocumented=tuple(extra),
        type_mismatches=tuple(mismatches),
    )
