"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example(text)`` reads ``.env.example`` content into
``EnvVarSpec`` records:

- blank lines and ``#`` comment lines are ignored; ``export KEY=...`` is accepted;
- values may be bare, ``"double quoted"`` (with ``\\"`` and ``\\\\`` escapes) or
  ``'single quoted'``; an unquoted value ends at an inline `` #`` comment;
- an inline ``# type: int|bool|url|secret`` comment annotates the variable type;
- an empty bare value (``KEY=``) means the variable is *required*; a quoted
  empty value (``KEY=""``) is an explicit optional default; a ``# required`` or
  ``# optional`` comment overrides both.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
(for example the runtime environment) with the template and reports:

- missing required keys (absent or empty);
- extra keys that the template does not document;
- type mismatches for present, non-empty values.

Secret values are never reported.  A variable is secret when it is annotated
``type: secret`` or its name contains a sensitive fragment (``secret``,
``password``, ``token``, ...); every diagnostic shows such values as
``MASK`` and template default values are never rendered at all.  Output is
sorted and deterministic, and only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ENV_TYPES",
    "EnvExampleError",
    "EnvVarSpec",
    "TypeIssue",
    "ContractReport",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
]

MASK = "***"
ENV_TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("apikey", "accesskey", "credential", "passwd", "password", "privatekey", "secret", "token")

_KEY_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_ANNOTATION = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)\b", re.IGNORECASE)
_REQUIRED_TAG = re.compile(r"#\s*(required|optional)\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line; the message names the line, never a value."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented by the template."""

    name: str
    line: int
    type: str | None
    required: bool
    secret: bool


@dataclass(frozen=True)
class TypeIssue:
    """A present value that does not match its declared type; ``shown`` is already masked when secret."""

    key: str
    expected: str
    shown: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted result of :func:`check_env_contract`."""

    missing_required: tuple[str, ...]
    extra_undocumented: tuple[str, ...]
    type_errors: tuple[TypeIssue, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing_required or self.extra_undocumented or self.type_errors)

    def render(self) -> str:
        """Human-readable diagnostics; raw secret values never appear."""
        if self.ok:
            return "env contract OK"
        lines = [f"missing required: {key}" for key in self.missing_required]
        lines += [f"extra undocumented: {key}" for key in self.extra_undocumented]
        lines += [f"type error: {i.key} expected {i.expected}, got {i.shown}" for i in self.type_errors]
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when a variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _parse_value(raw: str, lineno: int) -> tuple[str, str, bool]:
    """Split the text after ``=`` into (value, comment_text, quoted)."""
    text = raw.lstrip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        out: list[str] = []
        i = 1
        while i < len(text):
            ch = text[i]
            if quote == '"' and ch == "\\" and i + 1 < len(text) and text[i + 1] in ('"', "\\"):
                out.append(text[i + 1])
                i += 2
                continue
            if ch == quote:
                return "".join(out), text[i + 1 :], True
            out.append(ch)
            i += 1
        raise EnvExampleError(f"line {lineno}: unterminated quoted value")
    hash_at = re.search(r"(?:^|\s)#", text)
    if hash_at:
        return text[: hash_at.start()].rstrip(), text[hash_at.start() :], False
    return text.rstrip(), "", False


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into a mapping of variable name to spec."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip().lstrip("\ufeff")
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_LINE.match(stripped)
        if not match:
            raise EnvExampleError(f"line {lineno}: not a KEY=value line")
        name, rest = match.group(1), match.group(2)
        if name in specs:
            raise EnvExampleError(f"line {lineno}: duplicate key {name}")
        value, comment, quoted = _parse_value(rest, lineno)

        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in ENV_TYPES:
            raise EnvExampleError(f"line {lineno}: unknown type annotation {type_match.group(1)!r}")

        tag = _REQUIRED_TAG.search(comment)
        if tag:
            required = tag.group(1).lower() == "required"
        else:
            required = value == "" and not quoted

        secret = var_type == "secret" or is_sensitive_name(name)
        specs[name] = EnvVarSpec(name=name, line=lineno, type=var_type, required=required, secret=secret)
    return specs


def _is_int(value: str) -> bool:
    return _INT.fullmatch(value) is not None


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_WORDS


def _is_url(value: str) -> bool:
    if any(ch.isspace() for ch in value):
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return bool(_URL_SCHEME.fullmatch(parts.scheme)) and bool(parts.netloc)


_VALIDATORS: dict[str, Callable[[str], bool]] = {
    "int": _is_int,
    "bool": _is_bool,
    "url": _is_url,
    "secret": lambda value: True,  # any non-empty value is acceptable for a secret
}


def _display(spec: EnvVarSpec | None, value: str) -> str:
    if spec is None or spec.secret:
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a candidate environment mapping with ``.env.example`` text."""
    specs = parse_env_example(example_text)

    missing: list[str] = []
    for name in sorted(specs):
        spec = specs[name]
        if spec.required and not candidate.get(name, ""):
            missing.append(name)

    extra = sorted(key for key in candidate if key not in specs)

    type_errors: list[TypeIssue] = []
    for name in sorted(specs):
        spec = specs[name]
        value = candidate.get(name)
        if spec.type is None or not value:
            continue
        if not _VALIDATORS[spec.type](value):
            type_errors.append(TypeIssue(key=name, expected=spec.type, shown=_display(spec, value)))

    return ContractReport(
        missing_required=tuple(missing),
        extra_undocumented=tuple(extra),
        type_errors=tuple(type_errors),
    )
