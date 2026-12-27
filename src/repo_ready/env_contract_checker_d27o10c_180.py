"""Deterministic ``.env.example`` versus runtime environment contract checker.

``parse_env_example(text)`` reads a ``.env.example`` template and returns a
mapping of key name to :class:`EnvSpec`:

- blank lines and full-line ``#`` comments are ignored; an optional leading
  ``export `` is accepted;
- ``KEY=value``, ``KEY="value"`` and ``KEY='value'`` are supported (double
  quotes honour ``\\"`` and ``\\\\`` escapes);
- an empty value (``KEY=``) marks the key as *required*; a non-empty value is
  an optional key whose value is its default;
- an inline ``# type: int|bool|url|secret`` annotation after the value sets the
  expected type. Any other inline comment is ignored.

A key is *sensitive* when its compacted, lower-cased name contains a secret
fragment (``password``, ``token``, ``apikey``, ...), and ``secret``-annotated
keys are always sensitive.

``check_env_contract(template, candidate)`` validates a candidate mapping (for
example ``os.environ``) and reports missing required keys, extra undocumented
keys and type mismatches. ``format_report(report)`` renders the result as text.

Secret hygiene: diagnostics never contain the value of any candidate key. Type
mismatches name the key, the expected type and a reason only, so raw values of
secret, sensitive or ordinary keys cannot leak into output. Template parse
errors cite line numbers and never echo line content.

Only the standard library is used, nothing is imported or executed from the
inputs, and results are deterministic (all outputs are sorted).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContractError",
    "EnvContractReport",
    "EnvSpec",
    "TypeMismatch",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

# Compacted (lower-cased, alphanumeric-only) name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` template is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` template."""

    name: str
    default: str
    type: str | None
    required: bool
    sensitive: bool
    line: int


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not match its documented type."""

    name: str
    expected: str
    reason: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of checking a candidate mapping against a template."""

    missing_required: tuple[str, ...] = ()
    extra_keys: tuple[str, ...] = ()
    type_errors: tuple[TypeMismatch, ...] = ()
    checked: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing_required or self.extra_keys or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return True when a key name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: str) -> str:
    """Return the diagnostic form of a candidate value.

    Always ``MASK``: no raw value is ever emitted by this module, whether the
    key is secret, sensitive or ordinary.
    """
    del value
    return MASK


def _unquote_double(raw: str, line: int) -> tuple[str, str]:
    """Parse a double-quoted value starting after the opening quote."""
    out: list[str] = []
    i = 0
    while i < len(raw):
        ch = raw[i]
        if ch == "\\" and i + 1 < len(raw) and raw[i + 1] in ('"', "\\"):
            out.append(raw[i + 1])
            i += 2
            continue
        if ch == '"':
            return "".join(out), raw[i + 1 :]
        out.append(ch)
        i += 1
    raise EnvContractError(f"line {line}: unterminated double-quoted value")


def _parse_value(rest: str, line: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, annotation type or None)."""
    rest = rest.lstrip()
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        if quote == '"':
            value, tail = _unquote_double(rest[1:], line)
        else:
            end = rest.find("'", 1)
            if end == -1:
                raise EnvContractError(f"line {line}: unterminated single-quoted value")
            value, tail = rest[1:end], rest[end + 1 :]
        tail = tail.strip()
        if tail and not tail.startswith("#"):
            raise EnvContractError(f"line {line}: unexpected text after quoted value")
        comment = tail
    else:
        match = _INLINE_COMMENT_RE.search(rest)
        if match:
            value = rest[: match.start()].strip()
            comment = rest[match.start() :].strip()
        else:
            value = rest.strip()
            comment = ""
    annotation = None
    if comment:
        found = _ANNOTATION_RE.search(comment)
        if found:
            annotation = found.group(1).lower()
            if annotation not in VALID_TYPES:
                raise EnvContractError(f"line {line}: unknown type annotation")
    return value, annotation


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into ``{name: EnvSpec}``.

    Raises :class:`EnvContractError` for malformed lines, unknown type
    annotations and duplicate keys. Error messages cite line numbers only.
    """
    specs: dict[str, EnvSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {number}: expected KEY=value")
        name, _, rest = stripped.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvContractError(f"line {number}: invalid key name")
        if name in specs:
            raise EnvContractError(f"line {number}: duplicate key {name}")
        value, annotation = _parse_value(rest, number)
        sensitive = is_sensitive_name(name) or annotation == "secret"
        specs[name] = EnvSpec(
            name=name,
            default=value,
            type=annotation,
            required=value == "",
            sensitive=sensitive,
            line=number,
        )
    return specs


def _type_problem(expected: str, value: str) -> str | None:
    """Return a reason the value fails ``expected``, or None when it passes."""
    if expected == "int":
        return None if _INT_RE.match(value) else "not an integer"
    if expected == "bool":
        return None if value.lower() in _BOOL_VALUES else "not a boolean"
    if expected == "url":
        parts = urlsplit(value)
        if not _URL_SCHEME_RE.match(parts.scheme or "") or not parts.netloc:
            return "not a URL with scheme and host"
        return None
    return None  # "secret": any non-empty value is accepted


def check_env_contract(
    template: Mapping[str, EnvSpec] | str,
    candidate: Mapping[str, str],
) -> EnvContractReport:
    """Check ``candidate`` against a parsed template or raw ``.env.example`` text.

    - a required key that is absent or empty is *missing*;
    - a candidate key with no template entry is *extra*;
    - a non-empty value for a typed key that fails its type is a *type error*.

    Empty optional values are accepted without a type check.
    """
    specs = parse_env_example(template) if isinstance(template, str) else dict(template)
    values = {str(k): "" if v is None else str(v) for k, v in candidate.items()}

    missing = sorted(name for name, spec in specs.items() if spec.required and values.get(name, "") == "")
    extra = sorted(name for name in values if name not in specs)

    type_errors: list[TypeMismatch] = []
    checked: list[str] = []
    for name in sorted(specs):
        spec = specs[name]
        value = values.get(name, "")
        if spec.type is None or value == "":
            continue
        checked.append(name)
        reason = _type_problem(spec.type, value)
        if reason is not None:
            type_errors.append(TypeMismatch(name=name, expected=spec.type, reason=reason))

    return EnvContractReport(
        missing_required=tuple(missing),
        extra_keys=tuple(extra),
        type_errors=tuple(type_errors),
        checked=tuple(checked),
    )


def format_report(report: EnvContractReport) -> str:
    """Render a report as deterministic text. Never includes candidate values."""
    if report.ok:
        return "env contract OK"
    lines = ["env contract FAILED"]
    for name in report.missing_required:
        lines.append(f"missing required: {name}")
    for name in report.extra_keys:
        lines.append(f"extra undocumented: {name}")
    for err in report.type_errors:
        lines.append(f"type error: {err.name} expected {err.expected} ({err.reason}) value={MASK}")
    return "\n".join(lines)
