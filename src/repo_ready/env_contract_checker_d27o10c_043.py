"""Deterministic ``.env.example`` vs runtime environment contract checker.

``parse_env_example(text)`` reads a ``.env.example`` template and returns an
ordered mapping of key name to :class:`EnvVarSpec`:

- full-line comments (``# ...``) and blank lines are ignored; an optional
  ``export `` prefix is accepted;
- unquoted values end at an inline `` #`` comment, single- or double-quoted
  values may contain ``#`` and are unquoted;
- an inline annotation ``# type: int|bool|url|secret`` sets the expected type
  (``secret`` also marks the value as secret);
- a key whose template value is empty is *required*; a key with a non-empty
  template value is optional.

``validate_candidate(specs, candidate)`` compares a runtime mapping against the
specs and reports missing required keys, extra undocumented keys and type
mismatches. ``check_env_contract(template_text, candidate)`` does both.

Masking: values of secret-annotated keys and of sensitive-named keys (names
containing ``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY``,
...) are never printed. Diagnostics show ``MASK`` in their place. Template
values are never reported at all. Output is sorted and fully deterministic.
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
    "ContractFinding",
    "ContractReport",
    "EnvExampleParseError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "validate_candidate",
]

MASK = "****"
TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name marking it sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "passwd", "password", "privatekey", "secret", "token")

_KEY_LINE = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=(.*)$")
_INLINE_COMMENT = re.compile(r"(?:^|[ \t])#")
_TYPE_ANNOTATION = re.compile(r"^type:[ \t]*(\S+)$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT = re.compile(r"^[+-]?\d+$")


class EnvExampleParseError(ValueError):
    """Raised for a malformed ``.env.example`` line; ``line`` is 1-based."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from the template."""

    name: str
    line: int
    required: bool
    type: str | None = None
    secret: bool = False


@dataclass(frozen=True)
class ContractFinding:
    """One contract violation. ``kind`` is ``missing``, ``extra`` or ``type``."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Sorted findings from :func:`validate_candidate`."""

    findings: tuple[ContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        """Human-readable diagnostics; never contains raw secret values."""
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when the key name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _parse_value(rest: str, line_no: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, comment-or-None)."""
    stripped = rest.lstrip(" \t")
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvExampleParseError(line_no, "unterminated quoted value")
        value = stripped[1:end]
        tail = stripped[end + 1 :].strip()
        if not tail:
            return value, None
        if not tail.startswith("#"):
            raise EnvExampleParseError(line_no, "unexpected text after quoted value")
        return value, tail[1:].strip()
    match = _INLINE_COMMENT.search(stripped)
    if match is None:
        return stripped.strip(), None
    value = stripped[: match.start()].strip()
    comment = stripped[match.end() :].strip()
    return value, comment


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _KEY_LINE.match(line)
        if match is None:
            raise EnvExampleParseError(line_no, "expected KEY=VALUE")
        name, rest = match.group(1), match.group(2)
        if name in specs:
            raise EnvExampleParseError(line_no, f"duplicate key {name}")
        value, comment = _parse_value(rest, line_no)
        declared: str | None = None
        if comment is not None:
            annotation = _TYPE_ANNOTATION.match(comment)
            if annotation is not None:
                declared = annotation.group(1).lower()
                if declared not in TYPES:
                    raise EnvExampleParseError(line_no, f"unknown type annotation {declared!r}")
        secret = declared == "secret" or is_sensitive_name(name)
        specs[name] = EnvVarSpec(
            name=name,
            line=line_no,
            required=value == "",
            type=declared,
            secret=secret,
        )
    return specs


def _type_error(spec: EnvVarSpec, value: str) -> str | None:
    """Return a description of the mismatch, or None when the value fits the type."""
    kind = spec.type
    if kind is None or kind == "secret":
        return None
    if kind == "int":
        return None if _INT.match(value) else "expected an integer"
    if kind == "bool":
        return None if value.lower() in _BOOL_WORDS else "expected a boolean (true/false/yes/no/on/off/1/0)"
    if kind == "url":
        parts = urlsplit(value)
        ok = bool(parts.scheme) and bool(parts.netloc) and parts.scheme.isalpha()
        return None if ok else "expected a URL with scheme and host"
    return None


def _shown(spec: EnvVarSpec, value: str) -> str:
    return MASK if spec.secret else repr(value)


def validate_candidate(specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]) -> ContractReport:
    """Compare a runtime mapping with the template specs.

    Empty strings count as unset for required keys. Optional keys that are
    absent or empty are not type-checked.
    """
    findings: list[ContractFinding] = []
    for name in sorted(specs):
        spec = specs[name]
        value = candidate.get(name)
        if value is None or value == "":
            if spec.required:
                findings.append(ContractFinding("missing", name, f"{name}: required key is missing or empty"))
            continue
        problem = _type_error(spec, value)
        if problem is not None:
            findings.append(
                ContractFinding(
                    "type",
                    name,
                    f"{name}: {problem} (type {spec.type}), got {_shown(spec, value)}",
                )
            )
    for name in sorted(set(candidate) - set(specs)):
        value = candidate[name]
        sensitive = is_sensitive_name(name)
        shown = MASK if sensitive else repr(value)
        findings.append(ContractFinding("extra", name, f"{name}: not documented in .env.example, value {shown}"))
    return ContractReport(tuple(findings))


def check_env_contract(template_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Parse the template and validate ``candidate`` against it."""
    return validate_candidate(parse_env_example(template_text), candidate)
