"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from the
process environment.  :func:`parse_env_example` turns template text into
:class:`EnvSpec` records and :func:`check_env_contract` validates a candidate
mapping against them.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be unquoted
(ending at a `` #`` inline comment), single quoted (literal) or double quoted
(``\\"`` and ``\\\\`` are unescaped).  An inline ``# type: int|bool|url|secret``
comment after the value declares its type; without one any string is accepted.
The last definition of a key wins.  Every documented key is required.

Masking
-------
Values of keys annotated ``secret`` or having a sensitive name are replaced by
:data:`MASK` in all diagnostics, as is any other value that contains one of
them.  Values of undocumented keys and parse error text are never echoed.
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
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleError",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported type annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)

#: Fixed replacement for a hidden value; it does not reveal the length.
MASK = "********"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:\\.|[^"\\])*)"(.*)')
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'(.*)")
_COMMENT_RE = re.compile(r"\s#|^#(?=\s*type:)")
_TYPE_RE = re.compile(r"#\s*type:\s*([^\s#]*)")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|PRIVATE|APIKEY|AUTH|COOKIE|DSN|SALT"
    r"|(?:^|_)(?:KEY|PASS|PWD)(?:_|$)"
)


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be parsed; the message never quotes it."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable.

    ``type`` is one of :data:`TYPES` or ``None`` when unannotated.  The example
    value is left out of ``repr`` so it cannot leak into logs.
    """

    name: str
    value: str = field(repr=False)
    type: str | None
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One violation.

    ``value`` is the masked or displayable candidate value of a type mismatch
    and ``None`` for missing and extra keys.
    """

    kind: str
    variable: str
    message: str
    value: str | None = None


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then variable name."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings

    @property
    def missing(self) -> tuple[str, ...]:
        """Documented keys absent from the candidate."""
        return self._names(MISSING)

    @property
    def extra(self) -> tuple[str, ...]:
        """Candidate keys that are not documented."""
        return self._names(EXTRA)

    @property
    def mismatched(self) -> tuple[str, ...]:
        """Keys whose value does not match the annotated type."""
        return self._names(TYPE_MISMATCH)

    def render(self) -> str:
        """Return one ``kind: message`` line per finding, or ``"ok"``."""
        if self.ok:
            return "ok"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.findings)

    def _names(self, kind: str) -> tuple[str, ...]:
        return tuple(item.variable for item in self.findings if item.kind == kind)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` suggests that it holds a secret."""
    return _SENSITIVE_RE.search(name.upper()) is not None


def _split_value(raw: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing_comment)``."""
    stripped = raw.strip()
    if stripped[:1] in ('"', "'"):
        pattern = _DOUBLE_QUOTED_RE if stripped[0] == '"' else _SINGLE_QUOTED_RE
        match = pattern.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: unterminated quoted value")
        value, rest = match.group(1), match.group(2).strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {number}: unexpected text after quoted value")
        if stripped[0] == '"':
            value = re.sub(r'\\(["\\])', r"\1", value)
        return value, rest
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return stripped, ""
    return raw[: comment.start()].strip(), raw[comment.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is not an assignment, a quoted value is
            malformed or a type annotation is unknown.
    """
    if not isinstance(text, str):
        raise TypeError(f"example text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvSpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(f"line {number}: not a KEY=VALUE assignment")
        name = match.group(1)
        value, comment = _split_value(match.group(2), number)
        annotation = _TYPE_RE.search(comment)
        var_type = None if annotation is None else annotation.group(1)
        if var_type is not None and var_type not in TYPES:
            raise EnvExampleError(f"line {number}: unknown type annotation, expected one of {', '.join(TYPES)}")
        specs[name] = EnvSpec(name, value, var_type, number)
    return specs


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an unusable port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    return True


def _check_candidate(candidate: object) -> None:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"candidate keys must be strings, got {type(name).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {name} must be a string, got {type(value).__name__}")


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the ``.env.example`` text.

    Args:
        example_text: Content of the ``.env.example`` file.
        candidate: Runtime variables, name to string value.

    Returns:
        An :class:`EnvContractReport` whose diagnostics are already masked.

    Raises:
        TypeError: When ``example_text`` is not a string or ``candidate`` is not
            a mapping of strings to strings.
        EnvExampleError: When the example text cannot be parsed.
    """
    specs = parse_env_example(example_text)
    _check_candidate(candidate)

    secrets = {spec.value for spec in specs.values() if spec.sensitive}
    for name, value in candidate.items():
        spec = specs.get(name)
        if is_sensitive_name(name) or (spec is not None and spec.sensitive):
            secrets.add(value)
    secrets.discard("")

    findings = [
        EnvContractFinding(MISSING, name, f"{name} is required but not set")
        for name in sorted(specs.keys() - candidate.keys())
    ]
    findings.extend(
        EnvContractFinding(EXTRA, name, f"{name} is set but not documented in .env.example")
        for name in sorted(candidate.keys() - specs.keys())
    )
    for name in sorted(specs.keys() & candidate.keys()):
        spec, value = specs[name], candidate[name]
        if _matches_type(value, spec.type):
            continue
        hidden = spec.sensitive or any(secret in value for secret in secrets)
        shown = MASK if hidden else value
        findings.append(
            EnvContractFinding(TYPE_MISMATCH, name, f"{name} expects {spec.type}, got {shown!r}", shown)
        )
    return EnvContractReport(tuple(findings))
