"""Deterministic contract checker: ``.env.example`` versus a runtime mapping.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` template, reads inline type annotations of the form
``# type: int|bool|url|secret`` and validates a candidate runtime mapping.

Template rules
--------------
- Blank lines and ``#`` comment lines are skipped.
- Lines read ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be single or double quoted.  An unquoted value ends at a
  `` #`` inline comment.  A ``# type: <kind>`` comment (case-insensitive)
  on the same line annotates the variable.
- A variable is *required* unless its template value is empty or the
  comment ``# optional`` appears on the line.
- Annotation kinds: ``int`` (integer), ``bool`` (boolean), ``url`` (absolute
  URL with scheme and host) and ``secret`` (opaque, always masked).  Lines
  without an annotation are untyped strings.
- The first definition of a key wins; later ones are reported.

Diagnostics
-----------
Every value that could be sensitive (``secret`` annotated variables and any
variable whose name contains ``SECRET``, ``TOKEN``, ``PASSWORD``, ``PASSWD``,
``KEY``, ``CREDENTIAL`` or ``PRIVATE``) is replaced by :data:`MASK` in the
report.  Messages never quote values, so no raw value reaches the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ANNOTATIONS",
    "MISSING_REQUIRED",
    "EXTRA_UNDOCUMENTED",
    "TYPE_MISMATCH",
    "MALFORMED_LINE",
    "DUPLICATE_KEY",
    "KINDS",
    "CheckFinding",
    "CheckReport",
    "TemplateVariable",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
]

#: Text that replaces every sensitive value in diagnostics.
MASK = "********"

#: Recognised inline type annotations.
ANNOTATIONS: tuple[str, ...] = ("int", "bool", "url", "secret")

MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
DUPLICATE_KEY = "duplicate_key"
KINDS: tuple[str, ...] = (
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EXTRA_UNDOCUMENTED,
    MALFORMED_LINE,
    DUPLICATE_KEY,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_SENSITIVE_PARTS = ("SECRET", "TOKEN", "PASSWORD", "PASSWD", "KEY", "CREDENTIAL", "PRIVATE")
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"#\s*optional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


@dataclass(frozen=True)
class TemplateVariable:
    """One variable parsed from ``.env.example``.

    ``value`` is the unquoted template value (masked when sensitive),
    ``annotation`` the inline type
    kind or ``None``, ``required`` whether the variable must be set at
    runtime, and ``line`` the 1-based template line.
    """

    name: str
    value: str
    annotation: str | None
    required: bool
    line: int


@dataclass(frozen=True)
class CheckFinding:
    """One contract violation.  ``value`` is already masked when sensitive."""

    kind: str
    variable: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class CheckReport:
    """Result of :func:`check_env_contract`."""

    findings: tuple[CheckFinding, ...]
    variables: tuple[TemplateVariable, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no findings."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like it holds a secret."""
    upper = name.upper()
    return any(part in upper for part in _SENSITIVE_PARTS)


def mask_value(name: str, annotation: str | None, value: str) -> str:
    """Return ``value`` masked when the variable is secret or sensitive.

    Non-sensitive values are returned unchanged.  Empty values are returned
    as ``""`` so that "unset" stays visible in diagnostics.
    """
    if annotation == "secret" or is_sensitive_name(name):
        return MASK if value else ""
    return value


def _parse_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, trailing_comment)`` or ``None`` for an unterminated quote."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest
    parts = re.split(r"\s(?=#)", raw, maxsplit=1)
    value = parts[0].strip()
    comment = parts[1] if len(parts) > 1 else ""
    return value, comment


def _annotation(comment: str) -> str | None:
    match = _TYPE_RE.search(comment)
    if not match:
        return None
    kind = match.group(1).lower()
    aliases = {"int": "int", "integer": "int", "bool": "bool", "boolean": "bool", "url": "url", "secret": "secret"}
    return aliases.get(kind, kind)


def _check_annotation_kind(comment: str) -> tuple[str | None, bool]:
    """Return ``(annotation, valid)``; ``valid`` is False for an unknown ``# type:`` kind."""
    if not _TYPE_RE.search(comment):
        return None, True
    kind = _annotation(comment)
    return kind, kind in ANNOTATIONS


def parse_env_example(text: str) -> tuple[tuple[TemplateVariable, ...], tuple[CheckFinding, ...]]:
    """Parse ``.env.example`` text into variables and template-level findings.

    Raises :class:`TypeError` when ``text`` is not a string.  Malformed lines,
    unknown annotations and repeated keys are reported as findings rather than
    raised; the first definition of a key wins.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    variables: dict[str, TemplateVariable] = {}
    findings: list[CheckFinding] = []
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parsed = _parse_value(match.group(2)) if match else None
        if match is None or parsed is None:
            findings.append(
                CheckFinding(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        value, comment = parsed
        annotation, valid = _check_annotation_kind(comment)
        if not valid:
            findings.append(
                CheckFinding(MALFORMED_LINE, "", number, f"line {number} has an unknown type annotation")
            )
            continue
        name = match.group(1)
        if name in variables:
            findings.append(
                CheckFinding(
                    DUPLICATE_KEY,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {variables[name].line} wins",
                )
            )
            continue
        required = bool(value) and not _OPTIONAL_RE.search(comment)
        # Store the masked value so that the report never carries a raw secret.
        stored = mask_value(name, annotation, value)
        variables[name] = TemplateVariable(name, stored, annotation, required, number)
    return tuple(variables.values()), tuple(findings)


def _is_valid(value: str, annotation: str | None) -> bool:
    """Return whether a runtime value satisfies the annotation (untyped accepts anything)."""
    if annotation == "int":
        return bool(_INT_RE.fullmatch(value))
    if annotation == "bool":
        return value.lower() in _BOOLEANS
    if annotation == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def read_env_example(path: str | Path) -> str:
    """Return the UTF-8 text of the ``.env.example`` file at ``path``.

    Raises :class:`TypeError` when ``path`` is neither a string nor a path, and
    :class:`FileNotFoundError` when the file does not exist.
    """
    if not isinstance(path, (str, Path)):
        raise TypeError(f"path must be a string or Path, got {type(path).__name__}")
    return Path(path).read_text(encoding="utf-8")


def check_env_contract_file(path: str | Path, env: Mapping[str, str]) -> CheckReport:
    """Like :func:`check_env_contract`, reading the template from ``path``."""
    return check_env_contract(read_env_example(path), env)


def check_env_contract(text: str, env: Mapping[str, str]) -> CheckReport:
    """Check the runtime mapping ``env`` against the ``.env.example`` text ``text``.

    Reports required variables that are absent or empty, runtime values that
    do not satisfy their annotation, and runtime variables that the template
    does not document.  Sensitive values are masked in every finding.

    Raises :class:`TypeError` when ``text`` is not a string, ``env`` is not a
    mapping, or an ``env`` key or value is not a string.
    """
    if not isinstance(env, Mapping):
        raise TypeError(f"env must be a mapping, got {type(env).__name__}")
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("env keys and values must be strings")
    variables, template_findings = parse_env_example(text)
    findings: list[CheckFinding] = list(template_findings)
    documented = {variable.name for variable in variables}
    for variable in variables:
        present = env.get(variable.name, "")
        if not present:
            if variable.required:
                findings.append(
                    CheckFinding(
                        MISSING_REQUIRED,
                        variable.name,
                        variable.line,
                        f"{variable.name} is required but missing from the environment",
                    )
                )
            continue
        if not _is_valid(present, variable.annotation):
            findings.append(
                CheckFinding(
                    TYPE_MISMATCH,
                    variable.name,
                    variable.line,
                    f"{variable.name} is not a valid {variable.annotation}",
                    mask_value(variable.name, variable.annotation, present),
                )
            )
    for name in sorted(env):
        if name not in documented:
            findings.append(
                CheckFinding(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"{name} is set in the environment but not documented in .env.example",
                    mask_value(name, None, env[name]),
                )
            )
    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.variable, f.line))
    return CheckReport(tuple(findings), tuple(variables))
