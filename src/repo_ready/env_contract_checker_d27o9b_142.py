"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` template and validates a candidate runtime mapping (for
example ``os.environ``) against it.

Template syntax
---------------
- Blank lines and ``#`` comment lines are skipped.
- Assignments read ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be single or double quoted; an unquoted value ends at a
  `` #`` inline comment.
- An inline annotation ``# type: int|bool|url|secret`` on an assignment
  declares the expected type of that variable.  Supported types are
  ``int``, ``bool``, ``url``, ``secret`` and ``str`` (the default when no
  annotation is present).  An unknown annotation is reported as a
  malformed line.
- The first definition of a key wins; later duplicates are reported.

A documented variable is *required* when its template value is non-empty;
an empty template value (``KEY=``) marks it optional.  Variables marked
``secret`` are always masked.  Variables whose names look sensitive
(containing ``SECRET``, ``PASSWORD``, ``PASSWD``, ``TOKEN``, ``API_KEY`` or
``PRIVATE_KEY``) are masked too, even when annotated with another type.

Validation of a candidate mapping
---------------------------------
- ``missing_required``: a required variable is absent or empty in the
  candidate mapping.
- ``extra_undocumented``: the candidate defines a variable the template does
  not document.
- ``type_mismatch``: a present, non-empty value does not match its declared
  type (``int`` for integers, ``bool`` for ``true/false/1/0/yes/no/on/off``,
  ``url`` for values with a scheme and host; ``secret`` and ``str`` accept
  anything).

Masking
-------
Every diagnostic message and every :attr:`ContractIssue.value` that refers to
a secret or sensitive variable is replaced by :data:`MASK`.  Messages never
quote raw candidate values for any variable, so no raw value can appear in
the report output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ISSUE_KINDS",
    "ANNOTATION_TYPES",
    "TemplateVariable",
    "ContractIssue",
    "ContractReport",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
]

#: Replacement text for secret or sensitive values in diagnostics.
MASK = "********"

#: Recognised ``# type:`` annotation names.
ANNOTATION_TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

MISSING_REQUIRED = "missing_required"
EXTRA_UNDOCUMENTED = "extra_undocumented"
TYPE_MISMATCH = "type_mismatch"
MALFORMED_LINE = "malformed_line"
DUPLICATE_KEY = "duplicate_key"

#: Issue kinds, in report order.
ISSUE_KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    DUPLICATE_KEY,
    MISSING_REQUIRED,
    TYPE_MISMATCH,
    EXTRA_UNDOCUMENTED,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(ISSUE_KINDS)}

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_MARKERS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "PRIVATE_KEY", "_KEY")


@dataclass(frozen=True)
class TemplateVariable:
    """One documented variable parsed from ``.env.example``."""

    name: str
    example: str
    type: str
    line: int
    required: bool
    secret: bool


@dataclass(frozen=True)
class ContractIssue:
    """One finding; ``value`` is masked for secret or sensitive variables."""

    kind: str
    variable: str
    line: int
    message: str
    value: str | None = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`."""

    issues: tuple[ContractIssue, ...] = field(default=())
    documented: int = 0
    required: int = 0

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no issues."""
        return not self.issues


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like it holds a credential."""
    upper = name.upper()
    return any(marker in upper for marker in _SENSITIVE_MARKERS)


def mask_value(name: str, value: str | None, *, secret: bool = False) -> str | None:
    """Return ``value`` unless the variable is secret or sensitive, then :data:`MASK`."""
    if value is None:
        return None
    if secret or is_sensitive_name(name):
        return MASK
    return value


def _strip_annotation(raw: str) -> tuple[str, str | None]:
    """Split the raw right-hand side into (value text, annotation type name).

    The value text excludes any trailing inline comment.  The annotation is
    the type name from a trailing ``# type: NAME`` comment, or ``None``.
    """
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return raw, None
        value_part = raw[: end + 1]
        rest = raw[end + 1 :]
    elif raw.lstrip().startswith("#"):
        value_part = ""
        rest = raw
    else:
        pieces = re.split(r"\s#", raw, maxsplit=1)
        value_part = pieces[0].strip()
        rest = raw[len(pieces[0]) :]
    annotation = None
    comment = rest.strip()
    if comment.startswith("#"):
        match = _ANNOTATION_RE.fullmatch(comment)
        if match:
            annotation = match.group(1).lower()
    return value_part, annotation


def _unquote(raw: str) -> str | None:
    """Return the value text without quotes, or ``None`` when malformed."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        return raw[1:end]
    return raw.strip()


def parse_env_example(text: str) -> tuple[dict[str, TemplateVariable], list[ContractIssue]]:
    """Parse ``.env.example`` text into variables and parse-time issues.

    Raises :class:`TypeError` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"env example text must be a string, got {type(text).__name__}")
    variables: dict[str, TemplateVariable] = {}
    issues: list[ContractIssue] = []
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            issues.append(ContractIssue(MALFORMED_LINE, "", number, f"line {number} is not a KEY=VALUE assignment"))
            continue
        name, raw = match.group(1), match.group(2)
        value_part, annotation = _strip_annotation(raw)
        value = _unquote(value_part)
        if value is None:
            issues.append(ContractIssue(MALFORMED_LINE, "", number, f"line {number} has an unterminated quote"))
            continue
        var_type = "str"
        if annotation is not None:
            if annotation not in ANNOTATION_TYPES:
                issues.append(
                    ContractIssue(MALFORMED_LINE, "", number, f"line {number} has unknown type annotation {annotation!r}")
                )
                continue
            var_type = annotation
        if name in variables:
            issues.append(
                ContractIssue(
                    DUPLICATE_KEY,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {variables[name].line} wins",
                )
            )
            continue
        secret = var_type == "secret" or is_sensitive_name(name)
        variables[name] = TemplateVariable(
            name=name,
            example=value,
            type=var_type,
            line=number,
            required=value != "",
            secret=secret,
        )
    return variables, issues


def _type_ok(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(envExampleText: str, candidate: Mapping[str, str]) -> ContractReport:
    """Check a candidate runtime mapping against ``.env.example`` text.

    ``candidate`` maps variable names to string values.  Raises
    :class:`TypeError` for a non-string template or a non-mapping candidate,
    and for non-string keys or values in the candidate.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    variables, issues = parse_env_example(envExampleText)

    for variable in variables.values():
        raw = candidate.get(variable.name)
        if variable.required and not raw:
            issues.append(
                ContractIssue(
                    MISSING_REQUIRED,
                    variable.name,
                    variable.line,
                    f"{variable.name} is required but missing or empty",
                )
            )
            continue
        if not raw:
            continue
        if not _type_ok(raw, variable.type):
            shown = mask_value(variable.name, raw, secret=variable.secret)
            issues.append(
                ContractIssue(
                    TYPE_MISMATCH,
                    variable.name,
                    variable.line,
                    f"{variable.name} is not a valid {variable.type}",
                    shown,
                )
            )

    for name in sorted(candidate):
        if name not in variables:
            issues.append(
                ContractIssue(
                    EXTRA_UNDOCUMENTED,
                    name,
                    0,
                    f"{name} is set but not documented in .env.example",
                    mask_value(name, candidate[name]),
                )
            )

    issues.sort(key=lambda issue: (_KIND_ORDER[issue.kind], issue.variable, issue.line))
    return ContractReport(
        issues=tuple(issues),
        documented=len(variables),
        required=sum(1 for variable in variables.values() if variable.required),
    )
