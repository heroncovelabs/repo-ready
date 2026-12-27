"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`check_env_contract` parses the text of a
``.env.example`` file, honours inline type annotations of the form
``# type: int|bool|url|secret`` and validates a candidate mapping (the runtime
environment) against the result.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are skipped.
- Other lines read ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be single or double quoted (quotes are removed, ``#`` inside
  quotes is kept).  An unquoted value ends at a `` #`` inline comment.
- A trailing comment of the form ``# type: <kind>`` declares the expected
  type of the variable.  ``<kind>`` is one of :data:`ANNOTATION_TYPES`:
  ``int``, ``bool``, ``url`` or ``secret``.  Any other ``# type:`` comment
  is ignored.  Variables without an annotation are of type ``str``.
- ``secret`` variables are sensitive; so are variables whose name contains
  one of :data:`SENSITIVE_NAME_PARTS` (case-insensitive).
- The first definition of a key wins; later ones are reported as duplicates.

Validation
----------
:func:`check_env_contract` returns a :class:`EnvContractCheckResult` with:

- ``missing``: sorted names that are required by the template but absent from
  the candidate mapping (or set to an empty string);
- ``extra``: sorted names present in the candidate mapping but not documented
  in the template;
- ``type_errors``: sorted :class:`TypeError_` records for candidate values
  that do not match their annotated type;
- ``diagnostics``: sorted, human readable strings.  Values of sensitive
  variables are always masked (see :func:`mask_value`); raw values of any
  variable are never placed in diagnostics.

Every variable documented in the template is required unless the template
line carries the ``# optional`` marker.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "MASK",
    "SENSITIVE_NAME_PARTS",
    "EnvTemplateVariable",
    "TypeError_",
    "EnvContractCheckResult",
    "parse_env_example",
    "check_env_contract",
    "mask_value",
]

#: Types accepted in ``# type:`` annotations.
ANNOTATION_TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Text used in place of any sensitive value.
MASK = "********"

#: Name fragments (case-insensitive) that mark a variable as sensitive.
SENSITIVE_NAME_PARTS: tuple[str, ...] = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "PRIVATE_KEY")

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\b")
_OPTIONAL_RE = re.compile(r"#.*\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvTemplateVariable:
    """One documented variable from a ``.env.example`` template.

    ``kind`` is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``.
    ``required`` is ``False`` only when the line carries ``# optional``.
    """

    name: str
    value: str
    kind: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when the value must never be shown."""
        return self.kind == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeError_:
    """A candidate value that does not match its annotated type.

    The raw value is never stored; ``shown`` is the masked form for
    sensitive variables and the literal value otherwise.
    """

    name: str
    kind: str
    shown: str
    reason: str


@dataclass(frozen=True)
class EnvContractCheckResult:
    """Outcome of :func:`check_env_contract`."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeError_, ...] = ()
    diagnostics: tuple[str, ...] = ()
    duplicates: tuple[str, ...] = ()
    malformed_lines: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        """Return ``True`` when nothing is missing, extra or mistyped."""
        return not (self.missing or self.extra or self.type_errors)


def is_sensitive_name(name: str) -> bool:
    """Return ``True`` when ``name`` contains a sensitive name fragment."""
    upper = name.upper()
    return any(part in upper for part in SENSITIVE_NAME_PARTS)


def mask_value(name: str, value: str) -> str:
    """Return ``value`` masked when ``name`` is sensitive, otherwise unchanged."""
    return MASK if is_sensitive_name(name) else value


def _parse_value(raw: str) -> tuple[str, str | None, str] | None:
    """Return ``(value, annotation, comment)`` or ``None`` for a malformed value.

    ``comment`` is the trailing ``#`` comment text ("" when absent); the
    annotation is the kind named in a ``# type:`` comment, lower cased, or
    ``None``.  Quoted values must be closed; anything after the closing quote
    must be a comment.
    """
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        value = raw[1:end]
        comment = rest
    else:
        parts = re.split(r"\s#", raw, maxsplit=1)
        value = parts[0].strip()
        comment = "#" + parts[1] if len(parts) == 2 else ""
    annotation = None
    match = _ANNOTATION_RE.search(comment) if comment else None
    if match:
        annotation = match.group(1).lower()
    return value, annotation, comment


def _annotation_kind(annotation: str | None) -> str:
    """Map a ``# type:`` annotation to a variable kind; unknown ones mean ``str``."""
    if annotation in ANNOTATION_TYPES:
        return annotation
    return "str"


def parse_env_example(text: str) -> tuple[tuple[EnvTemplateVariable, ...], tuple[int, ...], tuple[str, ...]]:
    """Parse ``.env.example`` text.

    Returns ``(variables, malformed_lines, duplicates)``: the first definition
    of each key in file order, the 1-based numbers of malformed lines and the
    names defined more than once (sorted).
    """
    if not isinstance(text, str):
        raise TypeError(f"template must be a string, got {type(text).__name__}")
    variables: dict[str, EnvTemplateVariable] = {}
    malformed: list[int] = []
    duplicates: set[str] = set()
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parsed = _parse_value(match.group(2)) if match else None
        if match is None or parsed is None:
            malformed.append(number)
            continue
        name = match.group(1)
        if name in variables:
            duplicates.add(name)
            continue
        value, annotation, comment = parsed
        required = _OPTIONAL_RE.search(comment) is None
        variables[name] = EnvTemplateVariable(name, value, _annotation_kind(annotation), required, number)
    return tuple(variables.values()), tuple(malformed), tuple(sorted(duplicates))


def _type_problem(kind: str, value: str) -> str | None:
    """Return a reason when ``value`` does not match ``kind``, else ``None``."""
    if kind == "int" and not _INT_RE.fullmatch(value):
        return "not an integer"
    if kind == "bool" and value.lower() not in _BOOLEANS:
        return "not a boolean"
    if kind == "url":
        parts = urlsplit(value)
        if not (parts.scheme and parts.netloc):
            return "not a URL with a scheme and host"
    return None


def check_env_contract(template_text: str, candidate: Mapping[str, str]) -> EnvContractCheckResult:
    """Validate ``candidate`` (a runtime environment mapping) against ``template_text``.

    Raises :class:`TypeError` when the template is not text, the candidate is
    not a mapping, or a candidate key or value is not a string.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    variables, malformed, duplicates = parse_env_example(template_text)
    documented = {variable.name: variable for variable in variables}

    missing = sorted(
        variable.name
        for variable in variables
        if variable.required and not candidate.get(variable.name, "")
    )
    extra = sorted(name for name in candidate if name not in documented)

    type_errors: list[TypeError_] = []
    for variable in variables:
        value = candidate.get(variable.name)
        if not value:
            continue
        reason = _type_problem(variable.kind, value)
        if reason is None:
            continue
        type_errors.append(
            TypeError_(
                variable.name,
                variable.kind,
                MASK if variable.sensitive else value,
                reason,
            )
        )
    type_errors.sort(key=lambda error: error.name)

    diagnostics: list[str] = []
    for name in missing:
        diagnostics.append(f"missing required variable {name}")
    for name in extra:
        diagnostics.append(f"undocumented variable {name}")
    for error in type_errors:
        diagnostics.append(f"{error.name} has value {error.shown} which is {error.reason} ({error.kind})")
    for number in malformed:
        diagnostics.append(f"template line {number} is not a KEY=VALUE assignment")
    for name in duplicates:
        diagnostics.append(f"template defines {name} more than once; first definition wins")

    return EnvContractCheckResult(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
        diagnostics=tuple(diagnostics),
        duplicates=duplicates,
        malformed_lines=malformed,
    )
