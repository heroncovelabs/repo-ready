"""Validate an environment variable contract against its ``.env.example``.

Pure standard library.  :func:`validateEnvContract` takes a declared schema and
the text of a ``.env.example`` template and returns an
:class:`EnvContractReport` holding sorted :class:`EnvContractFinding` records
and an :class:`EnvContractSummary`.

The schema
----------
``schema`` is a mapping of variable names to declarations, or an iterable of
declarations that each carry a ``name`` key.  A declaration is a mapping with
optional keys:

- ``type``: one of :data:`TYPES`, default ``"string"``;
- ``required`` (bool, default ``True``): whether the variable must be set;
- ``default``: the value used when the variable is unset, ``None`` for none.
  Strings are checked as-is; booleans become ``"true"``/``"false"`` and
  numbers their ``str()`` before checking against ``type``.

A bare string is accepted in place of a declaration mapping as a description,
declaring a required ``string`` variable.  Names must be shell identifiers
(``[A-Za-z_][A-Za-z0-9_]*``).  A malformed schema raises :class:`TypeError`
(wrong type) or :class:`ValueError` (bad name, unknown type, duplicate name).

The template
------------
Blank lines and ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  The first
definition of a key wins.

Findings
--------
Each finding has a ``kind`` (one of :data:`KINDS`), a ``severity``
(``"error"`` or ``"warning"``), the ``variable`` concerned (``""`` for a
malformed line), the 1-based template ``line`` (``0`` when the finding comes
from the schema alone) and a ``message``.  Messages never quote template or
default values, so secrets pasted into a template are not echoed.  Findings are
sorted by kind in :data:`KINDS` order, then variable and line.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvContractSummary",
    "EnvVarDeclaration",
    "validateEnvContract",
    "validate_env_contract",
]

#: Supported declared types.
TYPES: tuple[str, ...] = ("string", "integer", "number", "boolean", "url")

#: Finding kinds, in report order.
MALFORMED_LINE = "malformed_line"
MISSING_FROM_EXAMPLE = "missing_from_example"
INVALID_DEFAULT = "invalid_default"
TYPE_MISMATCH = "type_mismatch"
UNDECLARED_VARIABLE = "undeclared_variable"
DUPLICATE_KEY = "duplicate_key"
DEFAULT_MISMATCH = "default_mismatch"
REQUIRED_WITH_DEFAULT = "required_with_default"
KINDS: tuple[str, ...] = (
    MALFORMED_LINE,
    MISSING_FROM_EXAMPLE,
    INVALID_DEFAULT,
    TYPE_MISMATCH,
    UNDECLARED_VARIABLE,
    DUPLICATE_KEY,
    DEFAULT_MISMATCH,
    REQUIRED_WITH_DEFAULT,
)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

ERROR = "error"
WARNING = "warning"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_INTEGER_RE = re.compile(r"[+-]?\d+")
_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarDeclaration:
    """One normalised schema entry; ``default`` is text or ``None``."""

    name: str
    type: str = "string"
    required: bool = True
    default: str | None = None


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; see the module docstring for the fields."""

    kind: str
    severity: str
    variable: str
    line: int
    message: str


@dataclass(frozen=True)
class EnvContractSummary:
    """Counts describing the schema, the template and the findings."""

    declared: int
    required: int
    documented: int
    errors: int
    warnings: int

    @property
    def ok(self) -> bool:
        """Return ``True`` when no finding is an error."""
        return self.errors == 0


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`validateEnvContract`."""

    findings: tuple[EnvContractFinding, ...]
    summary: EnvContractSummary

    @property
    def ok(self) -> bool:
        """Return ``True`` when no finding is an error."""
        return self.summary.ok


@dataclass(frozen=True)
class _TemplateEntry:
    name: str
    value: str
    line: int


def _default_text(name: str, value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(f"default of {name} must be a string, number or boolean, got {type(value).__name__}")


def _declaration(name: object, spec: object) -> EnvVarDeclaration:
    if not isinstance(name, str):
        raise TypeError(f"variable name must be a string, got {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"invalid variable name: {name!r}")
    if isinstance(spec, str):
        return EnvVarDeclaration(name)
    if not isinstance(spec, Mapping):
        raise TypeError(f"declaration of {name} must be a mapping, got {type(spec).__name__}")
    var_type = spec.get("type", "string")
    if var_type not in TYPES:
        raise ValueError(f"unknown type for {name}: {var_type!r}")
    required = spec.get("required", True)
    if not isinstance(required, bool):
        raise TypeError(f"required of {name} must be a bool, got {type(required).__name__}")
    return EnvVarDeclaration(name, var_type, required, _default_text(name, spec.get("default")))


def _parse_schema(schema: object) -> list[EnvVarDeclaration]:
    if isinstance(schema, Mapping):
        pairs = list(schema.items())
    elif isinstance(schema, Iterable) and not isinstance(schema, (str, bytes)):
        pairs = []
        for spec in schema:
            if not isinstance(spec, Mapping):
                raise TypeError(f"declaration must be a mapping, got {type(spec).__name__}")
            pairs.append((spec.get("name"), spec))
    else:
        raise TypeError(f"schema must be a mapping or an iterable of mappings, got {type(schema).__name__}")
    declarations: list[EnvVarDeclaration] = []
    seen: set[str] = set()
    for name, spec in pairs:
        declaration = _declaration(name, spec)
        if declaration.name in seen:
            raise ValueError(f"duplicate declaration: {declaration.name}")
        seen.add(declaration.name)
        declarations.append(declaration)
    return declarations


def _parse_value(raw: str) -> str | None:
    """Return the unquoted value, or ``None`` when a quote is unterminated."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end]
    return re.split(r"\s#", raw, maxsplit=1)[0].strip()


def _parse_template(text: str, findings: list[EnvContractFinding]) -> dict[str, _TemplateEntry]:
    if not isinstance(text, str):
        raise TypeError(f"envExampleText must be a string, got {type(text).__name__}")
    entries: dict[str, _TemplateEntry] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        value = _parse_value(match.group(2)) if match else None
        if match is None or value is None:
            findings.append(
                EnvContractFinding(MALFORMED_LINE, ERROR, "", number, f"line {number} is not a KEY=VALUE assignment")
            )
            continue
        name = match.group(1)
        if name in entries:
            findings.append(
                EnvContractFinding(
                    DUPLICATE_KEY,
                    WARNING,
                    name,
                    number,
                    f"{name} is defined again on line {number}; line {entries[name].line} wins",
                )
            )
            continue
        entries[name] = _TemplateEntry(name, value, number)
    return entries


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "integer":
        return bool(_INTEGER_RE.fullmatch(value))
    if var_type == "number":
        return bool(_NUMBER_RE.fullmatch(value))
    if var_type == "boolean":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def _check_declaration(
    declaration: EnvVarDeclaration,
    entry: _TemplateEntry | None,
    findings: list[EnvContractFinding],
) -> None:
    name = declaration.name
    default = declaration.default
    if declaration.required and default is not None:
        findings.append(
            EnvContractFinding(
                REQUIRED_WITH_DEFAULT, WARNING, name, 0, f"{name} is required but also declares a default"
            )
        )
    if default is not None and not _matches_type(default, declaration.type):
        findings.append(
            EnvContractFinding(
                INVALID_DEFAULT, ERROR, name, 0, f"default of {name} is not a valid {declaration.type}"
            )
        )
    if entry is None:
        severity = ERROR if declaration.required else WARNING
        findings.append(
            EnvContractFinding(
                MISSING_FROM_EXAMPLE, severity, name, 0, f"{name} is declared but not documented in .env.example"
            )
        )
        return
    if not entry.value:
        return
    if not _matches_type(entry.value, declaration.type):
        findings.append(
            EnvContractFinding(
                TYPE_MISMATCH,
                ERROR,
                name,
                entry.line,
                f"example value of {name} is not a valid {declaration.type}",
            )
        )
    elif default is not None and entry.value != default:
        findings.append(
            EnvContractFinding(
                DEFAULT_MISMATCH,
                WARNING,
                name,
                entry.line,
                f"example value of {name} differs from its declared default",
            )
        )


def validateEnvContract(schema: object, envExampleText: str) -> EnvContractReport:
    """Validate ``envExampleText`` against ``schema``; see the module docstring."""
    declarations = _parse_schema(schema)
    findings: list[EnvContractFinding] = []
    entries = _parse_template(envExampleText, findings)
    declared = {declaration.name for declaration in declarations}
    for declaration in declarations:
        _check_declaration(declaration, entries.get(declaration.name), findings)
    for entry in entries.values():
        if entry.name not in declared:
            findings.append(
                EnvContractFinding(
                    UNDECLARED_VARIABLE,
                    WARNING,
                    entry.name,
                    entry.line,
                    f"{entry.name} is documented in .env.example but not declared in the schema",
                )
            )
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.variable, finding.line))
    errors = sum(1 for finding in findings if finding.severity == ERROR)
    summary = EnvContractSummary(
        declared=len(declarations),
        required=sum(1 for declaration in declarations if declaration.required),
        documented=len(entries),
        errors=errors,
        warnings=len(findings) - errors,
    )
    return EnvContractReport(tuple(findings), summary)


validate_env_contract = validateEnvContract
