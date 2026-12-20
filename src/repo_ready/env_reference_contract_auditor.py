"""Audit an injected inventory of environment variable reads against a contract.

Pure standard library and side-effect free: nothing is scanned, read from disk
or taken from ``os.environ``.  The caller supplies the references (for example
from a separate source scanner) and the declared contract, and
:func:`auditEnvVarContracts` returns a deterministic, sorted list of
:class:`EnvVarFinding`.

References
----------
``references`` is an iterable of reads.  Each read is either a bare variable
name (``"PORT"``) or a mapping with:

- ``name`` (str, required): the variable read;
- ``path`` (str, default ``""``): where the read happens;
- ``line`` (int >= 0, default ``0``): 1-based line of the read, ``0`` if unknown;
- ``has_default`` (bool, default ``False``): whether the read supplies its own
  fallback, as in ``os.getenv("PORT", "8080")``.

Contract
--------
``contract`` is a mapping of variable names to declarations, or an iterable of
bare names.  A declaration is ``None`` or a mapping with optional keys:

- ``required`` (bool, default ``True``): an optional variable (``False``) may be
  absent at runtime, so it needs a default somewhere;
- ``default``: any value; its presence gives the variable a contract default.
  The value itself never enters a finding;
- ``deprecated`` (bool, default ``False``): reads of the variable are flagged;
- ``replacement`` (str): the variable to use instead of a deprecated one.

Names are case-sensitive, must be non-empty and contain no whitespace or ``=``.
Malformed input raises :class:`TypeError` (wrong type) or :class:`ValueError`
(unusable name, negative line, unknown declaration key).

Findings
--------
- ``undeclared_read``: one per read of a variable the contract does not declare;
- ``unused_declaration``: one per declared variable that is never read;
- ``missing_default``: one per read of an optional variable that supplies no
  fallback while the contract declares no default either;
- ``deprecated_key``: one per read of a variable declared deprecated.

Findings are de-duplicated and sorted by kind in :data:`KINDS` order, then
variable name, path and line, so they never depend on input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "DEPRECATED_KEY",
    "KINDS",
    "MISSING_DEFAULT",
    "UNDECLARED_READ",
    "UNUSED_DECLARATION",
    "EnvVarFinding",
    "auditEnvVarContracts",
]

#: Finding kinds, in report order.
UNDECLARED_READ = "undeclared_read"
UNUSED_DECLARATION = "unused_declaration"
MISSING_DEFAULT = "missing_default"
DEPRECATED_KEY = "deprecated_key"
KINDS: tuple[str, ...] = (UNDECLARED_READ, UNUSED_DECLARATION, MISSING_DEFAULT, DEPRECATED_KEY)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

_REFERENCE_KEYS = frozenset({"name", "path", "line", "has_default"})
_DECLARATION_KEYS = frozenset({"required", "default", "deprecated", "replacement"})


@dataclass(frozen=True)
class EnvVarFinding:
    """One result of :func:`auditEnvVarContracts`.

    ``path`` and ``line`` locate the read that triggered the finding; an
    unused declaration has ``path=""`` and ``line=0``.
    """

    kind: str
    variable: str
    path: str
    line: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _Reference:
    name: str
    path: str
    line: int
    has_default: bool


@dataclass(frozen=True)
class _Declaration:
    required: bool
    has_default: bool
    deprecated: bool
    replacement: str | None


def _normalize_name(value: object, context: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{context} must be a string, got {type(value).__name__}")
    name = value.strip()
    if not name:
        raise ValueError(f"{context} must not be empty")
    if any(char.isspace() for char in name) or "=" in name:
        raise ValueError(f"{context} must be a plain variable name, got {value!r}")
    return name


def _flag(metadata: Mapping[str, object], key: str, default: bool, context: str) -> bool:
    value = metadata.get(key, default)
    if not isinstance(value, bool):
        raise TypeError(f"{context} has a non-boolean {key!r}")
    return value


def _check_keys(metadata: Mapping[object, object], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(str(key) for key in metadata if key not in allowed)
    if unknown:
        raise ValueError(f"{context} has unknown keys: {', '.join(unknown)}")


def _reference(item: object) -> _Reference:
    if isinstance(item, str):
        return _Reference(_normalize_name(item, "reference"), "", 0, False)
    if not isinstance(item, Mapping):
        raise TypeError(f"references must be strings or mappings, got {type(item).__name__}")
    _check_keys(item, _REFERENCE_KEYS, "reference")
    if "name" not in item:
        raise ValueError("reference mapping has no 'name'")
    name = _normalize_name(item["name"], "reference name")
    path = item.get("path", "")
    if not isinstance(path, str):
        raise TypeError(f"reference {name!r} has a non-string 'path'")
    line = item.get("line", 0)
    if isinstance(line, bool) or not isinstance(line, int):
        raise TypeError(f"reference {name!r} has a non-integer 'line'")
    if line < 0:
        raise ValueError(f"reference {name!r} has a negative 'line'")
    has_default = _flag(item, "has_default", False, f"reference {name!r}")
    return _Reference(name, path.replace("\\", "/"), line, has_default)


def _declaration(name: str, metadata: object) -> _Declaration:
    if metadata is None:
        return _Declaration(required=True, has_default=False, deprecated=False, replacement=None)
    if not isinstance(metadata, Mapping):
        raise TypeError(
            f"declaration {name!r} must be a mapping or None, got {type(metadata).__name__}"
        )
    context = f"declaration {name!r}"
    _check_keys(metadata, _DECLARATION_KEYS, context)
    replacement = metadata.get("replacement")
    if replacement is not None:
        replacement = _normalize_name(replacement, f"{context} replacement")
    return _Declaration(
        required=_flag(metadata, "required", True, context),
        has_default="default" in metadata,
        deprecated=_flag(metadata, "deprecated", False, context),
        replacement=replacement,
    )


def _declarations(contract: object) -> dict[str, _Declaration]:
    if isinstance(contract, Mapping):
        declarations: dict[str, _Declaration] = {}
        for raw_name, metadata in contract.items():
            name = _normalize_name(raw_name, "contract variable name")
            if name in declarations:
                raise ValueError(f"contract declares {name!r} more than once")
            declarations[name] = _declaration(name, metadata)
        return declarations
    if isinstance(contract, (str, bytes)) or not isinstance(contract, Iterable):
        raise TypeError(
            f"contract must be a mapping or an iterable of names, got {type(contract).__name__}"
        )
    return {
        _normalize_name(item, "contract declaration"): _declaration(item, None)
        for item in contract
    }


def _location(reference: _Reference) -> str:
    if not reference.path:
        return "an unknown location"
    if not reference.line:
        return reference.path
    return f"{reference.path}:{reference.line}"


def _read_finding(kind: str, reference: _Reference, message: str) -> EnvVarFinding:
    return EnvVarFinding(kind, reference.name, reference.path, reference.line, message)


def auditEnvVarContracts(references: object, contract: object) -> list[EnvVarFinding]:
    """Compare an inventory of env variable reads with the declared ``contract``.

    Args:
        references: An iterable of variable names or ``{"name", "path",
            "line", "has_default"}`` mappings.  See the module docstring.
        contract: A mapping of variable names to declarations (``None`` or a
            ``{"required", "default", "deprecated", "replacement"}`` mapping),
            or an iterable of variable names.

    Returns:
        A list of :class:`EnvVarFinding` sorted by kind in :data:`KINDS`
        order, then variable name, path and line.

    Raises:
        TypeError: When an argument, reference or declaration has the wrong type.
        ValueError: When a name is unusable, a line is negative, a key is
            unknown or a variable is declared twice.
    """
    if isinstance(references, (str, bytes, Mapping)) or not isinstance(references, Iterable):
        raise TypeError(
            f"references must be an iterable of reads, got {type(references).__name__}"
        )
    reads = [_reference(item) for item in references]
    declarations = _declarations(contract)

    findings: set[EnvVarFinding] = set()
    for reference in reads:
        where = _location(reference)
        declaration = declarations.get(reference.name)
        if declaration is None:
            findings.add(
                _read_finding(
                    UNDECLARED_READ,
                    reference,
                    f"env variable {reference.name!r} is read at {where} "
                    "but not declared in the contract",
                )
            )
            continue
        if not declaration.required and not declaration.has_default and not reference.has_default:
            findings.add(
                _read_finding(
                    MISSING_DEFAULT,
                    reference,
                    f"optional env variable {reference.name!r} is read at {where} "
                    "without a default in the read or the contract",
                )
            )
        if declaration.deprecated:
            advice = f"; use {declaration.replacement!r} instead" if declaration.replacement else ""
            findings.add(
                _read_finding(
                    DEPRECATED_KEY,
                    reference,
                    f"deprecated env variable {reference.name!r} is read at {where}{advice}",
                )
            )

    read_names = {reference.name for reference in reads}
    for name in declarations.keys() - read_names:
        findings.add(
            EnvVarFinding(
                UNUSED_DECLARATION,
                name,
                "",
                0,
                f"env variable {name!r} is declared in the contract but never read",
            )
        )

    return sorted(
        findings,
        key=lambda finding: (
            _KIND_ORDER[finding.kind],
            finding.variable,
            finding.path,
            finding.line,
        ),
    )
