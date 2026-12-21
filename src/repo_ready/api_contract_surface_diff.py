"""Diff two public API contract snapshots and classify every change.

A snapshot ("surface") maps module names to the public symbols they export,
and each symbol to its ordered parameter list::

    {
        "pkg.client": {
            "connect": [
                {"name": "host", "required": True},
                {"name": "timeout", "required": False},
            ],
        },
    }

A parameter's ``required`` flag defaults to ``False`` when omitted.
:func:`diff_api_contract_surface` compares an old and a new surface and
returns a :class:`ContractSurfaceDiff` whose changes are classified as:

- ``breaking``: removed modules, symbols or parameters, newly required
  parameters (added or tightened) and reordered parameters;
- ``additive``: new modules, symbols and optional parameters;
- ``compatible``: required parameters that became optional.

Every change carries a deterministic migration note, and changes are sorted
by module, symbol, parameter and kind.  Only the Python standard library is
used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

__all__ = [
    "ADDITIVE",
    "BREAKING",
    "COMPATIBLE",
    "SEVERITIES",
    "ContractSurfaceDiff",
    "SurfaceChange",
    "diff_api_contract_surface",
]

BREAKING = "breaking"
ADDITIVE = "additive"
COMPATIBLE = "compatible"
SEVERITIES = (BREAKING, ADDITIVE, COMPATIBLE)

_Params = dict[str, bool]
_Surface = dict[str, dict[str, _Params]]


@dataclass(frozen=True)
class SurfaceChange:
    """One classified difference between two contract surfaces.

    ``symbol`` and ``parameter`` are empty strings for module-level and
    symbol-level changes respectively.
    """

    kind: str
    severity: str
    module: str
    symbol: str
    parameter: str
    migration_note: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ContractSurfaceDiff:
    """All changes between two surfaces, sorted deterministically."""

    changes: tuple[SurfaceChange, ...]

    def by_severity(self, severity: str) -> tuple[SurfaceChange, ...]:
        if severity not in SEVERITIES:
            raise ValueError(f"unknown severity: {severity!r}")
        return tuple(change for change in self.changes if change.severity == severity)

    @property
    def breaking(self) -> tuple[SurfaceChange, ...]:
        return self.by_severity(BREAKING)

    @property
    def additive(self) -> tuple[SurfaceChange, ...]:
        return self.by_severity(ADDITIVE)

    @property
    def compatible(self) -> tuple[SurfaceChange, ...]:
        return self.by_severity(COMPATIBLE)

    @property
    def has_breaking(self) -> bool:
        return bool(self.breaking)

    def counts(self) -> dict[str, int]:
        return {severity: len(self.by_severity(severity)) for severity in SEVERITIES}

    def to_dict(self) -> dict:
        return {
            "counts": self.counts(),
            "changes": [change.to_dict() for change in self.changes],
        }


def _normalize_params(where: str, params: object) -> _Params:
    if isinstance(params, (str, bytes)) or not isinstance(params, Sequence):
        raise TypeError(f"{where}: parameters must be a sequence of mappings")
    normalized: _Params = {}
    for param in params:
        if not isinstance(param, Mapping):
            raise TypeError(f"{where}: each parameter must be a mapping")
        name = param.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{where}: parameter name must be a non-empty string")
        if name in normalized:
            raise ValueError(f"{where}: duplicate parameter {name!r}")
        required = param.get("required", False)
        if not isinstance(required, bool):
            raise TypeError(f"{where}: 'required' for {name!r} must be a bool")
        normalized[name] = required
    return normalized


def _normalize_surface(label: str, surface: object) -> _Surface:
    if not isinstance(surface, Mapping):
        raise TypeError(f"{label} surface must be a mapping of modules")
    normalized: _Surface = {}
    for module, symbols in surface.items():
        if not isinstance(module, str) or not module:
            raise ValueError(f"{label} surface: module names must be non-empty strings")
        if not isinstance(symbols, Mapping):
            raise TypeError(f"{label} surface: module {module!r} must map symbols")
        normalized[module] = {}
        for symbol, params in symbols.items():
            if not isinstance(symbol, str) or not symbol:
                raise ValueError(
                    f"{label} surface: symbol names in {module!r} must be non-empty strings"
                )
            where = f"{label} surface {module}.{symbol}"
            normalized[module][symbol] = _normalize_params(where, params)
    return normalized


def _change(
    kind: str, severity: str, note: str, module: str, symbol: str = "", parameter: str = ""
) -> SurfaceChange:
    return SurfaceChange(kind, severity, module, symbol, parameter, note)


def _diff_params(module: str, symbol: str, old: _Params, new: _Params) -> list[SurfaceChange]:
    qualified = f"{module}.{symbol}"
    changes: list[SurfaceChange] = []
    for name in sorted(old.keys() - new.keys()):
        changes.append(_change(
            "parameter_removed", BREAKING,
            f"Parameter '{name}' was removed from {qualified}; "
            f"stop passing '{name}' at every call site.",
            module, symbol, name,
        ))
    for name in sorted(new.keys() - old.keys()):
        if new[name]:
            changes.append(_change(
                "parameter_added", BREAKING,
                f"Required parameter '{name}' was added to {qualified}; "
                f"pass a value for '{name}' at every call site.",
                module, symbol, name,
            ))
        else:
            changes.append(_change(
                "parameter_added", ADDITIVE,
                f"Optional parameter '{name}' was added to {qualified}; "
                "no caller changes are needed.",
                module, symbol, name,
            ))
    for name in sorted(old.keys() & new.keys()):
        if not old[name] and new[name]:
            changes.append(_change(
                "parameter_now_required", BREAKING,
                f"Parameter '{name}' of {qualified} is now required; "
                f"pass '{name}' explicitly wherever it was omitted.",
                module, symbol, name,
            ))
        elif old[name] and not new[name]:
            changes.append(_change(
                "parameter_now_optional", COMPATIBLE,
                f"Parameter '{name}' of {qualified} is now optional; "
                "existing calls keep working unchanged.",
                module, symbol, name,
            ))
    old_order = [name for name in old if name in new]
    new_order = [name for name in new if name in old]
    if old_order != new_order:
        changes.append(_change(
            "parameters_reordered", BREAKING,
            f"Parameters of {qualified} were reordered from ({', '.join(old_order)}) "
            f"to ({', '.join(new_order)}); switch positional calls to keyword arguments.",
            module, symbol,
        ))
    return changes


def _sort_key(change: SurfaceChange) -> tuple:
    return (change.module, change.symbol, change.parameter, change.kind)


def diff_api_contract_surface(
    old_surface: Mapping[str, Mapping[str, Sequence[Mapping[str, object]]]],
    new_surface: Mapping[str, Mapping[str, Sequence[Mapping[str, object]]]],
) -> ContractSurfaceDiff:
    """Compare two contract surfaces and classify every difference.

    Raises ``TypeError`` or ``ValueError`` when either surface is malformed
    (wrong container types, empty names, duplicate parameters or a
    non-bool ``required`` flag).
    """
    old = _normalize_surface("old", old_surface)
    new = _normalize_surface("new", new_surface)
    changes: list[SurfaceChange] = []
    for module in sorted(old.keys() - new.keys()):
        changes.append(_change(
            "module_removed", BREAKING,
            f"Module '{module}' was removed; replace every import of '{module}'.",
            module,
        ))
    for module in sorted(new.keys() - old.keys()):
        changes.append(_change(
            "module_added", ADDITIVE,
            f"Module '{module}' was added; no caller changes are needed.",
            module,
        ))
    for module in sorted(old.keys() & new.keys()):
        old_symbols, new_symbols = old[module], new[module]
        for symbol in sorted(old_symbols.keys() - new_symbols.keys()):
            changes.append(_change(
                "symbol_removed", BREAKING,
                f"Symbol '{module}.{symbol}' was removed; replace every use of '{symbol}'.",
                module, symbol,
            ))
        for symbol in sorted(new_symbols.keys() - old_symbols.keys()):
            changes.append(_change(
                "symbol_added", ADDITIVE,
                f"Symbol '{module}.{symbol}' was added; no caller changes are needed.",
                module, symbol,
            ))
        for symbol in sorted(old_symbols.keys() & new_symbols.keys()):
            changes.extend(
                _diff_params(module, symbol, old_symbols[symbol], new_symbols[symbol])
            )
    return ContractSurfaceDiff(tuple(sorted(changes, key=_sort_key)))
