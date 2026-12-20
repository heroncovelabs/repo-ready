"""Report per-module type-annotation coverage for a set of function signatures.

``auditTypingCoverage(functions)`` inspects an injected inventory of function
signatures -- for example one gathered by walking a source tree -- and
returns one :class:`TypingCoverageReport` per module.  Nothing is read from
disk, imported or executed: the result depends only on the supplied records.

Record shape
------------
Each function record is a mapping with:

- ``module``: the dotted module name (non-blank string);
- ``name``: the function name, qualified as the caller likes (non-blank);
- ``params``: an iterable of parameters, each either a bare name (an
  unannotated parameter) or a mapping with ``name`` and an optional
  ``annotation``; defaults to no parameters;
- ``returns``: the return annotation, or ``None`` when it is missing.

An annotation counts as present when it is a non-blank string; ``None`` or a
blank string means it is missing.  A leading ``self`` or ``cls`` parameter is
the implicit receiver of a method and is neither counted nor reported.

Coverage
--------
Every counted parameter and every return value is one annotation *slot*.
A module's ``coverage`` is its annotated slots divided by its total slots.
A function is *fully typed* when all of its slots are annotated.
``missing`` lists every unannotated slot as ``(function, target)`` where
``target`` is the parameter name or ``"return"``, sorted by function name and
then in signature order.  Reports are sorted by module name, so the result is
independent of the input order of modules.

Errors
------
``TypeError`` when ``functions`` is a bare string or not iterable, a record
or parameter has the wrong type, or an annotation is neither a string nor
``None``.  ``ValueError`` for a blank module, function or parameter name, or
a parameter name repeated within one function.  Error messages name the kind
of value at fault, never the value itself.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "RETURN_TARGET",
    "TypingCoverageReport",
    "auditTypingCoverage",
    "audit_typing_coverage",
]

#: The ``target`` used in :attr:`TypingCoverageReport.missing` for a return value.
RETURN_TARGET = "return"

_RECEIVER_NAMES = frozenset({"self", "cls"})


@dataclass(frozen=True)
class TypingCoverageReport:
    """Type-annotation coverage of the functions of one module."""

    module: str
    function_count: int
    fully_typed_functions: int
    total_slots: int
    annotated_slots: int
    untyped_params: int
    missing_returns: int
    missing: tuple[tuple[str, str], ...]

    @property
    def coverage(self) -> float:
        """Annotated slots divided by total slots (``1.0`` when there is none)."""
        if not self.total_slots:
            return 1.0
        return self.annotated_slots / self.total_slots

    @property
    def is_fully_typed(self) -> bool:
        """``True`` when no annotation is missing in the module."""
        return not self.missing

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the report with coverage rounded to 4 places."""
        return {
            "module": self.module,
            "function_count": self.function_count,
            "fully_typed_functions": self.fully_typed_functions,
            "total_slots": self.total_slots,
            "annotated_slots": self.annotated_slots,
            "untyped_params": self.untyped_params,
            "missing_returns": self.missing_returns,
            "coverage": round(self.coverage, 4),
            "missing": [list(entry) for entry in self.missing],
        }


@dataclass(frozen=True)
class _Function:
    """One validated signature: its unannotated parameters and return."""

    module: str
    name: str
    param_count: int
    untyped_params: tuple[str, ...]
    return_missing: bool


def auditTypingCoverage(functions: Iterable[Mapping[str, object]]) -> list[TypingCoverageReport]:
    """Return one :class:`TypingCoverageReport` per module, sorted by module name.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for blank
    names or a parameter repeated within one function.
    """
    if isinstance(functions, (str, bytes, bytearray)) or not isinstance(functions, Iterable):
        raise TypeError("functions must be an iterable of function records")
    by_module: dict[str, list[_Function]] = {}
    for record in functions:
        function = _parse_function(record)
        by_module.setdefault(function.module, []).append(function)
    return [_module_report(module, by_module[module]) for module in sorted(by_module)]


#: Snake-case spelling of :func:`auditTypingCoverage`.
audit_typing_coverage = auditTypingCoverage


def _module_report(module: str, functions: list[_Function]) -> TypingCoverageReport:
    """Aggregate the validated signatures of one module."""
    ordered = sorted(functions, key=lambda function: function.name)
    missing: list[tuple[str, str]] = []
    total_slots = 0
    fully_typed = 0
    for function in ordered:
        total_slots += function.param_count + 1
        missing.extend((function.name, param) for param in function.untyped_params)
        if function.return_missing:
            missing.append((function.name, RETURN_TARGET))
        if not function.untyped_params and not function.return_missing:
            fully_typed += 1
    return TypingCoverageReport(
        module=module,
        function_count=len(ordered),
        fully_typed_functions=fully_typed,
        total_slots=total_slots,
        annotated_slots=total_slots - len(missing),
        untyped_params=sum(len(function.untyped_params) for function in ordered),
        missing_returns=sum(function.return_missing for function in ordered),
        missing=tuple(missing),
    )


def _parse_function(record: object) -> _Function:
    """Validate one function record and extract its unannotated slots."""
    if not isinstance(record, Mapping):
        raise TypeError("function record must be a mapping")
    module = _check_name(record.get("module"), "module name")
    name = _check_name(record.get("name"), "function name")
    params = record.get("params", ())
    if isinstance(params, (str, bytes, bytearray)) or not isinstance(params, Iterable):
        raise TypeError("params must be an iterable of parameters")

    seen: set[str] = set()
    counted = 0
    untyped: list[str] = []
    for position, param in enumerate(params):
        param_name, annotated = _parse_param(param)
        if param_name in seen:
            raise ValueError("parameter name must not repeat within a function")
        seen.add(param_name)
        if position == 0 and param_name in _RECEIVER_NAMES:
            continue
        counted += 1
        if not annotated:
            untyped.append(param_name)
    return _Function(
        module=module,
        name=name,
        param_count=counted,
        untyped_params=tuple(untyped),
        return_missing=not _is_annotated(record.get("returns")),
    )


def _parse_param(param: object) -> tuple[str, bool]:
    """Return a parameter's name and whether it carries an annotation."""
    if isinstance(param, str):
        return _check_name(param, "parameter name"), False
    if not isinstance(param, Mapping):
        raise TypeError("parameter must be a name or a mapping")
    return _check_name(param.get("name"), "parameter name"), _is_annotated(param.get("annotation"))


def _is_annotated(annotation: object) -> bool:
    """Return whether ``annotation`` is present, rejecting non-string values."""
    if annotation is None:
        return False
    if not isinstance(annotation, str):
        raise TypeError(f"annotation must be a string or None, got {type(annotation).__name__}")
    return bool(annotation.strip())


def _check_name(name: object, what: str) -> str:
    """Return ``name`` unless it is not a non-blank string."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be a string, got {type(name).__name__}")
    if not name.strip():
        raise ValueError(f"{what} must not be blank")
    return name
