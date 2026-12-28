"""CSV schema validation (variant d28c-243): headers, required columns, coercions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

VARIANT = "d28c-243"


def _to_bool(text: str) -> bool:
    low = text.lower()
    if low in ("true", "1", "yes"):
        return True
    if low in ("false", "0", "no"):
        return False
    raise ValueError(text)


_COERCERS: dict[str, Callable[[str], Any]] = {
    "str": str,
    "int": int,
    "float": float,
    "bool": _to_bool,
}


@dataclass(frozen=True)
class Column:
    name: str
    type: str = "str"
    required: bool = True


@dataclass(frozen=True)
class RowError:
    row: int  # 1-based data row number
    column: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    header_errors: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.header_errors and not self.errors


def validate_schema(columns: Sequence[Column]) -> None:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    seen: set[str] = set()
    for col in columns:
        if not isinstance(col, Column):
            raise TypeError("columns must contain Column instances")
        if not isinstance(col.name, str) or not col.name:
            raise ValueError("column name must be a non-empty string")
        if col.type not in _COERCERS:
            raise ValueError(f"unsupported type: {col.type!r}")
        if col.name in seen:
            raise ValueError(f"duplicate column: {col.name!r}")
        seen.add(col.name)


def coerce_value(text: str, type_name: str) -> Any:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if type_name not in _COERCERS:
        raise ValueError(f"unsupported type: {type_name!r}")
    return _COERCERS[type_name](text.strip() if type_name != "str" else text)


def validate_csv(
    header: Sequence[str], records: Sequence[Sequence[str]], columns: Sequence[Column]
) -> ValidationResult:
    """Validate ``records`` against ``columns``; output ordering is deterministic."""
    validate_schema(columns)
    if isinstance(header, (str, bytes)) or not all(isinstance(h, str) for h in header):
        raise TypeError("header must be a sequence of strings")
    if isinstance(records, (str, bytes)):
        raise TypeError("records must be a sequence of rows")
    head = [h.strip() for h in header]
    problems: list[str] = []
    seen: set[str] = set()
    for h in head:
        if h in seen:
            problems.append(f"duplicate header: {h}")
        seen.add(h)
    for col in columns:
        if col.required and col.name not in seen:
            problems.append(f"missing required column: {col.name}")
    known = {c.name for c in columns}
    for h in sorted(seen - known):
        problems.append(f"unexpected column: {h}")
    problems = sorted(set(problems))
    by_name = {c.name: c for c in columns}
    rows: list[dict[str, Any]] = []
    errors: list[RowError] = []
    if any(p.startswith(("missing", "duplicate")) for p in problems):
        return ValidationResult(tuple(problems), (), ())
    for i, rec in enumerate(records, start=1):
        if isinstance(rec, (str, bytes)):
            raise TypeError("each record must be a sequence of strings")
        if len(rec) != len(head):
            errors.append(RowError(i, "", f"expected {len(head)} fields, got {len(rec)}"))
            continue
        out: dict[str, Any] = {}
        bad = False
        for name, raw in zip(head, rec):
            col = by_name.get(name)
            if col is None:
                continue
            if raw.strip() == "":
                if col.required:
                    errors.append(RowError(i, name, "required value is empty"))
                    bad = True
                else:
                    out[name] = None
                continue
            try:
                out[name] = coerce_value(raw, col.type)
            except ValueError:
                errors.append(RowError(i, name, f"cannot coerce {raw!r} to {col.type}"))
                bad = True
        if not bad:
            rows.append(out)
    errors.sort(key=lambda e: (e.row, e.column, e.message))
    return ValidationResult(tuple(problems), tuple(rows), tuple(errors))
