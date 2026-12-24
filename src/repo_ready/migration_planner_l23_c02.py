"""Deterministic schema diff and safe migration/rollback planner (stdlib only).

``plan_migration(base, target)`` compares two :class:`Schema` objects from
``sql_schema_model_l23_c02`` and returns a :class:`MigrationPlan`:

* table adds and drops, column adds, drops and type / nullability / default
  changes, and index adds, drops and rebuilds (same name, new definition);
* every :class:`Operation` carries a risk level:
  ``safe`` (metadata-only or additive), ``lock_warning`` (takes long locks or
  may fail on populated tables) or ``destructive`` (can lose data);
* ordered forward SQL: index drops, table drops, column drops, column
  alterations, column adds, table creates (referenced tables first), then
  index creates;
* rollback SQL in exact reverse order, but only when *every* operation has a
  lossless inverse. Otherwise ``rollback_sql`` is empty and
  ``irreversible_operations`` lists the blocking operations.

Known limits (fail closed): primary key changes and foreign key changes on
tables that exist in both schemas raise :class:`SchemaValidationError`, since
they are not diffed. Column order is ignored. SQL is generic, with
PostgreSQL-style ``ALTER COLUMN`` clauses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .sql_schema_model_l23_c02 import Column, Index, Schema, SchemaValidationError, Table

__all__ = [
    "RISK_LEVELS",
    "Operation",
    "MigrationPlan",
    "plan_migration",
]

RISK_LEVELS: Tuple[str, ...] = ("safe", "lock_warning", "destructive")
_RISK_RANK: Dict[str, int] = {level: i for i, level in enumerate(RISK_LEVELS)}

_INT_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_VARCHAR_RE = re.compile(r"^VARCHAR\((\d+)\)$")


@dataclass(frozen=True)
class Operation:
    """One schema change.

    ``forward`` and ``rollback`` are tuples of SQL statements. ``rollback`` is
    ``None`` when no lossless inverse exists.
    """

    kind: str
    table: str
    target: str
    risk: str
    forward: Tuple[str, ...]
    rollback: Optional[Tuple[str, ...]]
    description: str

    @property
    def reversible(self) -> bool:
        """True when this operation has a lossless rollback."""
        return self.rollback is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered operations between two schemas plus the aggregate risk."""

    operations: Tuple[Operation, ...]

    @property
    def risk(self) -> str:
        """Highest risk among operations; ``safe`` for an empty plan."""
        if not self.operations:
            return "safe"
        return max((op.risk for op in self.operations), key=lambda r: _RISK_RANK[r])

    @property
    def forward_sql(self) -> Tuple[str, ...]:
        """All forward statements in execution order."""
        return tuple(stmt for op in self.operations for stmt in op.forward)

    @property
    def irreversible_operations(self) -> Tuple[Operation, ...]:
        """Operations without a lossless rollback."""
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def is_reversible(self) -> bool:
        """True when every operation can be rolled back losslessly."""
        return not self.irreversible_operations

    @property
    def rollback_sql(self) -> Tuple[str, ...]:
        """Rollback statements in reverse order; empty unless the plan is reversible."""
        if not self.is_reversible:
            return ()
        return tuple(
            stmt for op in reversed(self.operations) for stmt in (op.rollback or ())
        )


def _risk_max(levels: Iterable[str]) -> str:
    return max(levels, key=lambda r: _RISK_RANK[r], default="safe")


def _column_def(col: Column) -> str:
    parts = [col.name, col.type]
    if not col.nullable:
        parts.append("NOT NULL")
    if col.default is not None:
        parts.extend(["DEFAULT", col.default])
    return " ".join(parts)


def _create_table_sql(table: Table) -> str:
    items = [_column_def(c) for c in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY ({', '.join(table.primary_key)})")
    for fk in table.foreign_keys:
        items.append(
            f"FOREIGN KEY ({', '.join(fk.columns)}) REFERENCES {fk.ref_table} "
            f"({', '.join(fk.ref_columns)})"
        )
    return f"CREATE TABLE {table.name} ({', '.join(items)})"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return (
        f"CREATE {unique}INDEX {index.name} ON {index.table} "
        f"({', '.join(index.columns)})"
    )


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {index.name}"


def _toposort(names: Iterable[str], deps: Dict[str, Sequence[str]]) -> List[str]:
    """Return ``names`` ordered so that each name follows its dependencies.

    Ties are broken alphabetically for determinism. Raises
    :class:`SchemaValidationError` on a dependency cycle.
    """
    remaining = set(names)
    ordered: List[str] = []
    while remaining:
        ready = sorted(
            n for n in remaining if all(d not in remaining or d == n for d in deps.get(n, ()))
        )
        if not ready:
            raise SchemaValidationError(
                f"foreign key dependency cycle among tables: {', '.join(sorted(remaining))}"
            )
        ordered.extend(ready)
        remaining.difference_update(ready)
    return ordered


def _int_widening(old: str, new: str) -> bool:
    if old in _INT_RANK and new in _INT_RANK:
        return _INT_RANK[new] > _INT_RANK[old]
    old_m, new_m = _VARCHAR_RE.match(old), _VARCHAR_RE.match(new)
    if old_m and new_m:
        return int(new_m.group(1)) > int(old_m.group(1))
    return False


def _type_change_risk(old: str, new: str) -> str:
    # Widening rewrites the table (lock_warning); narrowing may discard data.
    return "lock_warning" if _int_widening(old, new) else "destructive"


def _make_op(
    kind: str,
    table: str,
    target: str,
    risk: str,
    forward: Sequence[str],
    rollback: Optional[Sequence[str]],
    description: str,
) -> Operation:
    return Operation(
        kind=kind,
        table=table,
        target=target,
        risk=risk,
        forward=tuple(forward),
        rollback=None if rollback is None else tuple(rollback),
        description=description,
    )


def _column_change_op(table: str, old: Column, new: Column) -> Optional[Operation]:
    """Build one operation for every attribute that differs on a column."""
    forward: List[str] = []
    back_parts: List[List[str]] = []  # one rollback group per forward part
    risks: List[str] = []
    reversible = True
    changes: List[str] = []
    prefix = f"ALTER TABLE {table} ALTER COLUMN {new.name}"

    if old.type != new.type:
        changes.append(f"type {old.type} -> {new.type}")
        forward.append(f"{prefix} TYPE {new.type}")
        back_parts.append([f"{prefix} TYPE {old.type}"])
        if _int_widening(old.type, new.type):
            risks.append("lock_warning")
        else:
            risks.append("destructive")
            reversible = False

    if old.nullable != new.nullable:
        if new.nullable:
            changes.append("NOT NULL dropped")
            forward.append(f"{prefix} DROP NOT NULL")
            back_parts.append([f"{prefix} SET NOT NULL"])
            risks.append("safe")
        else:
            changes.append("NOT NULL added")
            forward.append(f"{prefix} SET NOT NULL")
            back_parts.append([f"{prefix} DROP NOT NULL"])
            risks.append("lock_warning")

    if old.default != new.default:
        changes.append(f"default {old.default} -> {new.default}")
        if new.default is None:
            forward.append(f"{prefix} DROP DEFAULT")
        else:
            forward.append(f"{prefix} SET DEFAULT {new.default}")
        if old.default is None:
            back_parts.append([f"{prefix} DROP DEFAULT"])
        else:
            back_parts.append([f"{prefix} SET DEFAULT {old.default}"])
        risks.append("safe")

    if not forward:
        return None
    rollback: Optional[List[str]] = None
    if reversible:
        rollback = [stmt for group in reversed(back_parts) for stmt in group]
    return _make_op(
        kind="column_alter",
        table=table,
        target=new.name,
        risk=_risk_max(risks),
        forward=forward,
        rollback=rollback,
        description=f"alter column {table}.{new.name}: " + "; ".join(changes),
    )


def _column_add_op(table: str, col: Column) -> Operation:
    # A NOT NULL column without a default cannot be added to a populated table.
    risk = "safe" if (col.nullable or col.default is not None) else "lock_warning"
    return _make_op(
        kind="column_add",
        table=table,
        target=col.name,
        risk=risk,
        forward=[f"ALTER TABLE {table} ADD COLUMN {_column_def(col)}"],
        rollback=[f"ALTER TABLE {table} DROP COLUMN {col.name}"],
        description=f"add column {table}.{col.name}",
    )


def _column_drop_op(table: str, col: Column) -> Operation:
    return _make_op(
        kind="column_drop",
        table=table,
        target=col.name,
        risk="destructive",
        forward=[f"ALTER TABLE {table} DROP COLUMN {col.name}"],
        rollback=None,
        description=f"drop column {table}.{col.name} (data loss)",
    )


def _table_create_op(table: Table) -> Operation:
    return _make_op(
        kind="table_create",
        table=table.name,
        target=table.name,
        risk="safe",
        forward=[_create_table_sql(table)],
        rollback=[f"DROP TABLE {table.name}"],
        description=f"create table {table.name}",
    )


def _table_drop_op(table: Table) -> Operation:
    return _make_op(
        kind="table_drop",
        table=table.name,
        target=table.name,
        risk="destructive",
        forward=[f"DROP TABLE {table.name}"],
        rollback=None,
        description=f"drop table {table.name} (data loss)",
    )


def _index_create_op(index: Index, kind: str = "index_create", risk: Optional[str] = None) -> Operation:
    if risk is None:
        risk = "lock_warning" if index.unique else "safe"
    return _make_op(
        kind=kind,
        table=index.table,
        target=index.name,
        risk=risk,
        forward=[_create_index_sql(index)],
        rollback=[_drop_index_sql(index)],
        description=f"create index {index.name} on {index.table}",
    )


def _index_drop_op(index: Index, kind: str = "index_drop") -> Operation:
    return _make_op(
        kind=kind,
        table=index.table,
        target=index.name,
        risk="safe",
        forward=[_drop_index_sql(index)],
        rollback=[_create_index_sql(index)],
        description=f"drop index {index.name} on {index.table}",
    )


def _table_order(tables: Dict[str, Table], names: Iterable[str]) -> List[str]:
    """Order ``names`` so that referenced tables come before referencing ones."""
    selected = set(names)
    deps = {
        n: sorted({fk.ref_table for fk in tables[n].foreign_keys if fk.ref_table in selected and fk.ref_table != n})
        for n in selected
    }
    return _toposort(selected, deps)


def _check_shared_table(old: Table, new: Table) -> None:
    if old.primary_key != new.primary_key:
        raise SchemaValidationError(
            f"primary key change on table {old.name!r} is not supported by the planner"
        )
    if set(old.foreign_keys) != set(new.foreign_keys):
        raise SchemaValidationError(
            f"foreign key change on table {old.name!r} is not supported by the planner"
        )


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Diff ``base`` against ``target`` and return an ordered, risk-classified plan.

    Phase order: index drops, table drops (referencing tables first), column
    drops, column alterations, column adds, table creates (referenced tables
    first), index creates. Index rebuilds are split across the drop and create
    phases. Raises :class:`SchemaValidationError` for non-Schema inputs or for
    primary key / foreign key changes on tables present in both schemas.
    """
    if not isinstance(base, Schema) or not isinstance(target, Schema):
        raise SchemaValidationError("plan_migration expects two Schema objects")

    base_tables = base.table_map()
    target_tables = target.table_map()
    base_indexes = base.index_map()
    target_indexes = target.index_map()

    added_tables = sorted(set(target_tables) - set(base_tables))
    dropped_tables = sorted(set(base_tables) - set(target_tables))
    shared_tables = sorted(set(base_tables) & set(target_tables))

    added_indexes = sorted(set(target_indexes) - set(base_indexes))
    dropped_indexes = sorted(set(base_indexes) - set(target_indexes))
    rebuilt_indexes = sorted(
        name
        for name in set(base_indexes) & set(target_indexes)
        if base_indexes[name] != target_indexes[name]
    )

    for name in shared_tables:
        _check_shared_table(base_tables[name], target_tables[name])

    ops: List[Operation] = []

    # 1. index drops (plain drops, then the drop half of rebuilds)
    for name in dropped_indexes:
        ops.append(_index_drop_op(base_indexes[name]))
    for name in rebuilt_indexes:
        ops.append(_index_drop_op(base_indexes[name], kind="index_rebuild_drop"))

    # 2. table drops: referencing tables are dropped before the tables they reference
    for name in reversed(_table_order(base_tables, dropped_tables)):
        ops.append(_table_drop_op(base_tables[name]))

    # 3. column drops, 4. column alterations, 5. column adds (shared tables)
    for name in shared_tables:
        old_t, new_t = base_tables[name], target_tables[name]
        old_cols, new_cols = old_t.column_map(), new_t.column_map()
        for col_name in sorted(set(old_cols) - set(new_cols)):
            ops.append(_column_drop_op(name, old_cols[col_name]))
    for name in shared_tables:
        old_t, new_t = base_tables[name], target_tables[name]
        old_cols, new_cols = old_t.column_map(), new_t.column_map()
        for col_name in sorted(set(old_cols) & set(new_cols)):
            op = _column_change_op(name, old_cols[col_name], new_cols[col_name])
            if op is not None:
                ops.append(op)
    for name in shared_tables:
        old_t, new_t = base_tables[name], target_tables[name]
        old_cols, new_cols = old_t.column_map(), new_t.column_map()
        for col_name in sorted(set(new_cols) - set(old_cols)):
            ops.append(_column_add_op(name, new_cols[col_name]))

    # 6. table creates (referenced tables first)
    for name in _table_order(target_tables, added_tables):
        ops.append(_table_create_op(target_tables[name]))

    # 7. index creates (create half of rebuilds last)
    for name in added_indexes:
        ops.append(_index_create_op(target_indexes[name]))
    for name in rebuilt_indexes:
        ops.append(
            _index_create_op(target_indexes[name], kind="index_rebuild_create", risk="lock_warning")
        )

    return MigrationPlan(operations=tuple(ops))
