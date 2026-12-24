"""Diff two SQL schemas and plan an ordered, risk-classified migration with rollback.

Pure standard library.  :func:`diff_schemas` compares a base and a target
:class:`~repo_ready.sql_schema_model_l23_c02.Schema` and returns one
:class:`SchemaChange` per difference.  :func:`plan_migration` turns those
changes into a :class:`MigrationPlan` of :class:`MigrationOperation` objects,
each with PostgreSQL-flavoured forward SQL, a risk level and, where the
change is lossless, the SQL that undoes it.

Risk levels (:data:`RISK_LEVELS`):

``safe``
    Metadata-only or additive with no impact on existing rows: new tables,
    nullable or defaulted columns, default changes, dropping a ``NOT NULL``,
    dropping an index or constraint, indexes on brand-new tables.
``lock_warning``
    Takes heavy locks, rewrites or scans the table, or can fail on existing
    data: ``NOT NULL`` columns without a default, widening type changes,
    ``SET NOT NULL``, building or rebuilding indexes on existing tables,
    adding constraints to existing tables.
``destructive``
    Loses data: dropping a table or column, and narrowing or unrelated type
    changes.  These operations have no rollback SQL.

Operations run in :data:`CHANGE_KINDS` order so dependencies hold: obsolete
constraints and indexes go first, tables are dropped referencing-first and
created referenced-first, and new constraints come last.  Within a kind,
operations are sorted by table then name.  The rollback script undoes the
reversible operations in reverse order.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_c02 import (
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_ddl,
    quote_ident,
    render_column,
    render_constraint,
    render_create_index,
    render_create_table,
)

__all__ = [
    "CHANGE_KINDS",
    "RISK_LEVELS",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaChange",
    "diff_schemas",
    "plan_migration",
]

RISK_LEVELS = ("safe", "lock_warning", "destructive")

#: Kinds of change, in the order their operations execute.
CHANGE_KINDS = (
    "drop_constraint",
    "drop_index",
    "drop_table",
    "add_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "drop_column",
    "add_index",
    "rebuild_index",
    "add_constraint",
)

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_TYPE_RE = re.compile(r"([A-Z ]+?)(?:\((\d+)\))?")

SchemaObject = Table | Column | Index | Constraint


@dataclass(frozen=True)
class SchemaChange:
    """One difference between base and target; ``before``/``after`` are model objects."""

    kind: str
    table: str
    name: str
    before: SchemaObject | None = None
    after: SchemaObject | None = None


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    name: str
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] = ()

    @property
    def reversible(self) -> bool:
        return bool(self.rollback_sql)


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Statements undoing every reversible operation, last operation first."""
        return tuple(sql for op in reversed(self.operations) for sql in op.rollback_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def is_reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default="safe")


# --------------------------------------------------------------------------- diff


def diff_schemas(base: Schema, target: Schema) -> tuple[SchemaChange, ...]:
    """Return the changes turning ``base`` into ``target`` in execution order."""
    base_tables = {t.name: t for t in base.tables}
    target_tables = {t.name: t for t in target.tables}
    kept = base_tables.keys() & target_tables.keys()
    changes: list[SchemaChange] = []

    for name in base_tables.keys() - target_tables.keys():
        changes.append(SchemaChange("drop_table", name, name, before=base_tables[name]))
    for name in target_tables.keys() - base_tables.keys():
        changes.append(SchemaChange("add_table", name, name, after=target_tables[name]))
    for name in kept:
        changes.extend(_diff_table(base_tables[name], target_tables[name]))
    changes.extend(_diff_indexes(base.indexes, target.indexes, kept))

    drop_rank = _table_rank(base.tables, base_tables.keys() - target_tables.keys(), reverse=True)
    add_rank = _table_rank(target.tables, target_tables.keys() - base_tables.keys(), reverse=False)

    def sort_key(change: SchemaChange) -> tuple[int, int, str, str]:
        rank = {"drop_table": drop_rank, "add_table": add_rank}.get(change.kind, {})
        return (CHANGE_KINDS.index(change.kind), rank.get(change.table, 0), change.table, change.name)

    return tuple(sorted(changes, key=sort_key))


def _diff_table(base: Table, target: Table) -> list[SchemaChange]:
    table = base.name
    changes: list[SchemaChange] = []
    for column in base.columns:
        after = target.column(column.name)
        if after is None:
            changes.append(SchemaChange("drop_column", table, column.name, before=column))
            continue
        for kind, attr in (
            ("alter_column_type", "data_type"),
            ("alter_column_nullability", "nullable"),
            ("alter_column_default", "default"),
        ):
            if getattr(column, attr) != getattr(after, attr):
                changes.append(SchemaChange(kind, table, column.name, before=column, after=after))
    for column in target.columns:
        if base.column(column.name) is None:
            changes.append(SchemaChange("add_column", table, column.name, after=column))

    base_constraints = {c.name: c for c in base.constraints}
    target_constraints = {c.name: c for c in target.constraints}
    for name, constraint in base_constraints.items():
        if target_constraints.get(name) != constraint:
            changes.append(SchemaChange("drop_constraint", table, name, before=constraint))
    for name, constraint in target_constraints.items():
        if base_constraints.get(name) != constraint:
            changes.append(SchemaChange("add_constraint", table, name, after=constraint))
    return changes


def _diff_indexes(
    base: tuple[Index, ...], target: tuple[Index, ...], kept_tables: set[str]
) -> list[SchemaChange]:
    # Indexes on dropped tables disappear with the table, so they are not compared.
    base_indexes = {i.name: i for i in base if i.table in kept_tables}
    target_indexes = {i.name: i for i in target}
    changes = []
    for name in base_indexes.keys() | target_indexes.keys():
        before, after = base_indexes.get(name), target_indexes.get(name)
        if before == after:
            continue
        if before is None:
            changes.append(SchemaChange("add_index", after.table, name, after=after))
        elif after is None:
            changes.append(SchemaChange("drop_index", before.table, name, before=before))
        else:
            changes.append(SchemaChange("rebuild_index", after.table, name, before=before, after=after))
    return changes


def _table_rank(tables: tuple[Table, ...], subset: set[str], *, reverse: bool) -> dict[str, int]:
    """Rank ``subset`` so referenced tables come first (or last when ``reverse``).

    Tables caught in a reference cycle keep name order after the others.
    """
    depends = {
        t.name: {c.ref_table for c in t.constraints if c.kind == "foreign_key"} & subset - {t.name}
        for t in tables
        if t.name in subset
    }
    order: list[str] = []
    ready = [name for name, deps in depends.items() if not deps]
    heapq.heapify(ready)
    while ready:
        name = heapq.heappop(ready)
        order.append(name)
        for other, deps in depends.items():
            if name in deps:
                deps.discard(name)
                if not deps:
                    heapq.heappush(ready, other)
    order += sorted(subset - set(order))
    if reverse:
        order.reverse()
    return {name: rank for rank, name in enumerate(order)}


# --------------------------------------------------------------------------- planning


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``; strings are parsed as DDL."""
    base_schema = parse_ddl(base) if isinstance(base, str) else base
    target_schema = parse_ddl(target) if isinstance(target, str) else target
    new_tables = {t.name for t in target_schema.tables} - {t.name for t in base_schema.tables}
    return MigrationPlan(
        tuple(_plan_change(c, new_tables) for c in diff_schemas(base_schema, target_schema))
    )


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _plan_change(change: SchemaChange, new_tables: set[str]) -> MigrationOperation:
    kind, table, name = change.kind, change.table, change.name
    before, after = change.before, change.after
    q_name = quote_ident(name)

    def op(risk: str, reason: str, forward: tuple[str, ...], rollback: tuple[str, ...] = ()) -> MigrationOperation:
        return MigrationOperation(kind, table, name, risk, reason, forward, rollback)

    if kind == "add_table":
        return op("safe", "new table", (render_create_table(after),), (f"DROP TABLE {q_name};",))
    if kind == "drop_table":
        return op("destructive", "drops the table and all of its rows", (f"DROP TABLE {q_name};",))
    if kind == "add_column":
        drop = (_alter(table, f"DROP COLUMN {q_name}"),)
        forward = (_alter(table, f"ADD COLUMN {render_column(after)}"),)
        if after.nullable or after.default is not None:
            return op("safe", "nullable or defaulted column", forward, drop)
        return op("lock_warning", "NOT NULL column without default fails on populated tables", forward, drop)
    if kind == "drop_column":
        return op("destructive", "drops the column and its data", (_alter(table, f"DROP COLUMN {q_name}"),))
    if kind == "alter_column_type":
        forward = (_alter(table, f"ALTER COLUMN {q_name} TYPE {after.data_type}"),)
        if _is_widening(before.data_type, after.data_type):
            rollback = (_alter(table, f"ALTER COLUMN {q_name} TYPE {before.data_type}"),)
            return op("lock_warning", "widening type change rewrites the table", forward, rollback)
        return op("destructive", f"{before.data_type} -> {after.data_type} may truncate or reject data", forward)
    if kind == "alter_column_nullability":
        set_not_null = _alter(table, f"ALTER COLUMN {q_name} SET NOT NULL")
        drop_not_null = _alter(table, f"ALTER COLUMN {q_name} DROP NOT NULL")
        if after.nullable:
            return op("safe", "relaxes NOT NULL", (drop_not_null,), (set_not_null,))
        return op("lock_warning", "SET NOT NULL scans the table and fails on NULLs", (set_not_null,), (drop_not_null,))
    if kind == "alter_column_default":
        return op(
            "safe",
            "default change affects only future rows",
            (_set_default(table, after),),
            (_set_default(table, before),),
        )
    if kind == "add_index":
        forward, rollback = (render_create_index(after),), (f"DROP INDEX {q_name};",)
        if table in new_tables:
            return op("safe", "index on a new table", forward, rollback)
        return op("lock_warning", "CREATE INDEX blocks writes while it builds", forward, rollback)
    if kind == "drop_index":
        return op("safe", "indexes are derived data", (f"DROP INDEX {q_name};",), (render_create_index(before),))
    if kind == "rebuild_index":
        return op(
            "lock_warning",
            "index definition changed; rebuild blocks writes",
            (f"DROP INDEX {q_name};", render_create_index(after)),
            (f"DROP INDEX {q_name};", render_create_index(before)),
        )
    if kind == "add_constraint":
        return op(
            "lock_warning",
            "validating the constraint scans existing rows",
            (_alter(table, f"ADD {render_constraint(after)}"),),
            (_alter(table, f"DROP CONSTRAINT {q_name}"),),
        )
    return op(
        "safe",
        "dropping a constraint keeps all data",
        (_alter(table, f"DROP CONSTRAINT {q_name}"),),
        (_alter(table, f"ADD {render_constraint(before)}"),),
    )


def _set_default(table: str, column: Column) -> str:
    q_column = quote_ident(column.name)
    if column.default is None:
        return _alter(table, f"ALTER COLUMN {q_column} DROP DEFAULT")
    return _alter(table, f"ALTER COLUMN {q_column} SET DEFAULT {column.default}")


def _is_widening(old: str, new: str) -> bool:
    """True when every value of type ``old`` fits losslessly in type ``new``."""
    old_match, new_match = _TYPE_RE.fullmatch(old), _TYPE_RE.fullmatch(new)
    if not (old_match and new_match):
        return False
    old_base, old_len = old_match.group(1), old_match.group(2)
    new_base, new_len = new_match.group(1), new_match.group(2)
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] > _INTEGER_RANK[old_base]
    if (old_base, new_base) == ("REAL", "DOUBLE PRECISION"):
        return True
    if old_base in ("VARCHAR", "CHAR") and new_base == "TEXT":
        return True
    if old_base in ("VARCHAR", "CHAR") and new_base == "VARCHAR":
        return new_len is None or (old_len is not None and int(new_len) >= int(old_len))
    return False
