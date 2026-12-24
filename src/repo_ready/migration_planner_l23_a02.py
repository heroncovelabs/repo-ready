"""Deterministic schema diff engine and safe migration/rollback planner.

Pure standard library.  :func:`diff_schemas` compares two validated
:class:`~repo_ready.sql_schema_model_l23_a02.Schema` objects (or
:func:`plan_migration` two DDL strings) and returns a :class:`MigrationPlan`
of :class:`MigrationOperation` records, each classified by :class:`Risk`:

``safe``
    Additive or metadata-only: new tables, nullable or defaulted columns,
    indexes on new tables, default changes, dropping ``NOT NULL`` and dropping
    constraints.
``lock_warning``
    Lossless but may lock or rewrite a populated table: indexes created,
    dropped or rebuilt on existing tables, widening type changes, ``SET NOT
    NULL``, new constraints on existing tables and ``NOT NULL`` columns
    without a default.
``destructive``
    Loses data: dropped tables, dropped columns and narrowing or
    incompatible type changes.

Operations are emitted in a fixed phase order so the forward SQL applies
cleanly: drop constraints, drop indexes, create tables (referenced tables
first), add columns, alter columns, create/rebuild indexes, add constraints,
drop columns, drop tables (referencing tables first).  Within a phase
operations are sorted by table and object name, so the same inputs always
yield the same plan.

Every lossless operation carries rollback SQL that restores the base schema;
destructive operations carry none.  :attr:`MigrationPlan.rollback_sql` is the
reversed rollback of the whole plan, or ``None`` when any step is lossy
because a partial rollback could not restore the base schema.  The SQL
dialect is PostgreSQL-flavoured; unnamed constraints are addressed by their
PostgreSQL default names.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from repo_ready.sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_identifier as q,
)


class Risk(str, Enum):
    SAFE = "safe"
    LOCK_WARNING = "lock_warning"
    DESTRUCTIVE = "destructive"


_RISK_ORDER = (Risk.SAFE, Risk.LOCK_WARNING, Risk.DESTRUCTIVE)


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    name: str
    risk: Risk
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk.value,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Undo the whole plan, newest step first; ``None`` if any step is lossy."""
        if not self.is_reversible:
            return None
        return tuple(sql for op in reversed(self.operations) for sql in op.rollback_sql or ())

    @property
    def max_risk(self) -> Risk:
        return max((op.risk for op in self.operations), key=_RISK_ORDER.index, default=Risk.SAFE)

    def to_dict(self) -> dict[str, Any]:
        rollback = self.rollback_sql
        return {
            "max_risk": self.max_risk.value,
            "reversible": self.is_reversible,
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if rollback is None else list(rollback),
        }


def plan_migration(base: str | Schema, target: str | Schema) -> MigrationPlan:
    """Parse DDL inputs when needed and diff them with :func:`diff_schemas`."""
    base_schema = parse_schema(base) if isinstance(base, str) else base
    target_schema = parse_schema(target) if isinstance(target, str) else target
    return diff_schemas(base_schema, target_schema)


def diff_schemas(base: Schema, target: Schema) -> MigrationPlan:
    """Return the ordered operations that turn ``base`` into ``target``."""
    base_names = set(base.table_names)
    target_names = set(target.table_names)
    created = target_names - base_names
    dropped = base_names - target_names
    kept = sorted(base_names & target_names)
    pairs = [(_table(base, name), _table(target, name)) for name in kept]

    operations: list[MigrationOperation] = []
    for old, new in pairs:
        operations += _constraint_drops(old, new)
    index_drops, index_creates = _index_changes(base, target, set(kept), created)
    operations += index_drops
    operations += [_create_table(_table(target, n)) for n in _dependency_order(target, created)]
    for old, new in pairs:
        operations += _column_adds(old, new)
    for old, new in pairs:
        operations += _column_alters(old, new)
    operations += index_creates
    for old, new in pairs:
        operations += _constraint_adds(old, new)
    for old, new in pairs:
        operations += _column_drops(old, new)
    for name in reversed(_dependency_order(base, dropped)):
        operations.append(_drop_table(_table(base, name)))
    return MigrationPlan(tuple(operations))


def _table(schema: Schema, name: str) -> Table:
    table = schema.table(name)
    assert table is not None
    return table


def _dependency_order(schema: Schema, names: Iterable[str]) -> list[str]:
    """Order ``names`` so foreign-key targets precede referencing tables.

    Ties break alphabetically; tables caught in a reference cycle follow in
    alphabetical order.
    """
    pending = set(names)
    depends = {
        name: {c.ref_table for c in _table(schema, name).constraints if c.kind == FOREIGN_KEY}
        & (pending - {name})
        for name in pending
    }
    order: list[str] = []
    while pending:
        ready = sorted(n for n in pending if not depends[n] & pending) or sorted(pending)[:1]
        order.append(ready[0])
        pending.discard(ready[0])
    return order


def _create_table(table: Table) -> MigrationOperation:
    return MigrationOperation(
        "create_table", table.name, table.name, Risk.SAFE,
        (table.to_sql(),), (f"DROP TABLE {q(table.name)};",),
        "new table",
    )


def _drop_table(table: Table) -> MigrationOperation:
    return MigrationOperation(
        "drop_table", table.name, table.name, Risk.DESTRUCTIVE,
        (f"DROP TABLE {q(table.name)};",), None,
        "drops the table and all of its rows",
    )


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {q(table)} {clause};"


def _column_adds(old: Table, new: Table) -> list[MigrationOperation]:
    operations = []
    for column in new.columns:
        if old.column(column.name) is not None:
            continue
        if column.nullable or column.default is not None:
            risk, reason = Risk.SAFE, "adds a nullable or defaulted column"
        else:
            risk, reason = Risk.LOCK_WARNING, "NOT NULL column without default needs a backfill"
        operations.append(MigrationOperation(
            "add_column", new.name, column.name, risk,
            (_alter(new.name, f"ADD COLUMN {column.to_sql()}"),),
            (_alter(new.name, f"DROP COLUMN {q(column.name)}"),),
            reason,
        ))
    return operations


def _column_drops(old: Table, new: Table) -> list[MigrationOperation]:
    return [
        MigrationOperation(
            "drop_column", old.name, column.name, Risk.DESTRUCTIVE,
            (_alter(old.name, f"DROP COLUMN {q(column.name)}"),), None,
            "drops the column and its data",
        )
        for column in old.columns
        if new.column(column.name) is None
    ]


def _column_alters(old: Table, new: Table) -> list[MigrationOperation]:
    operations = []
    for before in old.columns:
        after = new.column(before.name)
        if after is None:
            continue
        if before.data_type != after.data_type:
            operations.append(_type_change(new.name, before, after))
        if before.default != after.default:
            operations.append(_default_change(new.name, before, after))
        if before.nullable != after.nullable:
            operations.append(_nullability_change(new.name, before, after))
    return operations


def _type_change(table: str, before: Column, after: Column) -> MigrationOperation:
    column = q(before.name)
    forward = (_alter(table, f"ALTER COLUMN {column} TYPE {after.data_type}"),)
    if is_widening(before.data_type, after.data_type):
        return MigrationOperation(
            "alter_column_type", table, before.name, Risk.LOCK_WARNING, forward,
            (_alter(table, f"ALTER COLUMN {column} TYPE {before.data_type}"),),
            f"widens {before.data_type} to {after.data_type}; may rewrite the table",
        )
    return MigrationOperation(
        "alter_column_type", table, before.name, Risk.DESTRUCTIVE, forward, None,
        f"{before.data_type} to {after.data_type} may truncate or reject existing values",
    )


def _set_default(table: str, column: Column) -> str:
    if column.default is None:
        return _alter(table, f"ALTER COLUMN {q(column.name)} DROP DEFAULT")
    return _alter(table, f"ALTER COLUMN {q(column.name)} SET DEFAULT {column.default}")


def _default_change(table: str, before: Column, after: Column) -> MigrationOperation:
    return MigrationOperation(
        "alter_column_default", table, before.name, Risk.SAFE,
        (_set_default(table, after),), (_set_default(table, before),),
        "changes the column default",
    )


def _nullability_change(table: str, before: Column, after: Column) -> MigrationOperation:
    column = q(before.name)
    set_not_null = _alter(table, f"ALTER COLUMN {column} SET NOT NULL")
    drop_not_null = _alter(table, f"ALTER COLUMN {column} DROP NOT NULL")
    if after.nullable:
        return MigrationOperation(
            "alter_column_nullability", table, before.name, Risk.SAFE,
            (drop_not_null,), (set_not_null,), "allows NULL values",
        )
    return MigrationOperation(
        "alter_column_nullability", table, before.name, Risk.LOCK_WARNING,
        (set_not_null,), (drop_not_null,), "SET NOT NULL scans the table under lock",
    )


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {q(index.name)};"


def _index_changes(
    base: Schema, target: Schema, kept: set[str], created: set[str]
) -> tuple[list[MigrationOperation], list[MigrationOperation]]:
    """Return (drops, creates-and-rebuilds) for indexes outside dropped tables."""
    old_indexes = {i.name: i for i in base.indexes if i.table in kept}
    new_indexes = {i.name: i for i in target.indexes}
    drops = [
        MigrationOperation(
            "drop_index", index.table, index.name, Risk.LOCK_WARNING,
            (_drop_index_sql(index),), (index.to_sql(),),
            "dropping an index takes an exclusive lock and may slow queries",
        )
        for index in sorted(old_indexes.values(), key=lambda i: (i.table, i.name))
        if index.name not in new_indexes
    ]
    creates = []
    for index in sorted(new_indexes.values(), key=lambda i: (i.table, i.name)):
        old = old_indexes.get(index.name)
        if old is None:
            on_new_table = index.table in created
            creates.append(MigrationOperation(
                "create_index", index.table, index.name,
                Risk.SAFE if on_new_table else Risk.LOCK_WARNING,
                (index.to_sql(),), (_drop_index_sql(index),),
                "index on a new table" if on_new_table else "building an index blocks writes",
            ))
        elif old != index:
            creates.append(MigrationOperation(
                "rebuild_index", index.table, index.name, Risk.LOCK_WARNING,
                (_drop_index_sql(old), index.to_sql()), (_drop_index_sql(index), old.to_sql()),
                "index definition changed; rebuilding blocks writes",
            ))
    return drops, creates


def _missing_constraints(table: Table, other: Table) -> list[Constraint]:
    present = {c.definition for c in other.constraints}
    return [c for c in table.constraints if c.definition not in present]


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    name = q(constraint.resolved_name(table))
    return _alter(table, f"ADD CONSTRAINT {name} {constraint.body_sql()}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {q(constraint.resolved_name(table))}")


def _constraint_drops(old: Table, new: Table) -> list[MigrationOperation]:
    return [
        MigrationOperation(
            "drop_constraint", old.name, c.resolved_name(old.name), Risk.SAFE,
            (_drop_constraint_sql(old.name, c),), (_add_constraint_sql(old.name, c),),
            f"removes a {c.kind} constraint",
        )
        for c in _missing_constraints(old, new)
    ]


def _constraint_adds(old: Table, new: Table) -> list[MigrationOperation]:
    return [
        MigrationOperation(
            "add_constraint", new.name, c.resolved_name(new.name), Risk.LOCK_WARNING,
            (_add_constraint_sql(new.name, c),), (_drop_constraint_sql(new.name, c),),
            f"validating a new {c.kind} constraint scans the table under lock",
        )
        for c in _missing_constraints(new, old)
    ]


_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TYPE_PARTS = re.compile(r"(?P<base>[A-Z ]+?)(?:\((?P<args>\d+(?:,\d+)?)\))?\Z")


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_PARTS.match(data_type)
    if match is None:
        return None
    args = tuple(int(arg) for arg in match["args"].split(",")) if match["args"] else ()
    return match["base"], args


def is_widening(old: str, new: str) -> bool:
    """True when every value of normalized type ``old`` fits ``new`` unchanged."""
    old_parts, new_parts = _split_type(old), _split_type(new)
    if old_parts is None or new_parts is None or old == new:
        return False
    (old_base, old_args), (new_base, new_args) = old_parts, new_parts
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_base in ranks and new_base in ranks:
            return ranks[new_base] > ranks[old_base]
    if old_base == "VARCHAR" and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return not new_args or bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_precision, old_scale = (*old_args, 0)[:2]
        new_precision, new_scale = (*new_args, 0)[:2]
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False
