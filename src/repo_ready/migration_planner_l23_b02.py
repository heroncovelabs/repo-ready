"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares two :class:`~repo_ready.sql_schema_model_l23_b02.Schema`
models and returns :class:`SchemaChange` records sorted by table and object
name: table adds/drops, column adds/drops, column type/nullability/default
changes, index adds/drops/changes and constraint adds/drops/changes.

:func:`plan_migration` turns those changes into :class:`MigrationOperation`
steps.  Every operation carries a risk level:

- ``safe``: metadata-only or purely additive (new table, nullable column,
  dropping an index or constraint, default changes).
- ``lock_warning``: no data loss, but the statement scans or rewrites a table
  or blocks writes (index builds, constraint validation, ``SET NOT NULL``,
  widening type changes, ``NOT NULL`` columns without a default).
- ``destructive``: data is lost (dropping tables or columns, narrowing or
  incompatible type changes).

Operations are ordered so each statement's dependencies exist: foreign keys
and other constraints are dropped first, then indexes, tables and columns;
new tables are created without foreign keys, followed by new columns, column
alterations, indexes, constraints and finally foreign keys.  Index and
constraint changes are emitted as a drop/add pair so they straddle column
changes correctly.  Each operation has rollback SQL only when it is lossless;
:attr:`MigrationPlan.rollback_sql` is ``None`` unless every operation is
reversible.  SQL is rendered in PostgreSQL syntax.
"""

from __future__ import annotations

from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    split_type,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaChange",
    "diff_schemas",
    "plan_migration",
    "plan_migration_from_ddl",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

SchemaObject = Table | Column | Index | Constraint


@dataclass(frozen=True)
class SchemaChange:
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
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Rollback statements in reverse order, or ``None`` if any step is lossy."""
        if not self.reversible:
            return None
        return tuple(sql for op in reversed(self.operations) for sql in op.rollback_sql or ())

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)


# ---------------------------------------------------------------------------
# Diff


def diff_schemas(base: Schema, target: Schema) -> tuple[SchemaChange, ...]:
    """Return the changes that turn ``base`` into ``target`` in a stable order."""
    changes: list[SchemaChange] = []
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}
    for name in sorted(base_tables.keys() | target_tables.keys()):
        old, new = base_tables.get(name), target_tables.get(name)
        if old is None:
            changes.append(SchemaChange("add_table", name, name, after=new))
        elif new is None:
            changes.append(SchemaChange("drop_table", name, name, before=old))
        else:
            changes.extend(_diff_columns(old, new))
            changes.extend(
                _diff_named(
                    "constraint",
                    {c.name: (name, c) for c in old.constraints},
                    {c.name: (name, c) for c in new.constraints},
                )
            )
    changes.extend(
        _diff_named(
            "index",
            {i.name: (i.table, i) for i in base.indexes},
            {i.name: (i.table, i) for i in target.indexes},
        )
    )
    return tuple(changes)


def _diff_columns(old: Table, new: Table) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    old_columns = {column.name: column for column in old.columns}
    new_columns = {column.name: column for column in new.columns}
    for name in sorted(old_columns.keys() | new_columns.keys()):
        before, after = old_columns.get(name), new_columns.get(name)
        if before is None:
            changes.append(SchemaChange("add_column", new.name, name, after=after))
        elif after is None:
            changes.append(SchemaChange("drop_column", old.name, name, before=before))
        else:
            for attribute in ("type", "nullable", "default"):
                if getattr(before, attribute) != getattr(after, attribute):
                    kind = "alter_column_nullability" if attribute == "nullable" else f"alter_column_{attribute}"
                    changes.append(SchemaChange(kind, new.name, name, before, after))
    return changes


def _diff_named(
    noun: str,
    old_items: dict[str, tuple[str, SchemaObject]],
    new_items: dict[str, tuple[str, SchemaObject]],
) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    for name in sorted(old_items.keys() | new_items.keys()):
        old_table, before = old_items.get(name, ("", None))
        new_table, after = new_items.get(name, ("", None))
        if before is None:
            changes.append(SchemaChange(f"add_{noun}", new_table, name, after=after))
        elif after is None:
            changes.append(SchemaChange(f"drop_{noun}", old_table, name, before=before))
        elif before != after:
            changes.append(SchemaChange(f"change_{noun}", new_table, name, before, after))
    return changes


# ---------------------------------------------------------------------------
# Planning

_PHASES = {
    "drop_foreign_key": 0,
    "drop_constraint": 1,
    "drop_index": 2,
    "drop_table": 3,
    "drop_column": 4,
    "add_table": 5,
    "add_column": 6,
    "alter_column_type": 7,
    "alter_column_nullability": 7,
    "alter_column_default": 7,
    "add_index": 8,
    "add_constraint": 9,
    "add_foreign_key": 10,
}

_INTEGER_RANKS = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANKS = {"REAL": 0, "DOUBLE PRECISION": 1}


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Build an ordered, risk-classified migration plan from ``base`` to ``target``."""
    operations = [op for change in diff_schemas(base, target) for op in _operations_for(change)]
    operations.sort(key=lambda op: (_PHASES[op.kind], op.table, op.name))
    return MigrationPlan(tuple(operations))


def plan_migration_from_ddl(base_ddl: str, target_ddl: str) -> MigrationPlan:
    return plan_migration(parse_schema(base_ddl), parse_schema(target_ddl))


def _operations_for(change: SchemaChange) -> list[MigrationOperation]:
    kind, table, before, after = change.kind, change.table, change.before, change.after
    if kind == "add_table":
        assert isinstance(after, Table)
        create = MigrationOperation(
            kind, table, table, SAFE, (after.to_sql(include_foreign_keys=False),),
            (f"DROP TABLE {table};",), "new empty table",
        )
        return [create, *(_add_constraint(table, fk, "foreign key of new table") for fk in after.foreign_keys())]
    if kind == "drop_table":
        assert isinstance(before, Table)
        drop = MigrationOperation(
            kind, table, table, DESTRUCTIVE, (f"DROP TABLE {table};",), None, "table data is lost",
        )
        return [*(_drop_constraint(table, fk, "foreign key of dropped table") for fk in before.foreign_keys()), drop]
    if kind == "add_column":
        assert isinstance(after, Column)
        return [_add_column(table, after)]
    if kind == "drop_column":
        return [
            MigrationOperation(
                kind, table, change.name, DESTRUCTIVE, (f"ALTER TABLE {table} DROP COLUMN {change.name};",),
                None, "column data is lost",
            )
        ]
    if kind.startswith("alter_column_"):
        assert isinstance(before, Column) and isinstance(after, Column)
        return [_alter_column(kind, table, before, after)]
    if kind in ("add_index", "drop_index", "change_index"):
        ops = []
        if isinstance(before, Index):
            ops.append(_drop_index(before, "index rebuild" if after else "index removed"))
        if isinstance(after, Index):
            ops.append(_add_index(after, "index rebuild" if before else "new index"))
        return ops
    ops = []
    if isinstance(before, Constraint):
        ops.append(_drop_constraint(table, before, "constraint rebuild" if after else "constraint removed"))
    if isinstance(after, Constraint):
        ops.append(_add_constraint(table, after, "constraint rebuild" if before else "new constraint"))
    return ops


def _add_column(table: str, column: Column) -> MigrationOperation:
    if column.nullable or column.default is not None:
        risk, reason = SAFE, "additive column"
    else:
        risk, reason = LOCK_WARNING, "NOT NULL column without DEFAULT fails on non-empty tables"
    return MigrationOperation(
        "add_column", table, column.name, risk, (f"ALTER TABLE {table} ADD COLUMN {column.to_sql()};",),
        (f"ALTER TABLE {table} DROP COLUMN {column.name};",), reason,
    )


def _alter_column(kind: str, table: str, before: Column, after: Column) -> MigrationOperation:
    prefix = f"ALTER TABLE {table} ALTER COLUMN {after.name}"
    if kind == "alter_column_type":
        forward = f"{prefix} TYPE {after.type};"
        if _is_widening(before.type, after.type):
            return MigrationOperation(
                kind, table, after.name, LOCK_WARNING, (forward,), (f"{prefix} TYPE {before.type};",),
                f"widening {before.type} -> {after.type} rewrites the table",
            )
        return MigrationOperation(
            kind, table, after.name, DESTRUCTIVE, (forward,), None,
            f"{before.type} -> {after.type} may truncate or reject existing values",
        )
    if kind == "alter_column_nullability":
        if after.nullable:
            return MigrationOperation(
                kind, table, after.name, SAFE, (f"{prefix} DROP NOT NULL;",), (f"{prefix} SET NOT NULL;",),
                "relaxes NOT NULL",
            )
        return MigrationOperation(
            kind, table, after.name, LOCK_WARNING, (f"{prefix} SET NOT NULL;",), (f"{prefix} DROP NOT NULL;",),
            "SET NOT NULL scans the table under an exclusive lock",
        )
    return MigrationOperation(
        kind, table, after.name, SAFE, (_default_sql(prefix, after),), (_default_sql(prefix, before),),
        "default changes are metadata-only",
    )


def _default_sql(prefix: str, column: Column) -> str:
    if column.default is None:
        return f"{prefix} DROP DEFAULT;"
    return f"{prefix} SET DEFAULT {column.default};"


def _is_widening(old: str, new: str) -> bool:
    old_base, old_args = split_type(old)
    new_base, new_args = split_type(new)
    for ranks in (_INTEGER_RANKS, _FLOAT_RANKS):
        if old_base in ranks and new_base in ranks:
            return ranks[new_base] >= ranks[old_base]
    if old_base == "VARCHAR" and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return not new_args or (bool(old_args) and new_args[0] >= old_args[0])
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_precision, old_scale = old_args[0], old_args[1] if len(old_args) > 1 else 0
        new_precision, new_scale = new_args[0], new_args[1] if len(new_args) > 1 else 0
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


def _add_index(index: Index, reason: str) -> MigrationOperation:
    return MigrationOperation(
        "add_index", index.table, index.name, LOCK_WARNING, (index.to_sql(),), (f"DROP INDEX {index.name};",),
        f"{reason}; CREATE INDEX blocks writes while building",
    )


def _drop_index(index: Index, reason: str) -> MigrationOperation:
    return MigrationOperation(
        "drop_index", index.table, index.name, SAFE, (f"DROP INDEX {index.name};",), (index.to_sql(),), reason,
    )


def _add_constraint(table: str, constraint: Constraint, reason: str) -> MigrationOperation:
    kind = "add_foreign_key" if constraint.kind == FOREIGN_KEY else "add_constraint"
    return MigrationOperation(
        kind, table, constraint.name, LOCK_WARNING, (f"ALTER TABLE {table} ADD {constraint.to_sql()};",),
        (f"ALTER TABLE {table} DROP CONSTRAINT {constraint.name};",),
        f"{reason}; validating existing rows locks the table",
    )


def _drop_constraint(table: str, constraint: Constraint, reason: str) -> MigrationOperation:
    kind = "drop_foreign_key" if constraint.kind == FOREIGN_KEY else "drop_constraint"
    return MigrationOperation(
        kind, table, constraint.name, SAFE, (f"ALTER TABLE {table} DROP CONSTRAINT {constraint.name};",),
        (f"ALTER TABLE {table} ADD {constraint.to_sql()};",), reason,
    )
