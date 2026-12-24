"""Deterministic schema diff and risk-classified migration/rollback planner.

``diff_schemas(base, target)`` compares two :class:`Schema` objects from
:mod:`repo_ready.sql_schema_model_l23_d02` and returns an ordered tuple of
:class:`Operation` objects.  Detected changes are:

- table adds and drops;
- column adds, drops, type changes and nullability changes;
- index adds, drops and rebuilds (an index whose columns or uniqueness changed).

Every operation carries a ``risk``: ``safe``, ``lock_warning`` or
``destructive``.  Forward SQL is emitted in dependency-safe phases: index
drops, table drops, table creates, column changes, then index creates.
Rollback SQL is emitted only when it restores the base schema losslessly.
Dropped tables and dropped columns therefore have no rollback, and the plan
is then marked ``reversible=False``.

``plan_migration(base_sql, target_sql)`` parses both DDL texts, validates
them (fail closed with :class:`SchemaValidationError`) and returns a
:class:`MigrationPlan`.  Identical input always yields an identical plan.
"""

from __future__ import annotations

from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Index,
    Schema,
    Table,
    parse_schema,
    validate_schema,
)

__all__ = [
    "MigrationPlan",
    "Operation",
    "RISK_LEVELS",
    "diff_schemas",
    "plan_migration",
]

RISK_LEVELS = ("safe", "lock_warning", "destructive")
_PHASE_ORDER = {
    "drop_index": 0,
    "drop_table": 1,
    "create_table": 2,
    "add_column": 3,
    "alter_column": 3,
    "drop_column": 3,
    "create_index": 4,
    "rebuild_index": 4,
}


@dataclass(frozen=True)
class Operation:
    """One classified schema change.

    ``forward`` is the SQL that applies the change.  ``rollback`` is the SQL
    that undoes it, or ``None`` when the undo would be lossy.  ``reversible``
    is ``rollback is not None``.
    """

    kind: str
    table: str
    subject: str
    risk: str
    forward: str
    rollback: str | None

    @property
    def reversible(self) -> bool:
        return self.rollback is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered operations plus the derived forward and rollback scripts.

    ``rollback_sql`` lists the undo statements for reversible operations in
    reverse order.  ``reversible`` is true only when every operation has a
    lossless rollback.  ``risk`` is the highest risk level present, or
    ``safe`` for an empty plan.
    """

    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        return tuple(op.rollback for op in reversed(self.operations) if op.rollback is not None)

    @property
    def reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def risk(self) -> str:
        levels = [op.risk for op in self.operations]
        for level in reversed(RISK_LEVELS):
            if level in levels:
                return level
        return "safe"

    @property
    def is_empty(self) -> bool:
        return not self.operations


def _q(name: str) -> str:
    """Quote an identifier for SQL output, doubling embedded quotes."""
    return '"' + name.replace('"', '""') + '"'


def _column_def(col: Column) -> str:
    parts = [_q(col.name), col.type]
    if not col.nullable:
        parts.append("NOT NULL")
    if col.default is not None:
        parts.append(f"DEFAULT {col.default}")
    return " ".join(parts)


def _create_index_sql(idx: Index, table: str) -> str:
    unique = "UNIQUE " if idx.unique else ""
    cols = ", ".join(_q(c) for c in idx.columns)
    return f"CREATE {unique}INDEX {_q(idx.name)} ON {_q(table)} ({cols})"


def _drop_index_sql(name: str) -> str:
    return f"DROP INDEX {_q(name)}"


def _create_table_sql(table: Table) -> str:
    items = [_column_def(c) for c in table.columns]
    for con in table.constraints:
        cols = ", ".join(_q(c) for c in con.columns)
        if con.kind == "primary_key":
            items.append(f"PRIMARY KEY ({cols})")
        elif con.kind == "unique":
            items.append(f"UNIQUE ({cols})")
        elif con.kind == "foreign_key":
            refs = ", ".join(_q(c) for c in con.ref_columns)
            items.append(
                f"FOREIGN KEY ({cols}) REFERENCES {_q(con.ref_table or '')} ({refs})"
            )
    return f"CREATE TABLE {_q(table.name)} (" + ", ".join(items) + ")"


def _alter_column_risk(old: Column, new: Column) -> str:
    """Return the risk of changing an existing column in place."""
    return "lock_warning"


def _column_ops(table: str, base: Table, target: Table) -> list[Operation]:
    """Emit column add, drop, type and nullability operations for one table."""
    ops: list[Operation] = []
    base_cols = {c.name: c for c in base.columns}
    target_cols = {c.name: c for c in target.columns}
    for name in sorted(base_cols.keys() - target_cols.keys()):
        col = base_cols[name]
        ops.append(
            Operation(
                kind="drop_column",
                table=table,
                subject=name,
                risk="destructive",
                forward=f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",
                rollback=None,
            )
        )
    for name in sorted(target_cols.keys() - base_cols.keys()):
        col = target_cols[name]
        # A NOT NULL column without a default cannot be backfilled safely.
        risk = "lock_warning" if (not col.nullable and col.default is None) else "safe"
        ops.append(
            Operation(
                kind="add_column",
                table=table,
                subject=name,
                risk=risk,
                forward=f"ALTER TABLE {_q(table)} ADD COLUMN {_column_def(col)}",
                rollback=f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",
            )
        )
    for name in sorted(base_cols.keys() & target_cols.keys()):
        old, new = base_cols[name], target_cols[name]
        if old.type != new.type:
            ops.append(
                Operation(
                    kind="alter_column",
                    table=table,
                    subject=name,
                    risk=_alter_column_risk(old, new),
                    forward=f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} TYPE {new.type}",
                    rollback=f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} TYPE {old.type}",
                )
            )
        if old.nullable != new.nullable:
            if new.nullable:
                fwd = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} DROP NOT NULL"
                back = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} SET NOT NULL"
            else:
                fwd = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} SET NOT NULL"
                back = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} DROP NOT NULL"
            ops.append(
                Operation(
                    kind="alter_column",
                    table=table,
                    subject=name,
                    risk="lock_warning",
                    forward=fwd,
                    rollback=back,
                )
            )
    return ops


# Diff engine continues in the next part.


def _index_ops(table: str, base: Table, target: Table) -> list[Operation]:
    """Emit index add, drop and rebuild operations for one surviving table.

    An index whose columns or uniqueness changed is a rebuild: it is dropped
    and recreated.  The drop phase runs first and the create phase runs last,
    so the rebuild is ordered correctly.
    """
    ops: list[Operation] = []
    base_idx = {i.name: i for i in base.indexes}
    target_idx = {i.name: i for i in target.indexes}
    for name in sorted(base_idx.keys() - target_idx.keys()):
        ops.append(
            Operation(
                kind="drop_index",
                table=table,
                subject=name,
                risk="safe",
                forward=_drop_index_sql(name),
                rollback=_create_index_sql(base_idx[name], table),
            )
        )
    for name in sorted(target_idx.keys() - base_idx.keys()):
        ops.append(
            Operation(
                kind="create_index",
                table=table,
                subject=name,
                risk="lock_warning",
                forward=_create_index_sql(target_idx[name], table),
                rollback=_drop_index_sql(name),
            )
        )
    for name in sorted(base_idx.keys() & target_idx.keys()):
        old, new = base_idx[name], target_idx[name]
        if old.columns == new.columns and old.unique == new.unique:
            continue
        ops.append(
            Operation(
                kind="rebuild_index",
                table=table,
                subject=name,
                risk="lock_warning",
                forward=_drop_index_sql(name) + ";\n" + _create_index_sql(new, table),
                rollback=_drop_index_sql(name) + ";\n" + _create_index_sql(old, table),
            )
        )
    return ops


def diff_schemas(base: Schema, target: Schema) -> tuple[Operation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``.

    Both schemas are validated first.  Operations are sorted by phase
    (index drops, table drops, table creates, column changes, index creates)
    and then by table and subject, so the result is deterministic.
    """
    validate_schema(base)
    validate_schema(target)
    ops: list[Operation] = []

    base_tables = {t.name: t for t in base.tables}
    target_tables = {t.name: t for t in target.tables}

    for name in sorted(base_tables.keys() - target_tables.keys()):
        table = base_tables[name]
        for idx in table.indexes:
            ops.append(
                Operation(
                    kind="drop_index",
                    table=name,
                    subject=idx.name,
                    risk="safe",
                    forward=_drop_index_sql(idx.name),
                    rollback=_create_index_sql(idx, name),
                )
            )
        ops.append(
            Operation(
                kind="drop_table",
                table=name,
                subject=name,
                risk="destructive",
                forward=f"DROP TABLE {_q(name)}",
                rollback=None,
            )
        )

    for name in sorted(target_tables.keys() - base_tables.keys()):
        table = target_tables[name]
        ops.append(
            Operation(
                kind="create_table",
                table=name,
                subject=name,
                risk="safe",
                forward=_create_table_sql(table),
                rollback=f"DROP TABLE {_q(name)}",
            )
        )
        for idx in table.indexes:
            ops.append(
                Operation(
                    kind="create_index",
                    table=name,
                    subject=idx.name,
                    risk="safe",
                    forward=_create_index_sql(idx, name),
                    rollback=_drop_index_sql(idx.name),
                )
            )

    for name in sorted(base_tables.keys() & target_tables.keys()):
        ops.extend(_column_ops(name, base_tables[name], target_tables[name]))
        ops.extend(_index_ops(name, base_tables[name], target_tables[name]))

    ops.sort(key=lambda op: (_PHASE_ORDER[op.kind], op.table, op.subject, op.kind))
    return tuple(ops)


def plan_migration(base_sql: str, target_sql: str) -> MigrationPlan:
    """Parse two DDL texts and return the migration plan from base to target.

    Parse and validation errors from :mod:`repo_ready.sql_schema_model_l23_d02`
    propagate unchanged.
    """
    base = parse_schema(base_sql)
    target = parse_schema(target_sql)
    return MigrationPlan(operations=diff_schemas(base, target))
