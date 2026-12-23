"""Deterministic schema diffs and risk-classified migration/rollback plans.

:func:`diff_schemas` compares a base and a target
:class:`~repo_ready.sql_schema_model_l23_d02.Schema` and returns
:class:`SchemaChange` records of the kinds in :data:`CHANGE_KINDS`. Indexes
and constraints of dropped tables are implied by the table drop and are not
reported separately.

:func:`plan_migration` turns those changes into a :class:`MigrationPlan` of
:class:`MigrationOperation` steps (PostgreSQL-flavoured SQL). Every operation
carries a risk level:

- ``safe``: metadata-only or on a table created by the same migration;
- ``lock_warning``: may hold locks, rewrite or scan a populated table, or fail
  on existing rows (index builds, new constraints, ``SET NOT NULL``, widening
  type changes, ``NOT NULL`` columns);
- ``destructive``: loses data (dropping tables or columns, narrowing or
  converting column types).

Operations that lose no data carry rollback SQL; destructive ones do not.
Forward steps run in dependency order: drop indexes, drop foreign keys, drop
other constraints, create tables, add columns, alter columns, drop columns,
drop tables, add constraints, add foreign keys, create indexes. Within a phase
steps are sorted by table and object name, and rollback steps are the
reversible steps' rollbacks in reverse order, so plans are fully
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_d02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    quote_identifier,
)

__all__ = [
    "CHANGE_KINDS",
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaChange",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

CHANGE_KINDS = (
    "add_table",
    "drop_table",
    "add_column",
    "drop_column",
    "alter_column_type",
    "alter_column_nullable",
    "alter_column_default",
    "add_constraint",
    "drop_constraint",
    "change_constraint",
    "add_index",
    "drop_index",
    "change_index",
)
_CHANGE_ORDER = {kind: index for index, kind in enumerate(CHANGE_KINDS)}

# Forward execution phase of each operation kind.
_PHASES = {
    "drop_index": 0,
    "drop_foreign_key": 1,
    "drop_constraint": 2,
    "create_table": 3,
    "add_column": 4,
    "alter_column_type": 5,
    "alter_column_nullable": 5,
    "alter_column_default": 5,
    "drop_column": 6,
    "drop_table": 7,
    "add_constraint": 8,
    "add_foreign_key": 9,
    "create_index": 10,
}

_INTEGER_RANKS = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}


@dataclass(frozen=True)
class SchemaChange:
    """One difference: ``name`` is the changed table, column, constraint or index.

    ``before``/``after`` hold the model objects from the base/target schema
    (``None`` for additions/removals respectively).
    """

    kind: str
    table: str
    name: str
    before: Table | Column | Constraint | Index | None = None
    after: Table | Column | Constraint | Index | None = None


@dataclass(frozen=True)
class MigrationOperation:
    """One forward SQL step; ``rollback_sql`` is ``None`` when it cannot be undone losslessly."""

    kind: str
    table: str
    name: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "forward_sql": self.forward_sql,
            "rollback_sql": self.rollback_sql,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(operation.forward_sql for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollbacks of the reversible operations, newest first.

        When :attr:`reversible` is false these cannot restore dropped data.
        """
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql is not None)

    @property
    def reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def risk(self) -> str:
        """The most severe risk level of any operation (``safe`` for an empty plan)."""
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def to_dict(self) -> dict[str, object]:
        return {
            "risk": self.risk,
            "reversible": self.reversible,
            "operations": [operation.to_dict() for operation in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
        }


def diff_schemas(base: Schema, target: Schema) -> tuple[SchemaChange, ...]:
    """Return the changes turning ``base`` into ``target``, sorted by table, kind and name."""
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}
    changes: list[SchemaChange] = []
    for name in sorted(target_tables.keys() - base_tables.keys()):
        changes.append(SchemaChange("add_table", name, name, after=target_tables[name]))
    for name in sorted(base_tables.keys() - target_tables.keys()):
        changes.append(SchemaChange("drop_table", name, name, before=base_tables[name]))
    for name in sorted(base_tables.keys() & target_tables.keys()):
        changes.extend(_diff_table(base_tables[name], target_tables[name]))
    base_indexes = {index.name: index for index in base.indexes if index.table in target_tables}
    target_indexes = {index.name: index for index in target.indexes}
    for name in sorted(base_indexes.keys() | target_indexes.keys()):
        before, after = base_indexes.get(name), target_indexes.get(name)
        if before == after:
            continue
        kind = "add_index" if before is None else "drop_index" if after is None else "change_index"
        table = (after or before).table  # type: ignore[union-attr]
        changes.append(SchemaChange(kind, table, name, before, after))
    return tuple(sorted(changes, key=lambda change: (change.table, _CHANGE_ORDER[change.kind], change.name)))


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Plan ordered, risk-classified forward and rollback SQL from ``base`` to ``target``."""
    changes = diff_schemas(base, target)
    new_tables = {change.name for change in changes if change.kind == "add_table"}
    dropped_tables = {change.name for change in changes if change.kind == "drop_table"}
    operations: list[MigrationOperation] = []
    for change in changes:
        operations.extend(_operations_for(change, new_tables, dropped_tables))
    operations.sort(key=lambda op: (_PHASES[op.kind], op.table, op.name))
    return MigrationPlan(tuple(operations))


def _diff_table(before: Table, after: Table) -> list[SchemaChange]:
    table = before.name
    changes: list[SchemaChange] = []
    for column in after.columns:
        old = before.column(column.name)
        if old is None:
            changes.append(SchemaChange("add_column", table, column.name, after=column))
            continue
        if old.type != column.type:
            changes.append(SchemaChange("alter_column_type", table, column.name, old, column))
        if old.nullable != column.nullable:
            changes.append(SchemaChange("alter_column_nullable", table, column.name, old, column))
        if old.default != column.default:
            changes.append(SchemaChange("alter_column_default", table, column.name, old, column))
    for column in before.columns:
        if after.column(column.name) is None:
            changes.append(SchemaChange("drop_column", table, column.name, before=column))
    names = {c.name for c in before.constraints} | {c.name for c in after.constraints}
    for name in sorted(names):
        old, new = before.constraint(name), after.constraint(name)
        if old == new:
            continue
        kind = "add_constraint" if old is None else "drop_constraint" if new is None else "change_constraint"
        changes.append(SchemaChange(kind, table, name, old, new))
    return changes


def _operations_for(change: SchemaChange, new_tables: set[str], dropped_tables: set[str]) -> list[MigrationOperation]:
    table, name, before, after = change.table, change.name, change.before, change.after
    alter = f"ALTER TABLE {quote_identifier(table)}"
    drop_table = f"DROP TABLE {quote_identifier(table)};"
    drop_column = f"{alter} DROP COLUMN {quote_identifier(name)};"
    drop_index = f"DROP INDEX {quote_identifier(name)};"
    column = f"{alter} ALTER COLUMN {quote_identifier(name)}"

    if change.kind == "add_table":
        assert isinstance(after, Table)
        ops = [_op("create_table", table, name, SAFE, _create_table_sql(after), drop_table, "creates a new table")]
        ops += [_add_constraint(table, c, new_table=True) for c in after.constraints if c.kind == FOREIGN_KEY]
        return ops
    if change.kind == "drop_table":
        assert isinstance(before, Table)
        # Foreign keys between dropped tables go first so the table drops can run in any order.
        ops = [
            _op(
                "drop_foreign_key",
                table,
                c.name,
                DESTRUCTIVE,
                f"{alter} DROP CONSTRAINT {quote_identifier(c.name)};",
                None,
                f"dropped along with table {table}",
            )
            for c in before.constraints
            if c.kind == FOREIGN_KEY and c.ref_table != table and c.ref_table in dropped_tables
        ]
        ops.append(_op("drop_table", table, name, DESTRUCTIVE, drop_table, None, "drops the table and all of its rows"))
        return ops
    if change.kind == "add_column":
        assert isinstance(after, Column)
        if after.nullable:
            risk, reason = SAFE, "adds a nullable column"
        elif after.default is not None:
            risk, reason = LOCK_WARNING, "adds a NOT NULL column; backfilling the default may rewrite the table"
        else:
            risk, reason = LOCK_WARNING, "adds a NOT NULL column without default; fails if the table has rows"
        forward = f"{alter} ADD COLUMN {_column_sql(after)};"
        return [_op("add_column", table, name, risk, forward, drop_column, reason)]
    if change.kind == "drop_column":
        return [_op("drop_column", table, name, DESTRUCTIVE, drop_column, None, "drops the column and its data")]
    if change.kind == "alter_column_type":
        assert isinstance(before, Column) and isinstance(after, Column)
        forward = f"{column} TYPE {after.type};"
        if _is_widening(before.type, after.type):
            reason = f"widens {before.type} to {after.type}; may rewrite the table"
            return [_op("alter_column_type", table, name, LOCK_WARNING, forward, f"{column} TYPE {before.type};", reason)]
        reason = f"converts {before.type} to {after.type}; values may be truncated or lost"
        return [_op("alter_column_type", table, name, DESTRUCTIVE, forward, None, reason)]
    if change.kind == "alter_column_nullable":
        assert isinstance(after, Column)
        relax, require = f"{column} DROP NOT NULL;", f"{column} SET NOT NULL;"
        if after.nullable:
            return [_op("alter_column_nullable", table, name, SAFE, relax, require, "relaxes NOT NULL")]
        reason = "scans the table; fails if NULLs exist"
        return [_op("alter_column_nullable", table, name, LOCK_WARNING, require, relax, reason)]
    if change.kind == "alter_column_default":
        assert isinstance(before, Column) and isinstance(after, Column)
        forward, rollback = _default_sql(column, after.default), _default_sql(column, before.default)
        return [_op("alter_column_default", table, name, SAFE, forward, rollback, "changes the column default")]

    ops = []
    if isinstance(before, Constraint):
        ops.append(_drop_constraint(table, before, rebuild=after is not None))
    if isinstance(after, Constraint):
        ops.append(_add_constraint(table, after, new_table=table in new_tables))
    if isinstance(before, Index):
        reason = "rebuild: drops the old index definition" if after else "drops the index"
        ops.append(_op("drop_index", table, name, SAFE, drop_index, _create_index_sql(before), reason))
    if isinstance(after, Index):
        reason = "rebuild: creates the new index definition" if before else "creates the index"
        if table in new_tables:
            risk, reason = SAFE, f"{reason} on a new table"
        else:
            risk, reason = LOCK_WARNING, f"{reason}; blocks writes while building"
        ops.append(_op("create_index", table, name, risk, _create_index_sql(after), drop_index, reason))
    return ops


def _op(kind: str, table: str, name: str, risk: str, forward: str, rollback: str | None, reason: str) -> MigrationOperation:
    return MigrationOperation(kind, table, name, risk, forward, rollback, reason)


def _add_constraint(table: str, constraint: Constraint, new_table: bool) -> MigrationOperation:
    kind = "add_foreign_key" if constraint.kind == FOREIGN_KEY else "add_constraint"
    if new_table:
        risk, reason = SAFE, "constrains a new table"
    else:
        risk, reason = LOCK_WARNING, "validates existing rows; fails on violations"
    alter = f"ALTER TABLE {quote_identifier(table)}"
    forward = f"{alter} ADD {_constraint_sql(constraint)};"
    rollback = f"{alter} DROP CONSTRAINT {quote_identifier(constraint.name)};"
    return _op(kind, table, constraint.name, risk, forward, rollback, reason)


def _drop_constraint(table: str, constraint: Constraint, rebuild: bool) -> MigrationOperation:
    kind = "drop_foreign_key" if constraint.kind == FOREIGN_KEY else "drop_constraint"
    reason = "rebuild: drops the old constraint definition" if rebuild else "drops the constraint"
    alter = f"ALTER TABLE {quote_identifier(table)}"
    forward = f"{alter} DROP CONSTRAINT {quote_identifier(constraint.name)};"
    rollback = f"{alter} ADD {_constraint_sql(constraint)};"
    return _op(kind, table, constraint.name, SAFE, forward, rollback, reason)


def _is_widening(old: str, new: str) -> bool:
    if old in _INTEGER_RANKS and new in _INTEGER_RANKS:
        return _INTEGER_RANKS[new] > _INTEGER_RANKS[old]
    if (old, new) == ("REAL", "DOUBLE PRECISION"):
        return True
    old_varchar = re.fullmatch(r"VARCHAR\((\d+)\)", old)
    if old_varchar and new in ("VARCHAR", "TEXT"):
        return True
    new_varchar = re.fullmatch(r"VARCHAR\((\d+)\)", new)
    return bool(old_varchar and new_varchar and int(new_varchar[1]) > int(old_varchar[1]))


def _columns_sql(columns: tuple[str, ...]) -> str:
    return ", ".join(quote_identifier(column) for column in columns)


def _column_sql(column: Column) -> str:
    sql = f"{quote_identifier(column.name)} {column.type}"
    if not column.nullable:
        sql += " NOT NULL"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    return sql


def _default_sql(column: str, default: str | None) -> str:
    return f"{column} DROP DEFAULT;" if default is None else f"{column} SET DEFAULT {default};"


def _constraint_sql(constraint: Constraint) -> str:
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY ({_columns_sql(constraint.columns)})"
    elif constraint.kind == UNIQUE:
        body = f"UNIQUE ({_columns_sql(constraint.columns)})"
    elif constraint.kind == FOREIGN_KEY:
        body = (
            f"FOREIGN KEY ({_columns_sql(constraint.columns)}) REFERENCES "
            f"{quote_identifier(constraint.ref_table or '')} ({_columns_sql(constraint.ref_columns)})"
        )
        body = " ".join((body, *constraint.actions))
    else:
        body = f"CHECK {constraint.expression}"
    return f"CONSTRAINT {quote_identifier(constraint.name)} {body}"


def _create_table_sql(table: Table) -> str:
    """Render ``CREATE TABLE`` without foreign keys, which are added in a later phase."""
    elements = [_column_sql(column) for column in table.columns]
    elements += [_constraint_sql(c) for c in table.constraints if c.kind != FOREIGN_KEY]
    return f"CREATE TABLE {quote_identifier(table.name)} ({', '.join(elements)});"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {quote_identifier(index.name)} ON {quote_identifier(index.table)} ({_columns_sql(index.columns)});"
