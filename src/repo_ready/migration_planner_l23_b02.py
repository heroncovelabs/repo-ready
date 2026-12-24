"""Deterministic schema diff engine and risk-classified migration planner.

:func:`diff_schemas` compares two validated
:class:`~repo_ready.sql_schema_model_l23_b02.Schema` objects and returns
:class:`SchemaChange` records for table, column, index and constraint
differences.  :func:`plan_migration` turns each change into a
:class:`MigrationStep` carrying forward SQL, a risk level and, when the
change loses no data, the SQL that undoes it.

Risk levels:

- ``safe``: metadata-only or touches only brand-new tables;
- ``lock_warning``: no data loss, but rewrites, scans or blocks writes on an
  existing table;
- ``destructive``: drops data (dropped tables/columns, narrowing type
  changes); such steps have no rollback SQL.

Steps are ordered so the script applies cleanly: constraint and index drops
first, then table/column additions and alterations, index and constraint
creation, and finally destructive drops.  Within a phase changes are sorted
by table and object name, so identical inputs always yield identical plans.
Foreign keys of new tables are added as separate steps after every table
exists, which keeps creation order independent of reference cycles.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    validate_schema,
)

__all__ = [
    "CHANGE_KINDS",
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationPlan",
    "MigrationStep",
    "SchemaChange",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

ADD_TABLE = "add_table"
DROP_TABLE = "drop_table"
ADD_COLUMN = "add_column"
DROP_COLUMN = "drop_column"
ALTER_COLUMN_TYPE = "alter_column_type"
ALTER_COLUMN_NULLABILITY = "alter_column_nullability"
ALTER_COLUMN_DEFAULT = "alter_column_default"
ADD_INDEX = "add_index"
DROP_INDEX = "drop_index"
REBUILD_INDEX = "rebuild_index"
ADD_CONSTRAINT = "add_constraint"
DROP_CONSTRAINT = "drop_constraint"

# Change kinds in execution order.
CHANGE_KINDS = (
    DROP_CONSTRAINT,
    DROP_INDEX,
    ADD_TABLE,
    ADD_COLUMN,
    ALTER_COLUMN_TYPE,
    ALTER_COLUMN_NULLABILITY,
    ALTER_COLUMN_DEFAULT,
    REBUILD_INDEX,
    ADD_INDEX,
    ADD_CONSTRAINT,
    DROP_COLUMN,
    DROP_TABLE,
)

SchemaObject = Table | Column | Index | Constraint


@dataclass(frozen=True)
class SchemaChange:
    """One difference between base and target; ``name`` is the changed object."""

    kind: str
    table: str
    name: str
    before: SchemaObject | None = None
    after: SchemaObject | None = None


@dataclass(frozen=True)
class MigrationStep:
    change: SchemaChange
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    steps: tuple[MigrationStep, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for step in self.steps for sql in step.forward_sql)

    @property
    def is_reversible(self) -> bool:
        return all(step.reversible for step in self.steps)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Full undo script in reverse step order, or ``None`` if any step is lossy."""
        if not self.is_reversible:
            return None
        return tuple(sql for step in reversed(self.steps) for sql in step.rollback_sql or ())

    @property
    def max_risk(self) -> str:
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


def diff_schemas(base: Schema, target: Schema) -> tuple[SchemaChange, ...]:
    """Return the changes turning *base* into *target*, in execution order."""
    validate_schema(base)
    validate_schema(target)
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}
    changes: list[SchemaChange] = []
    for name in sorted(base_tables.keys() | target_tables.keys()):
        old, new = base_tables.get(name), target_tables.get(name)
        if old is None and new is not None:
            changes.append(SchemaChange(ADD_TABLE, name, name, after=new))
            changes.extend(
                SchemaChange(ADD_CONSTRAINT, name, c.name, after=c) for c in new.constraints if c.kind == FOREIGN_KEY
            )
        elif new is None and old is not None:
            changes.extend(
                SchemaChange(DROP_CONSTRAINT, name, c.name, before=c) for c in old.constraints if c.kind == FOREIGN_KEY
            )
            changes.append(SchemaChange(DROP_TABLE, name, name, before=old))
        elif old is not None and new is not None:
            changes.extend(_diff_columns(old, new))
            changes.extend(_diff_constraints(old, new))
    dropped_tables = base_tables.keys() - target_tables.keys()
    changes.extend(_diff_indexes(base, target, dropped_tables))
    return tuple(sorted(changes, key=_execution_order))


def _execution_order(change: SchemaChange) -> tuple[int, int, str, str]:
    # Foreign keys are dropped before, and added after, the keys they reference.
    is_fk = any(isinstance(obj, Constraint) and obj.kind == FOREIGN_KEY for obj in (change.before, change.after))
    key_rank = int(is_fk) if change.kind == ADD_CONSTRAINT else int(not is_fk)
    return CHANGE_KINDS.index(change.kind), key_rank, change.table, change.name


def _diff_columns(old: Table, new: Table) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    old_columns = {col.name: col for col in old.columns}
    new_columns = {col.name: col for col in new.columns}
    for name in sorted(old_columns.keys() | new_columns.keys()):
        before, after = old_columns.get(name), new_columns.get(name)
        if before is None:
            changes.append(SchemaChange(ADD_COLUMN, new.name, name, after=after))
        elif after is None:
            changes.append(SchemaChange(DROP_COLUMN, old.name, name, before=before))
        else:
            for kind, attr in (
                (ALTER_COLUMN_TYPE, "data_type"),
                (ALTER_COLUMN_NULLABILITY, "nullable"),
                (ALTER_COLUMN_DEFAULT, "default"),
            ):
                if getattr(before, attr) != getattr(after, attr):
                    changes.append(SchemaChange(kind, new.name, name, before=before, after=after))
    return changes


def _diff_constraints(old: Table, new: Table) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    old_constraints = {c.name: c for c in old.constraints}
    new_constraints = {c.name: c for c in new.constraints}
    for name in sorted(old_constraints.keys() | new_constraints.keys()):
        before, after = old_constraints.get(name), new_constraints.get(name)
        if before == after:
            continue
        if before is not None:
            changes.append(SchemaChange(DROP_CONSTRAINT, old.name, name, before=before))
        if after is not None:
            changes.append(SchemaChange(ADD_CONSTRAINT, new.name, name, after=after))
    return changes


def _diff_indexes(base: Schema, target: Schema, dropped_tables: set[str]) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    old_indexes = {index.name: index for index in base.indexes}
    new_indexes = {index.name: index for index in target.indexes}
    for name in sorted(old_indexes.keys() | new_indexes.keys()):
        before, after = old_indexes.get(name), new_indexes.get(name)
        if before == after:
            continue
        if before is None and after is not None:
            changes.append(SchemaChange(ADD_INDEX, after.table, name, after=after))
        elif after is None and before is not None:
            # Indexes of dropped tables disappear with the table itself.
            if before.table not in dropped_tables:
                changes.append(SchemaChange(DROP_INDEX, before.table, name, before=before))
        elif before is not None and after is not None:
            changes.append(SchemaChange(REBUILD_INDEX, after.table, name, before=before, after=after))
    return changes


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Build an ordered, risk-classified migration from *base* to *target*."""
    changes = diff_schemas(base, target)
    new_tables = {change.table for change in changes if change.kind == ADD_TABLE}
    return MigrationPlan(tuple(_plan_step(change, change.table in new_tables) for change in changes))


_StepParts = tuple[str, str, tuple[str, ...], tuple[str, ...] | None]


def _plan_step(change: SchemaChange, on_new_table: bool) -> MigrationStep:
    risk, reason, forward, rollback = _PLANNERS[change.kind](change, on_new_table)
    return MigrationStep(change, risk, reason, forward, rollback)


def _plan_add_table(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.after, Table)
    return SAFE, "creates a new table", (_create_table_sql(change.after),), (f"DROP TABLE {_q(change.table)};",)


def _plan_drop_table(change: SchemaChange, on_new_table: bool) -> _StepParts:
    return DESTRUCTIVE, "drops the table and all of its rows", (f"DROP TABLE {_q(change.table)};",), None


def _plan_add_column(change: SchemaChange, on_new_table: bool) -> _StepParts:
    column = change.after
    assert isinstance(column, Column)
    forward = (f"ALTER TABLE {_q(change.table)} ADD COLUMN {_column_sql(column)};",)
    rollback = (f"ALTER TABLE {_q(change.table)} DROP COLUMN {_q(column.name)};",)
    if not column.nullable and column.default is None:
        return LOCK_WARNING, "NOT NULL column without default fails on non-empty tables", forward, rollback
    return SAFE, "adds a column", forward, rollback


def _plan_drop_column(change: SchemaChange, on_new_table: bool) -> _StepParts:
    forward = (f"ALTER TABLE {_q(change.table)} DROP COLUMN {_q(change.name)};",)
    return DESTRUCTIVE, "drops the column and its data", forward, None


def _plan_alter_column_type(change: SchemaChange, on_new_table: bool) -> _StepParts:
    before, after = change.before, change.after
    assert isinstance(before, Column) and isinstance(after, Column)
    prefix = f"ALTER TABLE {_q(change.table)} ALTER COLUMN {_q(change.name)} TYPE"
    forward = (f"{prefix} {after.data_type};",)
    if _is_widening(before.data_type, after.data_type):
        reason = f"widens {before.data_type} to {after.data_type}; rewrites the table"
        return LOCK_WARNING, reason, forward, (f"{prefix} {before.data_type};",)
    reason = f"converts {before.data_type} to {after.data_type}; values may be truncated or rejected"
    return DESTRUCTIVE, reason, forward, None


def _plan_alter_column_nullability(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.after, Column)
    prefix = f"ALTER TABLE {_q(change.table)} ALTER COLUMN {_q(change.name)}"
    if change.after.nullable:
        return SAFE, "relaxes NOT NULL", (f"{prefix} DROP NOT NULL;",), (f"{prefix} SET NOT NULL;",)
    reason = "SET NOT NULL scans the whole table under an exclusive lock"
    return LOCK_WARNING, reason, (f"{prefix} SET NOT NULL;",), (f"{prefix} DROP NOT NULL;",)


def _plan_alter_column_default(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.before, Column) and isinstance(change.after, Column)
    prefix = f"ALTER TABLE {_q(change.table)} ALTER COLUMN {_q(change.name)}"

    def set_default(default: str | None) -> str:
        return f"{prefix} DROP DEFAULT;" if default is None else f"{prefix} SET DEFAULT {default};"

    return SAFE, "changes the column default", (set_default(change.after.default),), (
        set_default(change.before.default),
    )


def _plan_add_index(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.after, Index)
    forward = (_create_index_sql(change.after),)
    rollback = (f"DROP INDEX {_q(change.name)};",)
    if on_new_table:
        return SAFE, "indexes a new table", forward, rollback
    return LOCK_WARNING, "building the index blocks writes to the table", forward, rollback


def _plan_drop_index(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.before, Index)
    reason = "takes an exclusive lock; rollback rebuilds the index"
    return LOCK_WARNING, reason, (f"DROP INDEX {_q(change.name)};",), (_create_index_sql(change.before),)


def _plan_rebuild_index(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.before, Index) and isinstance(change.after, Index)
    drop = f"DROP INDEX {_q(change.name)};"
    reason = "index definition changed; it is dropped and rebuilt, blocking writes"
    return (
        LOCK_WARNING,
        reason,
        (drop, _create_index_sql(change.after)),
        (drop, _create_index_sql(change.before)),
    )


def _plan_add_constraint(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.after, Constraint)
    table = _q(change.table)
    forward = (f"ALTER TABLE {table} ADD {_constraint_sql(change.after)};",)
    rollback = (f"ALTER TABLE {table} DROP CONSTRAINT {_q(change.name)};",)
    if on_new_table:
        return SAFE, "constrains a new table", forward, rollback
    return LOCK_WARNING, "validates every existing row under lock", forward, rollback


def _plan_drop_constraint(change: SchemaChange, on_new_table: bool) -> _StepParts:
    assert isinstance(change.before, Constraint)
    table = _q(change.table)
    forward = (f"ALTER TABLE {table} DROP CONSTRAINT {_q(change.name)};",)
    rollback = (f"ALTER TABLE {table} ADD {_constraint_sql(change.before)};",)
    return SAFE, "removes a constraint; no data is lost", forward, rollback


_PLANNERS: dict[str, Callable[[SchemaChange, bool], _StepParts]] = {
    ADD_TABLE: _plan_add_table,
    DROP_TABLE: _plan_drop_table,
    ADD_COLUMN: _plan_add_column,
    DROP_COLUMN: _plan_drop_column,
    ALTER_COLUMN_TYPE: _plan_alter_column_type,
    ALTER_COLUMN_NULLABILITY: _plan_alter_column_nullability,
    ALTER_COLUMN_DEFAULT: _plan_alter_column_default,
    ADD_INDEX: _plan_add_index,
    DROP_INDEX: _plan_drop_index,
    REBUILD_INDEX: _plan_rebuild_index,
    ADD_CONSTRAINT: _plan_add_constraint,
    DROP_CONSTRAINT: _plan_drop_constraint,
}

# --------------------------------------------------------------------------
# Type widening
# --------------------------------------------------------------------------

_WIDENINGS = {
    ("SMALLINT", "INTEGER"),
    ("SMALLINT", "BIGINT"),
    ("INTEGER", "BIGINT"),
    ("REAL", "DOUBLE PRECISION"),
    ("VARCHAR", "TEXT"),
}
_SIZED_TYPE = re.compile(r"(VARCHAR|NUMERIC)\((\d+)(?:,(\d+))?\)")


def _is_widening(old: str, new: str) -> bool:
    """Whether every value of type *old* is representable unchanged in *new*."""
    if (old, new) in _WIDENINGS:
        return True
    old_sized, new_sized = _SIZED_TYPE.fullmatch(old), _SIZED_TYPE.fullmatch(new)
    if old_sized is None:
        return False
    base = old_sized.group(1)
    if new_sized is None:
        return new == base or (base == "VARCHAR" and new == "TEXT")
    return (
        new_sized.group(1) == base
        and old_sized.group(3) == new_sized.group(3)
        and int(new_sized.group(2)) > int(old_sized.group(2))
    )


# --------------------------------------------------------------------------
# SQL rendering
# --------------------------------------------------------------------------

_BARE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*")


def _q(name: str) -> str:
    if _BARE_IDENTIFIER.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(_q(name) for name in names) + ")"


def _column_sql(column: Column) -> str:
    sql = f"{_q(column.name)} {column.data_type}"
    if not column.nullable:
        sql += " NOT NULL"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    return sql


def _constraint_sql(constraint: Constraint) -> str:
    sql = f"CONSTRAINT {_q(constraint.name)} "
    if constraint.kind == PRIMARY_KEY:
        return sql + f"PRIMARY KEY {_column_list(constraint.columns)}"
    if constraint.kind != FOREIGN_KEY:
        return sql + f"UNIQUE {_column_list(constraint.columns)}"
    sql += (
        f"FOREIGN KEY {_column_list(constraint.columns)} "
        f"REFERENCES {_q(constraint.ref_table or '')} {_column_list(constraint.ref_columns)}"
    )
    if constraint.on_delete:
        sql += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        sql += f" ON UPDATE {constraint.on_update}"
    return sql


def _create_table_sql(table: Table) -> str:
    items = [_column_sql(column) for column in table.columns]
    items += [_constraint_sql(c) for c in table.constraints if c.kind != FOREIGN_KEY]
    return f"CREATE TABLE {_q(table.name)} ({', '.join(items)});"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} {_column_list(index.columns)};"
