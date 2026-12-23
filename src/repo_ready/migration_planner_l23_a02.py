"""Diff two SQL schemas and plan an ordered, risk-classified migration.

Pure standard library.  :func:`diff_schemas` compares a base and a target
schema (a :class:`~repo_ready.sql_schema_model_l23_a02.Schema` or DDL text)
and returns the changes in a deterministic order.  :func:`plan_migration`
turns those changes into PostgreSQL-flavoured :class:`MigrationStep` records,
each classified as:

- ``safe``: metadata-only or on a brand-new table;
- ``lock_warning``: rewrites, scans or blocks writes on an existing table
  (``CREATE INDEX``, widening type changes, ``SET NOT NULL``, adding a
  ``NOT NULL`` column without a default);
- ``destructive``: may lose data (dropping tables or columns, narrowing or
  incompatible type changes).

Every step carries rollback SQL when the step is lossless; destructive steps
carry none, and :meth:`MigrationPlan.rollback_sql` refuses with
:class:`IrreversibleMigrationError` rather than return a partial rollback.

Steps run in phases so dependencies are satisfied: drop indexes, create
tables (referenced tables first), add columns, alter columns, drop columns,
drop tables (referencing tables first), create indexes.  Constraint changes
on a table present in both schemas are not planned; they raise
:class:`UnsupportedChangeError` so a migration is never silently incomplete.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaError,
    Table,
    parse_schema,
    quote_ident,
)

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

ADD_TABLE = "add_table"
DROP_TABLE = "drop_table"
ADD_COLUMN = "add_column"
DROP_COLUMN = "drop_column"
ALTER_COLUMN_TYPE = "alter_column_type"
ALTER_COLUMN_NULLABLE = "alter_column_nullable"
ALTER_COLUMN_DEFAULT = "alter_column_default"
ADD_INDEX = "add_index"
DROP_INDEX = "drop_index"
REBUILD_INDEX = "rebuild_index"
CHANGE_KINDS = (
    ADD_TABLE,
    DROP_TABLE,
    ADD_COLUMN,
    DROP_COLUMN,
    ALTER_COLUMN_TYPE,
    ALTER_COLUMN_NULLABLE,
    ALTER_COLUMN_DEFAULT,
    ADD_INDEX,
    DROP_INDEX,
    REBUILD_INDEX,
)

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_SIZED_TYPE = re.compile(r"(VARCHAR|NUMERIC)(?:\((\d+)(?:,(\d+))?\))?\Z")


class UnsupportedChangeError(SchemaError):
    """The diff contains a change the planner cannot express safely."""


class IrreversibleMigrationError(SchemaError):
    """A rollback was requested for a plan containing lossy steps."""


@dataclass(frozen=True)
class SchemaChange:
    """One difference between the base and target schema."""

    kind: str
    table: str
    name: str | None = None
    before: Table | Column | Index | None = None
    after: Table | Column | Index | None = None


@dataclass(frozen=True)
class MigrationStep:
    kind: str
    table: str
    name: str | None
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    steps: tuple[MigrationStep, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(step.forward_sql for step in self.steps)

    @property
    def reversible(self) -> bool:
        return all(step.reversible for step in self.steps)

    @property
    def irreversible_steps(self) -> tuple[MigrationStep, ...]:
        return tuple(step for step in self.steps if not step.reversible)

    @property
    def max_risk(self) -> str:
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)

    def rollback_sql(self) -> tuple[str, ...]:
        """Statements undoing the plan, in reverse step order."""
        if not self.reversible:
            lossy = ", ".join(f"{s.kind} {s.table}{'.' + s.name if s.name else ''}" for s in self.irreversible_steps)
            raise IrreversibleMigrationError(f"plan cannot be rolled back losslessly: {lossy}")
        return tuple(step.rollback_sql for step in reversed(self.steps))


# --------------------------------------------------------------------------- diff


def _as_schema(schema: Schema | str) -> Schema:
    return parse_schema(schema) if isinstance(schema, str) else schema


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[SchemaChange, ...]:
    """Changes turning ``base`` into ``target``, sorted by kind, table and name."""
    base, target = _as_schema(base), _as_schema(target)
    changes: list[SchemaChange] = []
    for name in sorted(set(base.table_names) | set(target.table_names)):
        before, after = base.table(name), target.table(name)
        if before is None:
            changes.append(SchemaChange(ADD_TABLE, name, before=None, after=after))
        elif after is None:
            changes.append(SchemaChange(DROP_TABLE, name, before=before, after=None))
        else:
            changes.extend(_diff_table(before, after))

    base_indexes = {index.name: index for index in base.indexes}
    target_indexes = {index.name: index for index in target.indexes}
    for name in sorted(set(base_indexes) | set(target_indexes)):
        before, after = base_indexes.get(name), target_indexes.get(name)
        if before == after:
            continue
        if after is None:
            if target.table(before.table) is not None:
                changes.append(SchemaChange(DROP_INDEX, before.table, name, before, None))
        elif before is None or target.table(before.table) is None:
            changes.append(SchemaChange(ADD_INDEX, after.table, name, None, after))
        else:
            changes.append(SchemaChange(REBUILD_INDEX, after.table, name, before, after))
    return tuple(sorted(changes, key=lambda c: (CHANGE_KINDS.index(c.kind), c.table, c.name or "")))


def _diff_table(before: Table, after: Table) -> list[SchemaChange]:
    if set(before.constraints) != set(after.constraints):
        raise UnsupportedChangeError(f"constraint changes on existing table {before.name!r} are not supported")
    changes: list[SchemaChange] = []
    for column in after.columns:
        old = before.column(column.name)
        if old is None:
            changes.append(SchemaChange(ADD_COLUMN, after.name, column.name, None, column))
            continue
        if old.data_type != column.data_type:
            changes.append(SchemaChange(ALTER_COLUMN_TYPE, after.name, column.name, old, column))
        if old.nullable != column.nullable:
            changes.append(SchemaChange(ALTER_COLUMN_NULLABLE, after.name, column.name, old, column))
        if old.default != column.default:
            changes.append(SchemaChange(ALTER_COLUMN_DEFAULT, after.name, column.name, old, column))
    for column in before.columns:
        if after.column(column.name) is None:
            changes.append(SchemaChange(DROP_COLUMN, before.name, column.name, column, None))
    return changes


# --------------------------------------------------------------------------- SQL rendering


def _names(columns: tuple[str, ...]) -> str:
    return ", ".join(quote_ident(column) for column in columns)


def column_sql(column: Column) -> str:
    sql = f"{quote_ident(column.name)} {column.data_type}"
    if not column.nullable:
        sql += " NOT NULL"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    return sql


def constraint_sql(constraint: Constraint) -> str:
    prefix = f"CONSTRAINT {quote_ident(constraint.name)} " if constraint.name else ""
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY ({_names(constraint.columns)})"
    elif constraint.kind == FOREIGN_KEY:
        body = f"FOREIGN KEY ({_names(constraint.columns)}) REFERENCES {quote_ident(constraint.ref_table)}"
        if constraint.ref_columns:
            body += f" ({_names(constraint.ref_columns)})"
        if constraint.on_delete:
            body += f" ON DELETE {constraint.on_delete}"
        if constraint.on_update:
            body += f" ON UPDATE {constraint.on_update}"
    elif constraint.kind == UNIQUE:
        body = f"UNIQUE ({_names(constraint.columns)})"
    else:
        body = f"CHECK ({constraint.expression})"
    return prefix + body


def create_table_sql(table: Table) -> str:
    parts = [column_sql(column) for column in table.columns]
    parts += [constraint_sql(constraint) for constraint in table.constraints]
    return f"CREATE TABLE {quote_ident(table.name)} ({', '.join(parts)});"


def create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    entries = ", ".join(
        quote_ident(name) + entry[len(name) :] for entry, name in zip(index.columns, index.column_names)
    )
    return f"CREATE {unique}INDEX {quote_ident(index.name)} ON {quote_ident(index.table)} ({entries});"


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _set_default(column: Column) -> str:
    if column.default is None:
        return f"ALTER COLUMN {quote_ident(column.name)} DROP DEFAULT"
    return f"ALTER COLUMN {quote_ident(column.name)} SET DEFAULT {column.default}"


def _set_nullable(column: Column) -> str:
    action = "DROP NOT NULL" if column.nullable else "SET NOT NULL"
    return f"ALTER COLUMN {quote_ident(column.name)} {action}"


def is_widening(old_type: str, new_type: str) -> bool:
    """Whether every value of ``old_type`` fits in ``new_type`` unchanged."""
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_type in ranks and new_type in ranks:
            return ranks[new_type] >= ranks[old_type]
    if new_type == "TEXT":
        return old_type == "TEXT" or old_type.startswith("VARCHAR")
    old, new = _SIZED_TYPE.match(old_type), _SIZED_TYPE.match(new_type)
    if not (old and new and old.group(1) == new.group(1)):
        return False
    if new.group(2) is None:
        return True
    if old.group(2) is None:
        return False
    old_scale, new_scale = int(old.group(3) or 0), int(new.group(3) or 0)
    old_whole, new_whole = int(old.group(2)) - old_scale, int(new.group(2)) - new_scale
    return new_whole >= old_whole and new_scale >= old_scale


# --------------------------------------------------------------------------- planning


def _table_order(tables: list[Table]) -> list[Table]:
    """Order ``tables`` so referenced tables precede tables referencing them."""
    by_name = {table.name: table for table in tables}
    pending = {
        table.name: {
            c.ref_table for c in table.constraints if c.kind == FOREIGN_KEY and c.ref_table in by_name
        } - {table.name}
        for table in tables
    }
    ordered: list[Table] = []
    while pending:
        ready = sorted(name for name, deps in pending.items() if not deps)
        if not ready:
            raise UnsupportedChangeError(f"foreign-key cycle between tables {', '.join(sorted(pending))}")
        for name in ready:
            ordered.append(by_name[name])
            del pending[name]
        for deps in pending.values():
            deps.difference_update(ready)
    return ordered


def _step(change: SchemaChange, risk: str, forward: str, rollback: str | None, reason: str) -> MigrationStep:
    return MigrationStep(change.kind, change.table, change.name, risk, forward, rollback, reason)


def _drop_index_step(change: SchemaChange, kind: str) -> MigrationStep:
    index = change.before
    return MigrationStep(
        kind, change.table, change.name, SAFE,
        f"DROP INDEX {quote_ident(index.name)};", create_index_sql(index),
        "dropping an index loses no data; it can be rebuilt",
    )


def _create_index_step(change: SchemaChange, kind: str, new_tables: set[str]) -> MigrationStep:
    index = change.after
    if index.table in new_tables:
        risk, reason = SAFE, "index on a newly created, empty table"
    else:
        risk, reason = LOCK_WARNING, "building an index blocks writes to the table until it finishes"
    return MigrationStep(
        kind, change.table, change.name, risk,
        create_index_sql(index), f"DROP INDEX {quote_ident(index.name)};", reason,
    )


def _column_step(change: SchemaChange) -> MigrationStep:
    old, new, table = change.before, change.after, change.table
    if change.kind == ADD_COLUMN:
        rollback = _alter(table, f"DROP COLUMN {quote_ident(new.name)}")
        if new.nullable or new.default is not None:
            return _step(change, SAFE, _alter(table, f"ADD COLUMN {column_sql(new)}"), rollback,
                         "nullable or defaulted column is added without touching rows")
        return _step(change, LOCK_WARNING, _alter(table, f"ADD COLUMN {column_sql(new)}"), rollback,
                     "NOT NULL column without a default fails on non-empty tables; backfill first")
    if change.kind == DROP_COLUMN:
        return _step(change, DESTRUCTIVE, _alter(table, f"DROP COLUMN {quote_ident(old.name)}"), None,
                     "dropping a column deletes its data")
    if change.kind == ALTER_COLUMN_TYPE:
        forward = _alter(table, f"ALTER COLUMN {quote_ident(new.name)} TYPE {new.data_type}")
        if is_widening(old.data_type, new.data_type):
            rollback = _alter(table, f"ALTER COLUMN {quote_ident(old.name)} TYPE {old.data_type}")
            return _step(change, LOCK_WARNING, forward, rollback,
                         f"widening {old.data_type} to {new.data_type} may rewrite the table")
        return _step(change, DESTRUCTIVE, forward, None,
                     f"converting {old.data_type} to {new.data_type} may truncate or reject data")
    if change.kind == ALTER_COLUMN_NULLABLE:
        if new.nullable:
            return _step(change, SAFE, _alter(table, _set_nullable(new)), _alter(table, _set_nullable(old)),
                         "relaxing NOT NULL is metadata-only")
        return _step(change, LOCK_WARNING, _alter(table, _set_nullable(new)), _alter(table, _set_nullable(old)),
                     "SET NOT NULL scans the whole table under lock")
    return _step(change, SAFE, _alter(table, _set_default(new)), _alter(table, _set_default(old)),
                 "changing a default affects only future inserts")


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Ordered, risk-classified steps migrating ``base`` to ``target``."""
    changes = diff_schemas(base, target)
    by_kind: dict[str, list[SchemaChange]] = {kind: [] for kind in CHANGE_KINDS}
    for change in changes:
        by_kind[change.kind].append(change)
    new_tables = {change.table for change in by_kind[ADD_TABLE]}

    steps: list[MigrationStep] = []
    steps += [_drop_index_step(c, DROP_INDEX) for c in by_kind[DROP_INDEX]]
    steps += [_drop_index_step(c, REBUILD_INDEX) for c in by_kind[REBUILD_INDEX]]
    for table in _table_order([c.after for c in by_kind[ADD_TABLE]]):
        steps.append(MigrationStep(
            ADD_TABLE, table.name, None, SAFE, create_table_sql(table),
            f"DROP TABLE {quote_ident(table.name)};", "new table",
        ))
    for kind in (ADD_COLUMN, ALTER_COLUMN_TYPE, ALTER_COLUMN_NULLABLE, ALTER_COLUMN_DEFAULT, DROP_COLUMN):
        steps += [_column_step(change) for change in by_kind[kind]]
    for table in reversed(_table_order([c.before for c in by_kind[DROP_TABLE]])):
        steps.append(MigrationStep(
            DROP_TABLE, table.name, None, DESTRUCTIVE, f"DROP TABLE {quote_ident(table.name)};",
            None, "dropping a table deletes all of its rows",
        ))
    steps += [_create_index_step(c, REBUILD_INDEX, new_tables) for c in by_kind[REBUILD_INDEX]]
    steps += [_create_index_step(c, ADD_INDEX, new_tables) for c in by_kind[ADD_INDEX]]
    return MigrationPlan(tuple(steps))
