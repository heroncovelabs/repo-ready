"""Diff two SQL schemas and plan a risk-classified migration with rollback SQL.

:func:`diff_schemas` compares a base and a target schema (DDL text or a
:class:`~repo_ready.sql_schema_model_l23_b02.Schema`) and returns the
changes as ordered :class:`MigrationStep` objects; :func:`plan_migration`
wraps them in a :class:`MigrationPlan`. Generated SQL targets PostgreSQL.

Every step carries a risk level from :data:`RISK_LEVELS`:

- ``safe``: metadata-only or on a table created by the same migration;
- ``lock_warning``: holds locks or scans/rewrites existing rows (new indexes
  and constraints on existing tables, ``SET NOT NULL``, widening type
  changes, ``NOT NULL`` columns added without a default, dropped indexes);
- ``destructive``: loses data (dropped tables and columns, narrowing or
  incompatible type changes).

A step's ``rollback_sql`` undoes it when the forward step is lossless and is
``None`` for destructive steps. Steps are emitted in dependency order:

1. dropped or redefined constraints (foreign keys first), including the
   foreign keys of dropped tables;
2. dropped or redefined indexes;
3. created tables (without foreign keys);
4. added columns, then column type/default/nullability changes, then
   dropped columns;
5. dropped tables;
6. created indexes;
7. added constraints (foreign keys last, after the keys they reference).

Tables, columns, indexes and constraints are visited in a fixed order, so the
same inputs always produce the same plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    CONSTRAINT_KINDS,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationPlan",
    "MigrationStep",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_SIZED_TYPE_RE = re.compile(r"(VARCHAR|NUMERIC)(?:\((\d+)(?:, (\d+))?\))?")
_SIMPLE_IDENTIFIER_RE = re.compile(r"[a-z_][a-z0-9_]*")


@dataclass(frozen=True)
class MigrationStep:
    """One migration operation on ``table``; ``name`` is the object it changes."""

    operation: str
    risk: str
    table: str
    name: str
    forward_sql: str
    rollback_sql: str | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    """An ordered migration from a base schema to a target schema."""

    steps: tuple[MigrationStep, ...]

    @property
    def risk(self) -> str:
        """The most severe risk of any step, ``safe`` for an empty plan."""
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)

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
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements in reverse step order.

        Empty when any step is irreversible: a partial rollback would leave
        the schema in a state that matches neither base nor target.
        """
        if not self.reversible:
            return ()
        return tuple(step.rollback_sql for step in reversed(self.steps) if step.rollback_sql is not None)


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration that turns ``base`` into ``target``."""
    return MigrationPlan(diff_schemas(base, target))


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[MigrationStep, ...]:
    """Return the ordered, risk-classified steps that turn ``base`` into ``target``.

    DDL text is parsed with :func:`parse_schema`, so invalid input raises
    :class:`~repo_ready.sql_schema_model_l23_b02.SchemaError`.
    """
    base_schema = parse_schema(base) if isinstance(base, str) else base
    target_schema = parse_schema(target) if isinstance(target, str) else target

    added = [table for table in target_schema.tables if base_schema.table(table.name) is None]
    dropped = [table for table in base_schema.tables if target_schema.table(table.name) is None]
    kept = [(table, target_schema.table(table.name)) for table in base_schema.tables if table not in dropped]
    added_names = {table.name for table in added}
    dropped_names = {table.name for table in dropped}

    steps: list[MigrationStep] = []

    removed_constraints = [(table.name, c) for table in dropped for c in table.constraints if c.kind == FOREIGN_KEY]
    removed_constraints += [(old.name, c) for old, new in kept for c in old.constraints if new.constraint(c.name) != c]
    for table_name, constraint in sorted(removed_constraints, key=_drop_constraint_order):
        steps.append(_drop_constraint(table_name, constraint))

    for index in base_schema.indexes:
        if index.table not in dropped_names and target_schema.index(index.name) != index:
            steps.append(_drop_index(index))

    steps.extend(_create_table(table) for table in added)
    for old, new in kept:
        steps.extend(_add_column(new.name, column) for column in new.columns if old.column(column.name) is None)
    for old, new in kept:
        steps.extend(_alter_columns(old, new))
    for old, new in kept:
        steps.extend(_drop_column(old.name, column) for column in old.columns if new.column(column.name) is None)
    steps.extend(_drop_table(table) for table in dropped)

    for index in target_schema.indexes:
        if base_schema.index(index.name) != index:
            steps.append(_create_index(index, on_new_table=index.table in added_names))

    added_constraints = [(table.name, c) for table in added for c in table.constraints if c.kind == FOREIGN_KEY]
    added_constraints += [(new.name, c) for old, new in kept for c in new.constraints if old.constraint(c.name) != c]
    for table_name, constraint in sorted(added_constraints, key=_add_constraint_order):
        steps.append(_add_constraint(table_name, constraint, on_new_table=table_name in added_names))

    return tuple(steps)


def _add_constraint_order(item: tuple[str, Constraint]) -> tuple[int, str, str]:
    table_name, constraint = item
    return CONSTRAINT_KINDS.index(constraint.kind), table_name, constraint.name


def _drop_constraint_order(item: tuple[str, Constraint]) -> tuple[int, str, str]:
    table_name, constraint = item
    return -CONSTRAINT_KINDS.index(constraint.kind), table_name, constraint.name


def _alter_columns(old: Table, new: Table) -> list[MigrationStep]:
    steps = []
    for column in new.columns:
        previous = old.column(column.name)
        if previous is None:
            continue
        if previous.data_type != column.data_type:
            steps.append(_alter_column_type(new.name, previous, column))
        if previous.default != column.default:
            steps.append(_change_default(new.name, previous, column))
        if previous.nullable != column.nullable:
            steps.append(_change_nullability(new.name, column))
    return steps


def _create_table(table: Table) -> MigrationStep:
    definitions = [_column_sql(column) for column in table.columns]
    definitions += [_constraint_sql(c) for c in table.constraints if c.kind != FOREIGN_KEY]
    name = _quote(table.name)
    return MigrationStep(
        "create_table", SAFE, table.name, table.name, f"CREATE TABLE {name} ({', '.join(definitions)});", f"DROP TABLE {name};"
    )


def _drop_table(table: Table) -> MigrationStep:
    return MigrationStep("drop_table", DESTRUCTIVE, table.name, table.name, f"DROP TABLE {_quote(table.name)};", None)


def _add_column(table: str, column: Column) -> MigrationStep:
    # A NOT NULL column without a default cannot be backfilled and fails on non-empty tables.
    risk = LOCK_WARNING if not column.nullable and column.default is None else SAFE
    return MigrationStep(
        "add_column",
        risk,
        table,
        column.name,
        f"ALTER TABLE {_quote(table)} ADD COLUMN {_column_sql(column)};",
        f"ALTER TABLE {_quote(table)} DROP COLUMN {_quote(column.name)};",
    )


def _drop_column(table: str, column: Column) -> MigrationStep:
    return MigrationStep(
        "drop_column",
        DESTRUCTIVE,
        table,
        column.name,
        f"ALTER TABLE {_quote(table)} DROP COLUMN {_quote(column.name)};",
        None,
    )


def _alter_column_type(table: str, old: Column, new: Column) -> MigrationStep:
    prefix = f"ALTER TABLE {_quote(table)} ALTER COLUMN {_quote(new.name)} TYPE"
    if _is_widening(old.data_type, new.data_type):
        return MigrationStep(
            "alter_column_type", LOCK_WARNING, table, new.name, f"{prefix} {new.data_type};", f"{prefix} {old.data_type};"
        )
    return MigrationStep("alter_column_type", DESTRUCTIVE, table, new.name, f"{prefix} {new.data_type};", None)


def _change_default(table: str, old: Column, new: Column) -> MigrationStep:
    prefix = f"ALTER TABLE {_quote(table)} ALTER COLUMN {_quote(new.name)}"
    forward = f"{prefix} DROP DEFAULT;" if new.default is None else f"{prefix} SET DEFAULT {new.default};"
    rollback = f"{prefix} DROP DEFAULT;" if old.default is None else f"{prefix} SET DEFAULT {old.default};"
    operation = "drop_column_default" if new.default is None else "set_column_default"
    return MigrationStep(operation, SAFE, table, new.name, forward, rollback)


def _change_nullability(table: str, column: Column) -> MigrationStep:
    prefix = f"ALTER TABLE {_quote(table)} ALTER COLUMN {_quote(column.name)}"
    if column.nullable:
        return MigrationStep("drop_not_null", SAFE, table, column.name, f"{prefix} DROP NOT NULL;", f"{prefix} SET NOT NULL;")
    return MigrationStep("set_not_null", LOCK_WARNING, table, column.name, f"{prefix} SET NOT NULL;", f"{prefix} DROP NOT NULL;")


def _create_index(index: Index, on_new_table: bool) -> MigrationStep:
    return MigrationStep(
        "create_index",
        SAFE if on_new_table else LOCK_WARNING,
        index.table,
        index.name,
        _create_index_sql(index),
        f"DROP INDEX {_quote(index.name)};",
    )


def _drop_index(index: Index) -> MigrationStep:
    return MigrationStep(
        "drop_index", LOCK_WARNING, index.table, index.name, f"DROP INDEX {_quote(index.name)};", _create_index_sql(index)
    )


def _add_constraint(table: str, constraint: Constraint, on_new_table: bool) -> MigrationStep:
    return MigrationStep(
        "add_constraint",
        SAFE if on_new_table else LOCK_WARNING,
        table,
        constraint.name,
        f"ALTER TABLE {_quote(table)} ADD {_constraint_sql(constraint)};",
        f"ALTER TABLE {_quote(table)} DROP CONSTRAINT {_quote(constraint.name)};",
    )


def _drop_constraint(table: str, constraint: Constraint) -> MigrationStep:
    return MigrationStep(
        "drop_constraint",
        SAFE,
        table,
        constraint.name,
        f"ALTER TABLE {_quote(table)} DROP CONSTRAINT {_quote(constraint.name)};",
        f"ALTER TABLE {_quote(table)} ADD {_constraint_sql(constraint)};",
    )


def _is_widening(old: str, new: str) -> bool:
    """Whether converting ``old`` values to ``new`` can never lose data."""
    if old in _INTEGER_RANK and new in _INTEGER_RANK:
        return _INTEGER_RANK[new] > _INTEGER_RANK[old]
    if (old, new) == ("REAL", "DOUBLE PRECISION"):
        return True
    old_match = _SIZED_TYPE_RE.fullmatch(old)
    if old_match is not None and old_match.group(1) == "VARCHAR" and new == "TEXT":
        return True
    new_match = _SIZED_TYPE_RE.fullmatch(new)
    if old_match is None or new_match is None or old_match.group(1) != new_match.group(1):
        return False
    if new_match.group(2) is None:
        return True
    if old_match.group(2) is None:
        return False
    old_precision, new_precision = int(old_match.group(2)), int(new_match.group(2))
    if old_match.group(1) == "VARCHAR":
        return new_precision >= old_precision
    old_scale, new_scale = int(old_match.group(3) or 0), int(new_match.group(3) or 0)
    return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale


def _quote(name: str) -> str:
    if _SIMPLE_IDENTIFIER_RE.fullmatch(name):
        return name
    return '"' + name.replace('"', '""') + '"'


def _column_list(names: tuple[str, ...]) -> str:
    return ", ".join(_quote(name) for name in names)


def _column_sql(column: Column) -> str:
    sql = f"{_quote(column.name)} {column.data_type}"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    if not column.nullable:
        sql += " NOT NULL"
    return sql


def _constraint_sql(constraint: Constraint) -> str:
    prefix = f"CONSTRAINT {_quote(constraint.name)}"
    if constraint.kind == PRIMARY_KEY:
        return f"{prefix} PRIMARY KEY ({_column_list(constraint.columns)})"
    if constraint.kind == UNIQUE:
        return f"{prefix} UNIQUE ({_column_list(constraint.columns)})"
    if constraint.kind == CHECK:
        return f"{prefix} CHECK ({constraint.expression})"
    sql = (
        f"{prefix} FOREIGN KEY ({_column_list(constraint.columns)}) "
        f"REFERENCES {_quote(constraint.ref_table or '')} ({_column_list(constraint.ref_columns)})"
    )
    if constraint.on_delete:
        sql += f" ON DELETE {constraint.on_delete}"
    if constraint.on_update:
        sql += f" ON UPDATE {constraint.on_update}"
    return sql


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_quote(index.name)} ON {_quote(index.table)} ({_column_list(index.columns)});"
