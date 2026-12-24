"""Deterministic schema diff engine and safe migration/rollback planner.

Pure standard library.  :func:`diff_schemas` compares a base and a target
schema -- DDL text or a :class:`~repo_ready.sql_schema_model_l23_d02.Schema` --
and returns ordered :class:`MigrationStep` records; :func:`plan_migration`
wraps them in a :class:`MigrationPlan`.  Both schemas are validated first, so
duplicate names or invalid foreign-key targets raise
:class:`~repo_ready.sql_schema_model_l23_d02.SchemaValidationError` before any
SQL is planned.

Detected changes are table adds/drops, column adds/drops, column type,
nullability and default changes, constraint adds/drops/changes and index
adds/drops/rebuilds.  A table or column rename is planned as a drop plus an
add.

Risk levels (:data:`RISK_LEVELS`)
---------------------------------
``safe``
    No data loss and no long-held locks: creating tables, adding nullable or
    defaulted columns, dropping indexes and constraints, relaxing ``NOT
    NULL``, changing defaults, and anything on a table created by the plan.
``lock_warning``
    No data loss, but existing rows are scanned or rewritten under a lock:
    building indexes, adding constraints, ``SET NOT NULL``, widening a column
    type and adding a ``NOT NULL`` column without a default.
``destructive``
    Existing data is lost: dropping tables or columns and any column type
    change that is not a known widening.

Ordering and rollback
---------------------
Steps run in :data:`PHASES` order (dependents are dropped before what they
depend on, and created after it); within a phase they are sorted by table and
object name, with added columns in declared order.  Every non-destructive step
carries the SQL that reverses it; a destructive step cannot be undone without
the lost data, so its ``rollback_sql`` is ``None``.
:attr:`MigrationPlan.rollback_sql` replays the step rollbacks in reverse order
and is ``None`` unless every step is reversible.
"""

from __future__ import annotations

from dataclasses import dataclass

from .sql_schema_model_l23_d02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    validate_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "PHASES",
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

#: Risk levels, from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

#: Operations in the order their steps run.
PHASES: tuple[str, ...] = (
    "drop_foreign_key",
    "drop_constraint",
    "drop_index",
    "drop_column",
    "drop_table",
    "create_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "add_constraint",
    "add_foreign_key",
    "create_index",
)

_PHASE_ORDER = {phase: position for position, phase in enumerate(PHASES)}
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}


@dataclass(frozen=True)
class MigrationStep:
    operation: str
    table: str
    name: str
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
    def rollback_sql(self) -> tuple[str, ...] | None:
        if not self.reversible:
            return None
        return tuple(step.rollback_sql for step in reversed(self.steps) if step.rollback_sql)

    @property
    def max_risk(self) -> str:
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)


def _render_column(column: Column) -> str:
    text = f"{column.name} {column.data_type}"
    if not column.nullable:
        text += " NOT NULL"
    if column.default is not None:
        text += f" DEFAULT {column.default}"
    return text


def _render_constraint(constraint: Constraint) -> str:
    columns = ", ".join(constraint.columns)
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY ({columns})"
    elif constraint.kind == FOREIGN_KEY:
        body = f"FOREIGN KEY ({columns}) REFERENCES {constraint.ref_table} ({', '.join(constraint.ref_columns)})"
        if constraint.on_delete:
            body += f" ON DELETE {constraint.on_delete}"
        if constraint.on_update:
            body += f" ON UPDATE {constraint.on_update}"
    elif constraint.kind == CHECK:
        body = f"CHECK ({constraint.expression})"
    else:
        body = f"UNIQUE ({columns})"
    return f"CONSTRAINT {constraint.name} {body}"


def _create_table_sql(table: Table) -> str:
    parts = [_render_column(column) for column in table.columns]
    parts += [_render_constraint(c) for c in table.constraints if c.kind != FOREIGN_KEY]
    return f"CREATE TABLE {table.name} ({', '.join(parts)});"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {index.name} ON {index.table} ({', '.join(index.columns)});"


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return f"ALTER TABLE {table} ADD {_render_constraint(constraint)};"


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return f"ALTER TABLE {table} DROP CONSTRAINT {constraint.name};"


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    base, _, arguments = data_type.partition("(")
    numbers = tuple(int(part) for part in arguments.rstrip(")").split(",") if part.strip().isdigit())
    return base, numbers


def _is_widening(old: str, new: str) -> bool:
    """Whether every value of type ``old`` is preserved exactly by type ``new``."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] > _INTEGER_RANK[old_base]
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
    return old_base == "REAL" and new_base == "DOUBLE PRECISION"


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    if not isinstance(schema, Schema):
        raise TypeError(f"schema must be a Schema or DDL str, not {type(schema).__name__}")
    validate_schema(schema)
    return schema


class _Planner:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base_tables = {table.name: table for table in base.tables}
        self.target_tables = {table.name: table for table in target.tables}
        self.base_indexes = {index.name: index for index in base.indexes}
        self.target_indexes = {index.name: index for index in target.indexes}
        self.keyed_steps: list[tuple[int, str, int, str, MigrationStep]] = []

    def add(self, step: MigrationStep, position: int = 0) -> None:
        self.keyed_steps.append((_PHASE_ORDER[step.operation], step.table, position, step.name, step))

    def steps(self) -> tuple[MigrationStep, ...]:
        self.plan_tables()
        for name in sorted(self.base_tables.keys() & self.target_tables.keys()):
            self.plan_columns(self.base_tables[name], self.target_tables[name])
            self.plan_constraints(self.base_tables[name], self.target_tables[name])
        self.plan_indexes()
        return tuple(step for *_, step in sorted(self.keyed_steps, key=lambda item: item[:4]))

    def plan_tables(self) -> None:
        for name in sorted(self.target_tables.keys() - self.base_tables.keys()):
            table = self.target_tables[name]
            self.add(
                MigrationStep("create_table", name, name, SAFE, _create_table_sql(table), f"DROP TABLE {name};", "new table")
            )
            for constraint in table.constraints:
                if constraint.kind == FOREIGN_KEY:
                    self.add_constraint(table.name, constraint, SAFE, "foreign key on new table")
        for name in sorted(self.base_tables.keys() - self.target_tables.keys()):
            table = self.base_tables[name]
            for constraint in table.constraints:
                if constraint.kind == FOREIGN_KEY and constraint.ref_table != name:
                    self.drop_constraint(name, constraint, "foreign key on dropped table")
            self.add(
                MigrationStep("drop_table", name, name, DESTRUCTIVE, f"DROP TABLE {name};", None, "table and its rows are deleted")
            )

    def plan_columns(self, base: Table, target: Table) -> None:
        table = target.name
        for position, column in enumerate(target.columns):
            old = base.column(column.name)
            if old is None:
                self.add_column(table, column, position)
                continue
            if old.data_type != column.data_type:
                self.alter_type(table, old, column)
            if old.nullable != column.nullable:
                self.alter_nullability(table, old, column)
            if old.default != column.default:
                self.alter_default(table, old, column)
        for column in base.columns:
            if target.column(column.name) is None:
                self.add(
                    MigrationStep(
                        "drop_column",
                        table,
                        column.name,
                        DESTRUCTIVE,
                        f"ALTER TABLE {table} DROP COLUMN {column.name};",
                        None,
                        "column and its values are deleted",
                    )
                )

    def add_column(self, table: str, column: Column, position: int) -> None:
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "new nullable or defaulted column"
        else:
            risk, reason = LOCK_WARNING, "NOT NULL column without default fails on non-empty tables"
        self.add(
            MigrationStep(
                "add_column",
                table,
                column.name,
                risk,
                f"ALTER TABLE {table} ADD COLUMN {_render_column(column)};",
                f"ALTER TABLE {table} DROP COLUMN {column.name};",
                reason,
            ),
            position,
        )

    def alter_type(self, table: str, old: Column, new: Column) -> None:
        statement = f"ALTER TABLE {table} ALTER COLUMN {new.name} TYPE {{}};"
        if _is_widening(old.data_type, new.data_type):
            risk, rollback = LOCK_WARNING, statement.format(old.data_type)
            reason = f"widening {old.data_type} to {new.data_type} rewrites the table"
        else:
            risk, rollback = DESTRUCTIVE, None
            reason = f"converting {old.data_type} to {new.data_type} may lose or reject data"
        self.add(MigrationStep("alter_column_type", table, new.name, risk, statement.format(new.data_type), rollback, reason))

    def alter_nullability(self, table: str, old: Column, new: Column) -> None:
        prefix = f"ALTER TABLE {table} ALTER COLUMN {new.name}"
        set_sql, drop_sql = f"{prefix} SET NOT NULL;", f"{prefix} DROP NOT NULL;"
        if new.nullable:
            step = MigrationStep("alter_column_nullability", table, new.name, SAFE, drop_sql, set_sql, "NOT NULL relaxed")
        else:
            step = MigrationStep(
                "alter_column_nullability", table, new.name, LOCK_WARNING, set_sql, drop_sql, "SET NOT NULL scans the table"
            )
        self.add(step)

    def alter_default(self, table: str, old: Column, new: Column) -> None:
        prefix = f"ALTER TABLE {table} ALTER COLUMN {new.name}"

        def default_sql(default: str | None) -> str:
            return f"{prefix} DROP DEFAULT;" if default is None else f"{prefix} SET DEFAULT {default};"

        self.add(
            MigrationStep(
                "alter_column_default", table, new.name, SAFE, default_sql(new.default), default_sql(old.default), "default changed"
            )
        )

    def plan_constraints(self, base: Table, target: Table) -> None:
        old = {constraint.name: constraint for constraint in base.constraints}
        new = {constraint.name: constraint for constraint in target.constraints}
        for name in sorted(old):
            if new.get(name) != old[name]:
                reason = "constraint removed" if name not in new else "constraint definition changed"
                self.drop_constraint(base.name, old[name], reason)
        for name in sorted(new):
            if old.get(name) != new[name]:
                self.add_constraint(target.name, new[name], LOCK_WARNING, "existing rows are validated under a lock")

    def add_constraint(self, table: str, constraint: Constraint, risk: str, reason: str) -> None:
        operation = "add_foreign_key" if constraint.kind == FOREIGN_KEY else "add_constraint"
        self.add(
            MigrationStep(
                operation,
                table,
                constraint.name,
                risk,
                _add_constraint_sql(table, constraint),
                _drop_constraint_sql(table, constraint),
                reason,
            )
        )

    def drop_constraint(self, table: str, constraint: Constraint, reason: str) -> None:
        operation = "drop_foreign_key" if constraint.kind == FOREIGN_KEY else "drop_constraint"
        self.add(
            MigrationStep(
                operation,
                table,
                constraint.name,
                SAFE,
                _drop_constraint_sql(table, constraint),
                _add_constraint_sql(table, constraint),
                reason,
            )
        )

    def plan_indexes(self) -> None:
        for name in sorted(self.base_indexes):
            index = self.base_indexes[name]
            if self.target_indexes.get(name) != index and index.table in self.target_tables:
                reason = "index removed" if name not in self.target_indexes else "index definition changed; rebuilt"
                self.add(
                    MigrationStep("drop_index", index.table, name, SAFE, f"DROP INDEX {name};", _create_index_sql(index), reason)
                )
        for name in sorted(self.target_indexes):
            index = self.target_indexes[name]
            if self.base_indexes.get(name) == index:
                continue
            if index.table not in self.base_tables:
                risk, reason = SAFE, "index on new table"
            elif name in self.base_indexes:
                risk, reason = LOCK_WARNING, "index definition changed; rebuilt, blocking writes"
            else:
                risk, reason = LOCK_WARNING, "index build blocks writes on an existing table"
            self.add(MigrationStep("create_index", index.table, name, risk, _create_index_sql(index), f"DROP INDEX {name};", reason))


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[MigrationStep, ...]:
    """Return the ordered steps that migrate ``base`` to ``target``."""
    return _Planner(_coerce(base), _coerce(target)).steps()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` with its rollback."""
    return MigrationPlan(steps=diff_schemas(base, target))
