"""Diff two SQL schemas into an ordered, risk-classified migration with rollback SQL.

``plan_migration(base, target)`` accepts DDL text (parsed with
:func:`repo_ready.sql_schema_model_l23_c02.parse_schema`) or :class:`Schema`
values and returns a :class:`MigrationPlan` of :class:`MigrationStep` values.
Invalid input on either side raises :class:`SchemaValidationError` before any
step is planned.

Every step carries a risk level:

- ``safe``: no data loss and no long blocking lock (new tables, nullable or
  defaulted columns, dropping an index or constraint, objects on new tables);
- ``lock_warning``: no data loss, but the statement rewrites or scans an
  existing table or fails on existing rows (widening type changes, ``SET NOT
  NULL``, ``NOT NULL`` columns without a default, new indexes and constraints on
  existing tables, index and constraint rebuilds);
- ``destructive``: existing data is lost (dropped tables and columns, type
  changes that are not a known widening).

Rollback SQL is emitted only where the step is lossless; destructive steps have
``rollback_sql`` of ``None``.  Steps are ordered by phase so each statement
only depends on earlier ones (constraint and index drops, table creation,
column additions and alterations, rebuilds, column drops, table drops, then
index and constraint creation), with ties broken by table and object name, so
the plan depends only on the two schemas.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_identifier,
)

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_PHASES = (
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column",
    "rebuild",
    "drop_column",
    "drop_table",
    "create_index",
    "add_constraint",
)


@dataclass(frozen=True)
class MigrationStep:
    """One migration operation; ``target`` names the column, index or constraint it touches."""

    operation: str
    risk: str
    table: str
    target: str | None
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    steps: tuple[MigrationStep, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        """Every forward statement, in execution order."""
        return tuple(sql for step in self.steps for sql in step.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of the reversible steps, undoing the newest step first."""
        return tuple(sql for step in reversed(self.steps) for sql in step.rollback_sql or ())

    @property
    def irreversible_steps(self) -> tuple[MigrationStep, ...]:
        return tuple(step for step in self.steps if not step.reversible)

    @property
    def is_reversible(self) -> bool:
        """True when every step can be rolled back without data loss."""
        return not self.irreversible_steps

    @property
    def highest_risk(self) -> str | None:
        """The most severe risk level in the plan, or ``None`` for an empty plan."""
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=None)


def plan_migration(base: str | Schema, target: str | Schema) -> MigrationPlan:
    """Return the migration taking ``base`` to ``target`` (DDL text or :class:`Schema` values)."""
    base_schema = parse_schema(base) if isinstance(base, str) else base
    target_schema = parse_schema(target) if isinstance(target, str) else target
    planner = _Planner(base_schema, target_schema)
    planner.diff_tables()
    planner.diff_indexes()
    return MigrationPlan(steps=tuple(step for _, step in sorted(planner.keyed_steps, key=lambda item: item[0])))


class _Planner:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base = base
        self.target = target
        self.keyed_steps: list[tuple[tuple[int, int, str, str], MigrationStep]] = []
        self.new_tables = {t.name for t in target.tables} - {t.name for t in base.tables}
        self.dropped_tables = {t.name for t in base.tables} - {t.name for t in target.tables}

    def add(self, phase: str, step: MigrationStep, rank: int = 0) -> None:
        key = (_PHASES.index(phase), rank, step.table, step.target or "")
        self.keyed_steps.append((key, step))

    def diff_tables(self) -> None:
        for table in self.target.tables:
            old = self.base.table(table.name)
            if old is None:
                self._create_table(table)
            else:
                self._diff_columns(old, table)
                self._diff_constraints(old, table)
        for table in self.base.tables:
            if table.name in self.dropped_tables:
                self._drop_table(table)

    def diff_indexes(self) -> None:
        for index in self.target.indexes:
            old = self.base.index(index.name)
            if old is None or old.table in self.dropped_tables:
                self._create_index(index)
            elif old != index:
                self._rebuild_index(old, index)
        for index in self.base.indexes:
            if index.table in self.dropped_tables:
                continue
            if self.target.index(index.name) is None:
                self.add(
                    "drop_index",
                    MigrationStep(
                        "drop_index",
                        SAFE,
                        index.table,
                        index.name,
                        (_drop_index_sql(index),),
                        (index.to_sql(),),
                        "dropping an index loses no data",
                    ),
                )

    def _create_table(self, table: Table) -> None:
        inline = [c.to_sql() for c in table.constraints if c.kind != FOREIGN_KEY]
        body = ", ".join([column.to_sql() for column in table.columns] + inline)
        self.add(
            "create_table",
            MigrationStep(
                "create_table",
                SAFE,
                table.name,
                None,
                (f"CREATE TABLE {quote_identifier(table.name)} ({body});",),
                (f"DROP TABLE {quote_identifier(table.name)};",),
                "new table",
            ),
        )
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self._add_constraint(table.name, constraint)

    def _drop_table(self, table: Table) -> None:
        # Foreign keys between dropped tables are removed first so the drops can run in any order.
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY and constraint.ref_table in self.dropped_tables - {table.name}:
                self._drop_constraint(table.name, constraint)
        self.add(
            "drop_table",
            MigrationStep(
                "drop_table",
                DESTRUCTIVE,
                table.name,
                None,
                (f"DROP TABLE {quote_identifier(table.name)};",),
                None,
                "dropping a table deletes its rows",
            ),
        )

    def _diff_columns(self, old: Table, new: Table) -> None:
        for column in new.columns:
            previous = old.column(column.name)
            if previous is None:
                self._add_column(new.name, column)
            else:
                self._alter_column(new.name, previous, column)
        for column in old.columns:
            if new.column(column.name) is None:
                self.add(
                    "drop_column",
                    MigrationStep(
                        "drop_column",
                        DESTRUCTIVE,
                        old.name,
                        column.name,
                        (f"{_alter(old.name)} DROP COLUMN {quote_identifier(column.name)};",),
                        None,
                        "dropping a column deletes its values",
                    ),
                )

    def _add_column(self, table: str, column: Column) -> None:
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "nullable or defaulted column"
        else:
            risk, reason = LOCK_WARNING, "NOT NULL column without a default fails or rewrites a populated table"
        self.add(
            "add_column",
            MigrationStep(
                "add_column",
                risk,
                table,
                column.name,
                (f"{_alter(table)} ADD COLUMN {column.to_sql()};",),
                (f"{_alter(table)} DROP COLUMN {quote_identifier(column.name)};",),
                reason,
            ),
        )

    def _alter_column(self, table: str, old: Column, new: Column) -> None:
        prefix = f"{_alter(table)} ALTER COLUMN {quote_identifier(new.name)}"
        if old.data_type != new.data_type:
            forward = (f"{prefix} TYPE {new.data_type};",)
            if is_widening(old.data_type, new.data_type):
                step = MigrationStep(
                    "alter_column_type",
                    LOCK_WARNING,
                    table,
                    new.name,
                    forward,
                    (f"{prefix} TYPE {old.data_type};",),
                    f"widening {old.data_type} -> {new.data_type} rewrites the table",
                )
            else:
                step = MigrationStep(
                    "alter_column_type",
                    DESTRUCTIVE,
                    table,
                    new.name,
                    forward,
                    None,
                    f"{old.data_type} -> {new.data_type} may truncate or reject existing values",
                )
            self.add("alter_column", step, rank=0)
        if old.default != new.default:
            self.add(
                "alter_column",
                MigrationStep(
                    "alter_column_default",
                    SAFE,
                    table,
                    new.name,
                    (_default_sql(prefix, new.default),),
                    (_default_sql(prefix, old.default),),
                    "defaults only affect future inserts",
                ),
                rank=1,
            )
        if old.nullable != new.nullable:
            if new.nullable:
                step = MigrationStep(
                    "alter_column_nullability",
                    SAFE,
                    table,
                    new.name,
                    (f"{prefix} DROP NOT NULL;",),
                    (f"{prefix} SET NOT NULL;",),
                    "relaxing NOT NULL",
                )
            else:
                step = MigrationStep(
                    "alter_column_nullability",
                    LOCK_WARNING,
                    table,
                    new.name,
                    (f"{prefix} SET NOT NULL;",),
                    (f"{prefix} DROP NOT NULL;",),
                    "SET NOT NULL scans the table and fails on existing NULLs",
                )
            self.add("alter_column", step, rank=2)

    def _diff_constraints(self, old: Table, new: Table) -> None:
        for constraint in new.constraints:
            previous = old.constraint(constraint.name)
            if previous is None:
                self._add_constraint(new.name, constraint)
            elif previous != constraint:
                drop = f"{_alter(new.name)} DROP CONSTRAINT {quote_identifier(constraint.name)};"
                self.add(
                    "rebuild",
                    MigrationStep(
                        "rebuild_constraint",
                        LOCK_WARNING,
                        new.name,
                        constraint.name,
                        (drop, f"{_alter(new.name)} ADD {constraint.to_sql()};"),
                        (drop, f"{_alter(new.name)} ADD {previous.to_sql()};"),
                        "re-adding a constraint validates every existing row",
                    ),
                )
        for constraint in old.constraints:
            if new.constraint(constraint.name) is None:
                self._drop_constraint(old.name, constraint)

    def _add_constraint(self, table: str, constraint: Constraint) -> None:
        if table in self.new_tables:
            risk, reason = SAFE, "constraint on a new table"
        else:
            risk, reason = LOCK_WARNING, "adding a constraint validates every existing row"
        self.add(
            "add_constraint",
            MigrationStep(
                "add_constraint",
                risk,
                table,
                constraint.name,
                (f"{_alter(table)} ADD {constraint.to_sql()};",),
                (f"{_alter(table)} DROP CONSTRAINT {quote_identifier(constraint.name)};",),
                reason,
            ),
            # Keys must exist before the foreign keys that reference them.
            rank=int(constraint.kind == FOREIGN_KEY),
        )

    def _drop_constraint(self, table: str, constraint: Constraint) -> None:
        self.add(
            "drop_constraint",
            MigrationStep(
                "drop_constraint",
                SAFE,
                table,
                constraint.name,
                (f"{_alter(table)} DROP CONSTRAINT {quote_identifier(constraint.name)};",),
                (f"{_alter(table)} ADD {constraint.to_sql()};",),
                "dropping a constraint loses no data",
            ),
            # Foreign keys go first so the keys they reference can be dropped after them.
            rank=int(constraint.kind != FOREIGN_KEY),
        )

    def _create_index(self, index: Index) -> None:
        if index.table in self.new_tables:
            risk, reason = SAFE, "index on a new table"
        else:
            risk, reason = LOCK_WARNING, "building an index blocks writes to an existing table"
        self.add(
            "create_index",
            MigrationStep(
                "create_index", risk, index.table, index.name, (index.to_sql(),), (_drop_index_sql(index),), reason
            ),
        )

    def _rebuild_index(self, old: Index, new: Index) -> None:
        self.add(
            "rebuild",
            MigrationStep(
                "rebuild_index",
                LOCK_WARNING,
                new.table,
                new.name,
                (_drop_index_sql(old), new.to_sql()),
                (_drop_index_sql(new), old.to_sql()),
                "rebuilding an index blocks writes to the table",
            ),
        )


_INTEGER_RANKS = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANKS = {"REAL": 0, "DOUBLE PRECISION": 1}
_TEXT_TYPES = ("CHAR", "VARCHAR", "TEXT")


def is_widening(old: str, new: str) -> bool:
    """True when every value of normalized type ``old`` converts losslessly to ``new``."""
    old_base, old_params = _split_type(old)
    new_base, new_params = _split_type(new)
    for ranks in (_INTEGER_RANKS, _FLOAT_RANKS):
        if old_base in ranks and new_base in ranks:
            return not old_params and not new_params and ranks[new_base] > ranks[old_base]
    if old_base in _TEXT_TYPES and new_base in _TEXT_TYPES:
        if new_base == "TEXT" or (new_base == "VARCHAR" and not new_params):
            return True
        if new_base == "VARCHAR" and old_params and old_base != "TEXT":
            return new_params[0] >= old_params[0]
        return False
    if old_base == new_base == "NUMERIC":
        if not new_params:
            return True
        if len(old_params) not in (1, 2) or len(new_params) not in (1, 2):
            return False
        old_scale = old_params[1] if len(old_params) == 2 else 0
        new_scale = new_params[1] if len(new_params) == 2 else 0
        return new_scale >= old_scale and new_params[0] - new_scale >= old_params[0] - old_scale
    return False


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = re.fullmatch(r"([A-Z ]+?)(?:\(([\d, ]+)\))?", data_type)
    if match is None:
        return data_type, ()
    params = tuple(int(part) for part in match.group(2).split(",")) if match.group(2) else ()
    return match.group(1), params


def _alter(table: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)}"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_identifier(index.name)};"


def _default_sql(prefix: str, default: str | None) -> str:
    return f"{prefix} DROP DEFAULT;" if default is None else f"{prefix} SET DEFAULT {default};"
