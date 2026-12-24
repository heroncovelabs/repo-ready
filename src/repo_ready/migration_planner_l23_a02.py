"""Diff two SQL schemas and plan an ordered, risk-classified migration with rollback.

:func:`diff_schemas` compares a base and a target
:class:`~repo_ready.sql_schema_model_l23_a02.Schema` and returns one
:class:`MigrationOperation` per change: table adds/drops, column
adds/drops/type/nullability/default changes, index adds/drops/rebuilds and
constraint adds/drops (a changed constraint is a drop plus an add). Each
operation carries a risk level:

- ``safe``: metadata-only or on a table created by the same migration;
- ``lock_warning``: rewrites or scans an existing table under a lock, or can
  fail on existing rows;
- ``destructive``: loses data (dropped tables and columns, non-widening type
  changes).

Every operation emits forward SQL and, when the forward step loses no data,
rollback SQL that restores the base definition; destructive operations have
``rollback_sql`` set to ``None``. Operations are ordered so each statement's
dependencies exist: constraints and indexes are dropped first, then tables
and columns are added and altered, indexes and constraints are (re)built,
and columns and tables are dropped last. Foreign keys of new tables are added
after every table exists, so cyclic references are fine.

:func:`plan_migration` wraps the operations in a :class:`MigrationPlan`
whose ``rollback_sql`` is the full reverse script, or empty when any
operation is irreversible. Ties are broken by table and object name, so the
same pair of schemas always yields the same plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_ddl,
    quote_identifier,
    render_column,
    render_constraint,
    render_create_index,
    render_create_table,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Operation kinds in the order their forward SQL runs.
OPERATION_KINDS = (
    "drop_constraint",
    "drop_index",
    "add_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "rebuild_index",
    "add_index",
    "add_constraint",
    "drop_column",
    "drop_table",
)

_KIND_ORDER = {kind: index for index, kind in enumerate(OPERATION_KINDS)}
_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_TYPE_RE = re.compile(r"([A-Z ]+?)(?:\(([0-9, ]+)\))?\Z")


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change; ``name`` is the table, column, index or constraint changed."""

    kind: str
    table: str
    name: str
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None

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
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """The script undoing the whole plan, or ``()`` when any operation is irreversible."""
        if not self.reversible:
            return ()
        return tuple(sql for op in reversed(self.operations) for sql in op.rollback_sql or ())

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {clause};"


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {render_constraint(constraint)}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}")


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_identifier(index.name)};"


def _split_type(column_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.match(column_type)
    if match is None:
        return None
    args = tuple(int(arg) for arg in match.group(2).split(",")) if match.group(2) else ()
    return match.group(1), args


def _is_widening(old: str, new: str) -> bool:
    """Whether every value of type ``old`` converts to ``new`` without loss."""
    old_parts, new_parts = _split_type(old), _split_type(new)
    if old_parts is None or new_parts is None:
        return False
    (old_base, old_args), (new_base, new_args) = old_parts, new_parts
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
        old_scale, new_scale = (old_args + (0,))[1], (new_args + (0,))[1]
        return new_scale >= old_scale and new_args[0] - new_scale >= old_args[0] - old_scale
    return (old_base, new_base) == ("REAL", "DOUBLE PRECISION")


class _Planner:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base = base
        self.target = target
        self.base_tables = {t.name: t for t in base.tables}
        self.target_tables = {t.name: t for t in target.tables}
        self.new_tables = set(self.target_tables) - set(self.base_tables)
        self.operations: list[tuple[tuple, MigrationOperation]] = []

    def add(self, op: MigrationOperation, rank: int = 0) -> None:
        self.operations.append(((_KIND_ORDER[op.kind], rank, op.table, op.name), op))

    def plan(self) -> tuple[MigrationOperation, ...]:
        for name in sorted(self.new_tables):
            self._add_table(self.target_tables[name])
        for name in sorted(set(self.base_tables) - set(self.target_tables)):
            self._drop_table(self.base_tables[name])
        for name in sorted(set(self.base_tables) & set(self.target_tables)):
            self._diff_columns(self.base_tables[name], self.target_tables[name])
            self._diff_constraints(self.base_tables[name], self.target_tables[name])
        self._diff_indexes()
        self.operations.sort(key=lambda item: item[0])
        return tuple(op for _, op in self.operations)

    # -- tables ------------------------------------------------------------

    def _add_table(self, table: Table) -> None:
        self.add(MigrationOperation(
            "add_table", table.name, table.name, SAFE, "creates a new empty table",
            (render_create_table(table, include_foreign_keys=False),),
            (f"DROP TABLE {quote_identifier(table.name)};",),
        ))
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self._add_constraint(table.name, constraint)

    def _drop_table(self, table: Table) -> None:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self._drop_constraint(table.name, constraint)
        self.add(MigrationOperation(
            "drop_table", table.name, table.name, DESTRUCTIVE, "drops the table and all of its rows",
            (f"DROP TABLE {quote_identifier(table.name)};",), None,
        ))

    # -- columns -----------------------------------------------------------

    def _diff_columns(self, base: Table, target: Table) -> None:
        for column in target.columns:
            old = base.column(column.name)
            if old is None:
                self._add_column(target.name, column)
            else:
                self._alter_column(target.name, old, column)
        for column in base.columns:
            if target.column(column.name) is None:
                self.add(MigrationOperation(
                    "drop_column", base.name, column.name, DESTRUCTIVE, "drops the column and its data",
                    (_alter(base.name, f"DROP COLUMN {quote_identifier(column.name)}"),), None,
                ))

    def _add_column(self, table: str, column: Column) -> None:
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "adds a nullable or defaulted column"
        else:
            risk, reason = LOCK_WARNING, "adds a NOT NULL column without a default; fails on non-empty tables"
        self.add(MigrationOperation(
            "add_column", table, column.name, risk, reason,
            (_alter(table, f"ADD COLUMN {render_column(column)}"),),
            (_alter(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
        ))

    def _alter_column(self, table: str, old: Column, new: Column) -> None:
        column = quote_identifier(new.name)
        if old.type != new.type:
            forward = (_alter(table, f"ALTER COLUMN {column} TYPE {new.type}"),)
            if _is_widening(old.type, new.type):
                self.add(MigrationOperation(
                    "alter_column_type", table, new.name, LOCK_WARNING,
                    f"widens {old.type} to {new.type}; rewrites the table under an exclusive lock",
                    forward, (_alter(table, f"ALTER COLUMN {column} TYPE {old.type}"),),
                ))
            else:
                self.add(MigrationOperation(
                    "alter_column_type", table, new.name, DESTRUCTIVE,
                    f"converts {old.type} to {new.type}; existing values may be truncated or fail to convert",
                    forward, None,
                ))
        if old.nullable != new.nullable:
            set_not_null = _alter(table, f"ALTER COLUMN {column} SET NOT NULL")
            drop_not_null = _alter(table, f"ALTER COLUMN {column} DROP NOT NULL")
            if new.nullable:
                self.add(MigrationOperation(
                    "alter_column_nullability", table, new.name, SAFE, "drops the NOT NULL constraint",
                    (drop_not_null,), (set_not_null,),
                ))
            else:
                self.add(MigrationOperation(
                    "alter_column_nullability", table, new.name, LOCK_WARNING,
                    "adds NOT NULL; scans the table under an exclusive lock and fails if NULLs exist",
                    (set_not_null,), (drop_not_null,),
                ))
        if old.default != new.default:
            self.add(MigrationOperation(
                "alter_column_default", table, new.name, SAFE, "changes the column default",
                (self._default_sql(table, new),), (self._default_sql(table, old),),
            ))

    @staticmethod
    def _default_sql(table: str, column: Column) -> str:
        name = quote_identifier(column.name)
        if column.default is None:
            return _alter(table, f"ALTER COLUMN {name} DROP DEFAULT")
        return _alter(table, f"ALTER COLUMN {name} SET DEFAULT {column.default}")

    # -- constraints -------------------------------------------------------

    def _diff_constraints(self, base: Table, target: Table) -> None:
        old = {c.name: c for c in base.constraints}
        new = {c.name: c for c in target.constraints}
        for name in sorted(set(old) | set(new)):
            if old.get(name) == new.get(name):
                continue
            if name in old:
                self._drop_constraint(base.name, old[name])
            if name in new:
                self._add_constraint(target.name, new[name])

    def _add_constraint(self, table: str, constraint: Constraint) -> None:
        if table in self.new_tables:
            risk, reason = SAFE, "adds a constraint to a new empty table"
        else:
            risk, reason = LOCK_WARNING, "adds a constraint; validates existing rows under a lock"
        # Foreign keys go last so the keys they reference already exist.
        self.add(MigrationOperation(
            "add_constraint", table, constraint.name, risk, reason,
            (_add_constraint_sql(table, constraint),), (_drop_constraint_sql(table, constraint),),
        ), rank=int(constraint.kind == FOREIGN_KEY))

    def _drop_constraint(self, table: str, constraint: Constraint) -> None:
        # Foreign keys go first so the keys they reference can be dropped.
        self.add(MigrationOperation(
            "drop_constraint", table, constraint.name, SAFE, "drops a constraint; no data is lost",
            (_drop_constraint_sql(table, constraint),), (_add_constraint_sql(table, constraint),),
        ), rank=int(constraint.kind != FOREIGN_KEY))

    # -- indexes -----------------------------------------------------------

    def _diff_indexes(self) -> None:
        old = {i.name: i for i in self.base.indexes if i.table in self.target_tables}
        new = {i.name: i for i in self.target.indexes}
        for name in sorted(set(old) | set(new)):
            before, after = old.get(name), new.get(name)
            if before == after:
                continue
            if before is None:
                if after.table in self.new_tables:
                    risk, reason = SAFE, "builds an index on a new empty table"
                else:
                    risk, reason = LOCK_WARNING, "builds an index while blocking writes to the table"
                self.add(MigrationOperation(
                    "add_index", after.table, name, risk, reason,
                    (render_create_index(after),), (_drop_index_sql(after),),
                ))
            elif after is None:
                self.add(MigrationOperation(
                    "drop_index", before.table, name, SAFE, "drops an index; no data is lost",
                    (_drop_index_sql(before),), (render_create_index(before),),
                ))
            else:
                self.add(MigrationOperation(
                    "rebuild_index", after.table, name, LOCK_WARNING,
                    "index definition changed; drops and rebuilds it while blocking writes",
                    (_drop_index_sql(before), render_create_index(after)),
                    (_drop_index_sql(after), render_create_index(before)),
                ))


def diff_schemas(base: Schema, target: Schema) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``."""
    return _Planner(base, target).plan()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``, given as schemas or DDL text."""
    if isinstance(base, str):
        base = parse_ddl(base)
    if isinstance(target, str):
        target = parse_ddl(target)
    return MigrationPlan(diff_schemas(base, target))
