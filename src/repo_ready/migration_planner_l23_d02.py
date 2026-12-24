"""Diff two SQL schemas and plan a risk-classified migration with rollback SQL.

Pure standard library.  :func:`diff_schemas` compares a base and a target
:class:`~repo_ready.sql_schema_model_l23_d02.Schema` (or DDL text, parsed with
:func:`~repo_ready.sql_schema_model_l23_d02.parse_schema`, so invalid input
fails closed with a typed error) and returns ordered
:class:`MigrationOperation` values; :func:`plan_migration` wraps them in a
:class:`MigrationPlan`.

Every operation carries a risk level from :data:`RISK_LEVELS`:

- ``safe``: metadata-only or on a table created by the same migration --
  creating tables, adding nullable columns without a default, dropping
  indexes and constraints, relaxing ``NOT NULL``, changing defaults;
- ``lock_warning``: holds locks or rewrites/scans an existing table --
  creating indexes or constraints on existing tables, adding a ``NOT NULL``
  or defaulted column, setting ``NOT NULL``, widening a column type;
- ``destructive``: may lose data -- dropping tables or columns and any type
  change that is not a known widening (e.g. ``VARCHAR(50)`` -> ``VARCHAR(10)``).

Destructive operations have ``rollback_sql = None``: a rollback that cannot
restore the lost data is not offered.  Every other operation has rollback SQL
that undoes it losslessly.  A changed index or constraint is rebuilt as a drop
followed by a create.

Operations are emitted in dependency-safe phases -- drop foreign keys, drop
other constraints, drop indexes, create tables, add columns, alter columns,
drop columns, add constraints, create indexes, add foreign keys, drop tables
-- and sorted by table and object name inside each phase (added columns keep
declaration order; dropped tables go referencing-first), so the plan depends
only on the two schemas.  :attr:`MigrationPlan.rollback_sql` replays the
rollback statements of reversible operations in reverse order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from repo_ready.sql_schema_model_l23_d02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_ident,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "is_widening",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels from least to most dangerous.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

(
    _DROP_FOREIGN_KEY,
    _DROP_CONSTRAINT,
    _DROP_INDEX,
    _CREATE_TABLE,
    _ADD_COLUMN,
    _ALTER_COLUMN,
    _DROP_COLUMN,
    _ADD_CONSTRAINT,
    _CREATE_INDEX,
    _ADD_FOREIGN_KEY,
    _DROP_TABLE,
) = range(11)

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_TYPE_RE = re.compile(r"^([A-Z][A-Z ]*?)(?:\((\d+)(?:,(\d+))?\))?$")


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change with its forward SQL and, when lossless, rollback SQL."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered migration operations between two schemas."""

    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(statement for op in self.operations for statement in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of reversible operations, last operation first."""
        return tuple(
            statement for op in reversed(self.operations) if op.rollback_sql is not None for statement in op.rollback_sql
        )

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def is_reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "reversible": self.is_reversible,
            "max_risk": self.max_risk,
        }


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.match(data_type)
    if match is None:
        return None
    return match.group(1), tuple(int(group) for group in match.groups()[1:] if group is not None)


def is_widening(old_type: str, new_type: str) -> bool:
    """Return whether every ``old_type`` value converts to ``new_type`` and back unchanged."""
    old, new = _split_type(old_type), _split_type(new_type)
    if old is None or new is None or old == new:
        return False
    (old_base, old_params), (new_base, new_params) = old, new
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] > _INTEGER_RANK[old_base]
    if old_base == "VARCHAR" and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return not new_params or (bool(old_params) and new_params[0] > old_params[0])
    if old_base == new_base == "NUMERIC":
        if not new_params:
            return True
        if not old_params:
            return False
        old_scale = old_params[1] if len(old_params) > 1 else 0
        new_scale = new_params[1] if len(new_params) > 1 else 0
        return new_scale >= old_scale and new_params[0] - new_scale >= old_params[0] - old_scale
    return old_base == "REAL" and new_base == "DOUBLE PRECISION"


def _alter_table(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _alter_column(table: str, column: str, clause: str) -> str:
    return _alter_table(table, f"ALTER COLUMN {quote_ident(column)} {clause}")


def _set_default(table: str, column: Column) -> str:
    if column.default is None:
        return _alter_column(table, column.name, "DROP DEFAULT")
    return _alter_column(table, column.name, f"SET DEFAULT {column.default}")


def _set_nullable(table: str, column: Column) -> str:
    return _alter_column(table, column.name, "DROP NOT NULL" if column.nullable else "SET NOT NULL")


def _add_constraint(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"ADD {constraint.to_sql()}")


def _drop_constraint(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"DROP CONSTRAINT {quote_ident(constraint.name)}")


def _drop_index(index: Index) -> str:
    return f"DROP INDEX {quote_ident(index.name)};"


class _Planner:
    def __init__(self, base: Schema, target: Schema):
        self.base = base
        self.target = target
        self.steps: list[tuple[int, tuple[Any, ...], MigrationOperation]] = []

    def add(self, phase: int, op: MigrationOperation, order: int = 0) -> None:
        self.steps.append((phase, (op.table, order, op.name), op))

    def plan(self) -> tuple[MigrationOperation, ...]:
        base_names = set(self.base.table_names)
        target_names = set(self.target.table_names)
        for name in sorted(target_names - base_names):
            self.create_table(self.target.table(name))
        for order, name in enumerate(self.drop_order(base_names - target_names)):
            self.steps.append((_DROP_TABLE, (order,), self.drop_table(name)))
        for name in sorted(base_names & target_names):
            old, new = self.base.table(name), self.target.table(name)
            self.diff_columns(old, new)
            self.diff_constraints(old, new)
        self.diff_indexes(base_names, target_names)
        self.steps.sort(key=lambda step: (step[0], step[1]))
        return tuple(op for _, _, op in self.steps)

    def create_table(self, table: Table) -> None:
        self.add(
            _CREATE_TABLE,
            MigrationOperation(
                "create_table",
                table.name,
                table.name,
                SAFE,
                (table.to_sql(include_foreign_keys=False),),
                (f"DROP TABLE {quote_ident(table.name)};",),
                "new table",
            ),
        )
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self.add(
                    _ADD_FOREIGN_KEY,
                    MigrationOperation(
                        "add_constraint",
                        table.name,
                        constraint.name,
                        SAFE,
                        (_add_constraint(table.name, constraint),),
                        (_drop_constraint(table.name, constraint),),
                        "foreign key on a new, empty table",
                    ),
                )

    def drop_order(self, names: set[str]) -> list[str]:
        """Dropped tables ordered so referencing tables go before the tables they reference."""
        referenced_by = {name: set() for name in names}
        for name in names:
            for constraint in self.base.table(name).constraints:
                if constraint.kind == FOREIGN_KEY and constraint.ref_table in names and constraint.ref_table != name:
                    referenced_by[constraint.ref_table].add(name)
        order: list[str] = []
        remaining = set(names)
        while remaining:
            ready = sorted(name for name in remaining if not referenced_by[name] & remaining)
            # A foreign-key cycle has no ready table; fall back to name order.
            chosen = ready[0] if ready else min(remaining)
            order.append(chosen)
            remaining.discard(chosen)
        return order

    def drop_table(self, name: str) -> MigrationOperation:
        return MigrationOperation(
            "drop_table",
            name,
            name,
            DESTRUCTIVE,
            (f"DROP TABLE {quote_ident(name)};",),
            None,
            "dropping a table deletes its rows",
        )

    def diff_columns(self, old: Table, new: Table) -> None:
        for position, column in enumerate(new.columns):
            if old.column(column.name) is None:
                self.add(_ADD_COLUMN, self.add_column(new.name, column), order=position)
        for column in old.columns:
            if new.column(column.name) is None:
                self.add(
                    _DROP_COLUMN,
                    MigrationOperation(
                        "drop_column",
                        old.name,
                        column.name,
                        DESTRUCTIVE,
                        (_alter_table(old.name, f"DROP COLUMN {quote_ident(column.name)}"),),
                        None,
                        "dropping a column deletes its values",
                    ),
                )
        for column in new.columns:
            before = old.column(column.name)
            if before is not None:
                self.alter_column(new.name, before, column)

    def add_column(self, table: str, column: Column) -> MigrationOperation:
        if column.nullable and column.default is None:
            risk, reason = SAFE, "nullable column without default"
        elif not column.nullable and column.default is None:
            risk, reason = LOCK_WARNING, "NOT NULL column without default fails on non-empty tables"
        else:
            risk, reason = LOCK_WARNING, "column with default or NOT NULL may rewrite the table"
        return MigrationOperation(
            "add_column",
            table,
            column.name,
            risk,
            (_alter_table(table, f"ADD COLUMN {column.to_sql()}"),),
            (_alter_table(table, f"DROP COLUMN {quote_ident(column.name)}"),),
            reason,
        )

    def alter_column(self, table: str, old: Column, new: Column) -> None:
        if old.data_type != new.data_type:
            forward = (_alter_column(table, new.name, f"TYPE {new.data_type}"),)
            if is_widening(old.data_type, new.data_type):
                op = MigrationOperation(
                    "alter_column_type",
                    table,
                    new.name,
                    LOCK_WARNING,
                    forward,
                    (_alter_column(table, new.name, f"TYPE {old.data_type}"),),
                    f"widening {old.data_type} -> {new.data_type} may rewrite the table",
                )
            else:
                op = MigrationOperation(
                    "alter_column_type",
                    table,
                    new.name,
                    DESTRUCTIVE,
                    forward,
                    None,
                    f"{old.data_type} -> {new.data_type} may truncate values or fail to cast",
                )
            self.add(_ALTER_COLUMN, op)
        if old.nullable != new.nullable:
            self.add(
                _ALTER_COLUMN,
                MigrationOperation(
                    "alter_column_nullability",
                    table,
                    new.name,
                    SAFE if new.nullable else LOCK_WARNING,
                    (_set_nullable(table, new),),
                    (_set_nullable(table, old),),
                    "dropping NOT NULL" if new.nullable else "SET NOT NULL scans the table under lock",
                ),
            )
        if old.default != new.default:
            self.add(
                _ALTER_COLUMN,
                MigrationOperation(
                    "alter_column_default",
                    table,
                    new.name,
                    SAFE,
                    (_set_default(table, new),),
                    (_set_default(table, old),),
                    "default change only affects new rows",
                ),
            )

    def diff_constraints(self, old: Table, new: Table) -> None:
        for constraint in old.constraints:
            after = new.constraint(constraint.name)
            if after != constraint:
                self.add(
                    _DROP_FOREIGN_KEY if constraint.kind == FOREIGN_KEY else _DROP_CONSTRAINT,
                    MigrationOperation(
                        "drop_constraint",
                        old.name,
                        constraint.name,
                        SAFE,
                        (_drop_constraint(old.name, constraint),),
                        (_add_constraint(old.name, constraint),),
                        "constraint removed" if after is None else "rebuild: constraint definition changed",
                    ),
                )
        for constraint in new.constraints:
            before = old.constraint(constraint.name)
            if before != constraint:
                self.add(
                    _ADD_FOREIGN_KEY if constraint.kind == FOREIGN_KEY else _ADD_CONSTRAINT,
                    MigrationOperation(
                        "add_constraint",
                        new.name,
                        constraint.name,
                        LOCK_WARNING,
                        (_add_constraint(new.name, constraint),),
                        (_drop_constraint(new.name, constraint),),
                        "validating existing rows locks the table"
                        if before is None
                        else "rebuild: constraint definition changed",
                    ),
                )

    def diff_indexes(self, base_names: set[str], target_names: set[str]) -> None:
        for index in self.base.indexes:
            after = self.target.index(index.name)
            # Indexes on dropped tables disappear with the table unless the name is reused.
            if after != index and (index.table in target_names or after is not None):
                self.add(
                    _DROP_INDEX,
                    MigrationOperation(
                        "drop_index",
                        index.table,
                        index.name,
                        SAFE if after is None else LOCK_WARNING,
                        (_drop_index(index),),
                        (index.to_sql(),),
                        "index removed" if after is None else "rebuild: index definition changed",
                    ),
                )
        for index in self.target.indexes:
            before = self.base.index(index.name)
            if before == index:
                continue
            if index.table not in base_names:
                risk, reason = SAFE, "index on a new table"
            elif before is None:
                risk, reason = LOCK_WARNING, "building an index blocks writes to the table"
            else:
                risk, reason = LOCK_WARNING, "rebuild: index definition changed"
            self.add(
                _CREATE_INDEX,
                MigrationOperation("create_index", index.table, index.name, risk, (index.to_sql(),), (_drop_index(index),), reason),
            )


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if isinstance(schema, str):
        return parse_schema(schema)
    raise TypeError(f"expected a Schema or DDL string, got {type(schema).__name__}")


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that migrate ``base`` to ``target``."""
    return _Planner(_coerce(base), _coerce(target)).plan()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Return a :class:`MigrationPlan` that migrates ``base`` to ``target``."""
    return MigrationPlan(diff_schemas(base, target))
