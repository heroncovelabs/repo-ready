"""Diff two SQL schemas and plan an ordered, risk-classified migration with rollback.

:func:`diffSchemas` compares a base and a target schema (DDL text or
:class:`~repo_ready.sql_schema_model_l23_a02.Schema`; both are validated, so
duplicate names or invalid foreign keys raise
:class:`~repo_ready.sql_schema_model_l23_a02.SchemaValidationError`) and
returns one :class:`MigrationOperation` per change. :func:`planMigration`
wraps them in a :class:`MigrationPlan` with the forward and rollback scripts.

Every operation has a risk level from ``RISK_LEVELS``:

- ``safe``: metadata-only or on a table created by the same plan;
- ``lock_warning``: no data is lost but the table is locked, scanned or
  rewritten (index builds, adding or validating constraints, ``SET NOT
  NULL``, adding a ``NOT NULL`` column, widening a column type);
- ``destructive``: data can be lost (dropping a table or column, narrowing
  or converting a column type).

An operation carries rollback SQL only when its forward step is lossless;
destructive operations have none, and the plan's ``rollback_sql`` is
``None`` unless every operation is reversible.

Operations are ordered so the script applies cleanly: index and constraint
drops, column and table drops, table creation, column additions and
alterations, constraint additions (foreign keys last) and finally index
builds; ties are broken by table name, object name and ``OPERATION_KINDS``
order, so plans are fully deterministic. New tables are created without
their foreign keys, which are added afterwards so creation order never
matters. The SQL follows PostgreSQL syntax.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parseSchema,
    quoteIdentifier,
    validateSchema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diffSchemas",
    "planMigration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Operation kinds in the order operations on the same object are applied.
OPERATION_KINDS = (
    "drop_index",
    "drop_constraint",
    "drop_column",
    "drop_table",
    "create_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "add_constraint",
    "replace_constraint",
    "create_index",
    "rebuild_index",
)

# Phases of the forward script; an operation's phase is its primary sort key.
_DROP_INDEX, _DROP_FOREIGN_KEY, _DROP_CONSTRAINT, _DROP_COLUMN, _DROP_TABLE = range(5)
_CREATE_TABLE, _ADD_COLUMN, _ALTER_COLUMN, _ADD_CONSTRAINT, _ADD_FOREIGN_KEY, _CREATE_INDEX = range(5, 11)

_RISK_ORDER = {risk: index for index, risk in enumerate(RISK_LEVELS)}
_KIND_ORDER = {kind: index for index, kind in enumerate(OPERATION_KINDS)}

_TYPE_RE = re.compile(r"(?P<name>[A-Z][A-Z ]*?)(?:\((?P<precision>\d+)(?:, (?P<scale>\d+))?\))?")
_INTEGER_RANKS = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANKS = {"REAL": 0, "DOUBLE PRECISION": 1}
_LENGTH_TYPES = frozenset({"VARCHAR", "VARBINARY"})


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change: ``name`` is the table, column, constraint or index it affects.

    ``forward`` holds the SQL statements applying the change and
    ``rollback`` the statements undoing it, or ``None`` when the change is
    not lossless.
    """

    kind: str
    table: str
    name: str
    risk: str
    forward: tuple[str, ...]
    rollback: tuple[str, ...] | None
    detail: str

    @property
    def reversible(self) -> bool:
        return self.rollback is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered migration operations with the scripts derived from them."""

    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(statement for operation in self.operations for statement in operation.forward)

    @property
    def reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """The statements undoing the whole plan, or ``None`` when an operation is irreversible."""
        if not self.reversible:
            return None
        return tuple(statement for operation in reversed(self.operations) for statement in operation.rollback or ())

    @property
    def risk(self) -> str:
        """The most severe risk of any operation (``safe`` for an empty plan)."""
        return max((operation.risk for operation in self.operations), key=_RISK_ORDER.__getitem__, default=SAFE)

    def summary(self) -> dict[str, object]:
        counts: dict[str, object] = {"operations": len(self.operations)}
        counts.update({risk: sum(operation.risk == risk for operation in self.operations) for risk in RISK_LEVELS})
        counts["risk"] = self.risk
        counts["reversible"] = self.reversible
        return counts


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quoteIdentifier(table)} {clause};"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quoteIdentifier(index.name)};"


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {constraint.to_sql()}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quoteIdentifier(constraint.name)}")


def _set_default_sql(table: str, column: Column) -> str:
    action = "DROP DEFAULT" if column.default is None else f"SET DEFAULT {column.default}"
    return _alter(table, f"ALTER COLUMN {quoteIdentifier(column.name)} {action}")


def _is_widening(old: str, new: str) -> bool:
    """Return whether converting type ``old`` to ``new`` keeps every value intact."""
    old_match, new_match = _TYPE_RE.fullmatch(old), _TYPE_RE.fullmatch(new)
    if old_match is None or new_match is None:
        return False
    for ranks in (_INTEGER_RANKS, _FLOAT_RANKS):
        if old in ranks and new in ranks:
            return ranks[old] < ranks[new]
    old_name, new_name = old_match["name"], new_match["name"]
    if old_name == "VARCHAR" and new == "TEXT":
        return True
    if old_name == new_name and old_name in _LENGTH_TYPES:
        return new_match["precision"] is None or (
            old_match["precision"] is not None and int(new_match["precision"]) >= int(old_match["precision"])
        )
    if old_name == new_name == "NUMERIC":
        if new_match["precision"] is None:
            return True
        if old_match["precision"] is None:
            return False
        old_scale, new_scale = int(old_match["scale"] or 0), int(new_match["scale"] or 0)
        old_digits = int(old_match["precision"]) - old_scale
        return new_scale >= old_scale and int(new_match["precision"]) - new_scale >= old_digits
    return False


class _PlanBuilder:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base = base
        self.target = target
        self.new_tables = {table.name for table in target.tables if base.table(table.name) is None}
        self.dropped_tables = {table.name for table in base.tables if target.table(table.name) is None}
        # (table, column) pairs that disappear, including every column of a dropped table.
        self.dropped_columns = {
            (table.name, column.name)
            for table in base.tables
            for column in table.columns
            if table.name in self.dropped_tables or target.table(table.name).column(column.name) is None
        }
        self.entries: list[tuple[tuple[int, str, str, int], MigrationOperation]] = []

    def add(
        self,
        phase: int,
        kind: str,
        table: str,
        name: str,
        risk: str,
        forward: list[str],
        rollback: list[str] | None,
        detail: str,
    ) -> None:
        operation = MigrationOperation(
            kind, table, name, risk, tuple(forward), None if rollback is None else tuple(rollback), detail
        )
        self.entries.append(((phase, table, name, _KIND_ORDER[kind]), operation))

    def operations(self) -> tuple[MigrationOperation, ...]:
        for table in self.base.tables:
            if table.name in self.dropped_tables:
                self.drop_table(table)
        for table in self.target.tables:
            before = self.base.table(table.name)
            if before is None:
                self.create_table(table)
            else:
                self.diff_table(before, table)
        self.diff_indexes()
        return tuple(operation for _, operation in sorted(self.entries, key=lambda entry: entry[0]))

    # Tables ------------------------------------------------------------

    def drop_table(self, table: Table) -> None:
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self.drop_constraint(table.name, constraint)
        self.add(
            _DROP_TABLE, "drop_table", table.name, table.name, DESTRUCTIVE,
            [f"DROP TABLE {quoteIdentifier(table.name)};"], None,
            f"drops table {table.name!r} and all of its rows",
        )

    def create_table(self, table: Table) -> None:
        self.add(
            _CREATE_TABLE, "create_table", table.name, table.name, SAFE,
            [table.to_sql(foreign_keys=False)], [f"DROP TABLE {quoteIdentifier(table.name)};"],
            f"creates table {table.name!r}",
        )
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self.add_constraint(table.name, constraint)

    def diff_table(self, before: Table, after: Table) -> None:
        for column in before.columns:
            if after.column(column.name) is None:
                self.add(
                    _DROP_COLUMN, "drop_column", after.name, column.name, DESTRUCTIVE,
                    [_alter(after.name, f"DROP COLUMN {quoteIdentifier(column.name)}")], None,
                    f"drops column {after.name}.{column.name} and its data",
                )
        for column in after.columns:
            old = before.column(column.name)
            if old is None:
                self.add_column(after.name, column)
            else:
                self.diff_column(after.name, old, column)
        for constraint in before.constraints:
            if after.constraint(constraint.name) is None:
                self.drop_constraint(after.name, constraint)
        for constraint in after.constraints:
            old = before.constraint(constraint.name)
            if old is None:
                self.add_constraint(after.name, constraint)
            elif old != constraint:
                self.replace_constraint(after.name, old, constraint)

    # Columns -----------------------------------------------------------

    def add_column(self, table: str, column: Column) -> None:
        if column.nullable:
            risk, detail = SAFE, f"adds nullable column {table}.{column.name}"
        else:
            risk = LOCK_WARNING
            detail = f"adds NOT NULL column {table}.{column.name}, which fills or rewrites existing rows"
        self.add(
            _ADD_COLUMN, "add_column", table, column.name, risk,
            [_alter(table, f"ADD COLUMN {column.to_sql()}")],
            [_alter(table, f"DROP COLUMN {quoteIdentifier(column.name)}")],
            detail,
        )

    def diff_column(self, table: str, before: Column, after: Column) -> None:
        name = quoteIdentifier(after.name)
        label = f"{table}.{after.name}"
        if before.type != after.type:
            forward = [_alter(table, f"ALTER COLUMN {name} TYPE {after.type}")]
            if _is_widening(before.type, after.type):
                self.add(
                    _ALTER_COLUMN, "alter_column_type", table, after.name, LOCK_WARNING, forward,
                    [_alter(table, f"ALTER COLUMN {name} TYPE {before.type}")],
                    f"widens {label} from {before.type} to {after.type}, rewriting the table",
                )
            else:
                self.add(
                    _ALTER_COLUMN, "alter_column_type", table, after.name, DESTRUCTIVE, forward, None,
                    f"converts {label} from {before.type} to {after.type}, which can lose or reject data",
                )
        if before.nullable != after.nullable:
            drop, set_ = _alter(table, f"ALTER COLUMN {name} DROP NOT NULL"), _alter(table, f"ALTER COLUMN {name} SET NOT NULL")
            if after.nullable:
                self.add(
                    _ALTER_COLUMN, "alter_column_nullability", table, after.name, SAFE, [drop], [set_],
                    f"makes {label} nullable",
                )
            else:
                self.add(
                    _ALTER_COLUMN, "alter_column_nullability", table, after.name, LOCK_WARNING, [set_], [drop],
                    f"makes {label} NOT NULL, scanning the table under lock",
                )
        if before.default != after.default:
            self.add(
                _ALTER_COLUMN, "alter_column_default", table, after.name, SAFE,
                [_set_default_sql(table, after)], [_set_default_sql(table, before)],
                f"changes the default of {label}",
            )

    # Constraints -------------------------------------------------------

    def depends_on_dropped(self, table: str, constraint: Constraint) -> bool:
        if any((table, column) in self.dropped_columns for column in constraint.columns):
            return True
        return any((constraint.ref_table, column) in self.dropped_columns for column in constraint.ref_columns)

    def drop_constraint(self, table: str, constraint: Constraint) -> None:
        self.add(
            _DROP_FOREIGN_KEY if constraint.kind == FOREIGN_KEY else _DROP_CONSTRAINT,
            "drop_constraint", table, constraint.name, SAFE,
            [_drop_constraint_sql(table, constraint)], [_add_constraint_sql(table, constraint)],
            f"drops {constraint.kind} constraint {constraint.name!r} from {table!r}",
        )

    def add_constraint(self, table: str, constraint: Constraint) -> None:
        if table in self.new_tables:
            risk, detail = SAFE, f"adds {constraint.kind} constraint {constraint.name!r} to new table {table!r}"
        else:
            risk = LOCK_WARNING
            detail = f"adds {constraint.kind} constraint {constraint.name!r} to {table!r}, validating existing rows under lock"
        self.add(
            _ADD_FOREIGN_KEY if constraint.kind == FOREIGN_KEY else _ADD_CONSTRAINT,
            "add_constraint", table, constraint.name, risk,
            [_add_constraint_sql(table, constraint)], [_drop_constraint_sql(table, constraint)],
            detail,
        )

    def replace_constraint(self, table: str, before: Constraint, after: Constraint) -> None:
        # A constraint on a disappearing column must go before that column does.
        if self.depends_on_dropped(table, before):
            self.drop_constraint(table, before)
            self.add_constraint(table, after)
            return
        self.add(
            _ADD_FOREIGN_KEY if after.kind == FOREIGN_KEY else _ADD_CONSTRAINT,
            "replace_constraint", table, after.name, LOCK_WARNING,
            [_drop_constraint_sql(table, before), _add_constraint_sql(table, after)],
            [_drop_constraint_sql(table, after), _add_constraint_sql(table, before)],
            f"redefines constraint {after.name!r} on {table!r}, validating existing rows under lock",
        )

    # Indexes -----------------------------------------------------------

    def diff_indexes(self) -> None:
        for index in self.base.indexes:
            if self.target.index(index.name) is None and index.table not in self.dropped_tables:
                self.drop_index(index)
        for index in self.target.indexes:
            before = self.base.index(index.name)
            if before is None or before.table in self.dropped_tables:
                self.create_index(index)
            elif before != index:
                if any((before.table, column) in self.dropped_columns for column in before.columns):
                    self.drop_index(before)
                    self.create_index(index)
                else:
                    self.add(
                        _CREATE_INDEX, "rebuild_index", index.table, index.name, LOCK_WARNING,
                        [_drop_index_sql(before), index.to_sql()], [_drop_index_sql(index), before.to_sql()],
                        f"rebuilds index {index.name!r} on {index.table!r} with a new definition, blocking writes",
                    )

    def drop_index(self, index: Index) -> None:
        self.add(
            _DROP_INDEX, "drop_index", index.table, index.name, SAFE,
            [_drop_index_sql(index)], [index.to_sql()],
            f"drops index {index.name!r} from {index.table!r}",
        )

    def create_index(self, index: Index) -> None:
        if index.table in self.new_tables:
            risk, detail = SAFE, f"creates index {index.name!r} on new table {index.table!r}"
        else:
            risk, detail = LOCK_WARNING, f"builds index {index.name!r} on {index.table!r}, blocking writes"
        self.add(
            _CREATE_INDEX, "create_index", index.table, index.name, risk,
            [index.to_sql()], [_drop_index_sql(index)],
            detail,
        )


def _coerce(schema: object, label: str) -> Schema:
    if isinstance(schema, str):
        return parseSchema(schema)
    if isinstance(schema, Schema):
        validateSchema(schema)
        return schema
    raise TypeError(f"{label} must be DDL text or a Schema")


def diffSchemas(base: Schema | str, target: Schema | str) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations migrating ``base`` to ``target``.

    Raises:
        TypeError: When either argument is neither a string nor a Schema.
        DdlParseError: When DDL text cannot be parsed.
        SchemaValidationError: When either schema is invalid.
    """
    return _PlanBuilder(_coerce(base, "base"), _coerce(target, "target")).operations()


def planMigration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Return the :class:`MigrationPlan` migrating ``base`` to ``target`` (see :func:`diffSchemas`)."""
    return MigrationPlan(diffSchemas(base, target))
