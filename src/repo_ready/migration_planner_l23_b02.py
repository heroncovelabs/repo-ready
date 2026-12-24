"""Diff two SQL schemas and plan an ordered, risk-classified migration.

Pure standard library.  :func:`plan_migration` (or :func:`diff_schemas` for
the bare operation list) accepts the base and target schema as DDL text or as
:class:`~repo_ready.sql_schema_model_l23_b02.Schema` objects.  Both are
validated first, so duplicate tables/columns or dangling foreign keys raise
:class:`~repo_ready.sql_schema_model_l23_b02.SchemaValidationError` before
any SQL is produced.

Every :class:`Operation` carries a risk level from :data:`RISK_LEVELS`:

- ``safe``: metadata-only or applies to a table created by the same plan;
- ``lock_warning``: keeps data but takes a heavy lock, rewrites or scans the
  table, or may fail on existing rows (index builds, constraint validation,
  ``SET NOT NULL``, widening type changes, ``NOT NULL`` columns without a
  default);
- ``destructive``: loses data (table and column drops, narrowing or
  incompatible type changes).

Operations whose effect can be undone without losing data carry rollback SQL;
the others have ``rollback=None``.  Forward steps are emitted in phases so
each statement only depends on earlier ones:

1. drop indexes, 2. drop constraints, 3. create tables (without foreign
keys), 4. add columns, 5. alter columns, 6. rebuild changed indexes,
7. add constraints (unique/primary keys before checks and foreign keys),
8. create indexes, 9. drop columns, 10. drop tables.

Within a phase, tables, columns, indexes and constraints are visited in a
fixed order, so the same input always yields the same plan.
:attr:`MigrationPlan.rollback_sql` replays the operations' rollback SQL in
reverse, and is ``None`` when any operation is irreversible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Schema,
    parse_schema,
    quote_identifier,
    validate_schema,
)

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

DROP_INDEX = "drop_index"
DROP_CONSTRAINT = "drop_constraint"
CREATE_TABLE = "create_table"
ADD_COLUMN = "add_column"
ALTER_COLUMN_TYPE = "alter_column_type"
ALTER_COLUMN_NULLABILITY = "alter_column_nullability"
ALTER_COLUMN_DEFAULT = "alter_column_default"
REBUILD_INDEX = "rebuild_index"
ADD_CONSTRAINT = "add_constraint"
CREATE_INDEX = "create_index"
DROP_COLUMN = "drop_column"
DROP_TABLE = "drop_table"
OPERATION_KINDS = (
    DROP_INDEX,
    DROP_CONSTRAINT,
    CREATE_TABLE,
    ADD_COLUMN,
    ALTER_COLUMN_TYPE,
    ALTER_COLUMN_NULLABILITY,
    ALTER_COLUMN_DEFAULT,
    REBUILD_INDEX,
    ADD_CONSTRAINT,
    CREATE_INDEX,
    DROP_COLUMN,
    DROP_TABLE,
)

_CONSTRAINT_ORDER = {PRIMARY_KEY: 0, UNIQUE: 1, CHECK: 2, FOREIGN_KEY: 3}
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}
_TYPE_PATTERN = re.compile(r"([A-Z][A-Z ]*?)(?:\((\d+(?:,\d+)*)\))?")


@dataclass(frozen=True)
class Operation:
    kind: str
    table: str
    name: str | None
    risk: str
    forward: tuple[str, ...]
    rollback: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for operation in self.operations for sql in operation.forward)

    @property
    def reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        if not self.reversible:
            return None
        return tuple(
            sql for operation in reversed(self.operations) for sql in operation.rollback or ()
        )

    @property
    def irreversible(self) -> tuple[Operation, ...]:
        return tuple(operation for operation in self.operations if not operation.reversible)

    @property
    def risk(self) -> str:
        """The highest risk level of any operation (``safe`` for an empty plan)."""
        return max(
            (operation.risk for operation in self.operations),
            key=RISK_LEVELS.index,
            default=SAFE,
        )


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, Schema):
        return validate_schema(schema)
    return parse_schema(schema)


def _split_type(data_type: str) -> tuple[str, tuple[int, ...] | None]:
    match = _TYPE_PATTERN.fullmatch(data_type)
    if match is None:
        return data_type, None
    params = match.group(2)
    return match.group(1), tuple(int(p) for p in params.split(",")) if params else None


def is_widening(old_type: str, new_type: str) -> bool:
    """True when every value of ``old_type`` fits ``new_type`` unchanged."""
    if old_type == new_type:
        return True
    old_base, old_params = _split_type(old_type)
    new_base, new_params = _split_type(new_type)
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] >= _INTEGER_RANK[old_base]
    if old_base in _FLOAT_RANK and new_base in _FLOAT_RANK:
        return _FLOAT_RANK[new_base] >= _FLOAT_RANK[old_base]
    if old_base in {"CHAR", "VARCHAR"} and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return new_params is None or (old_params is not None and new_params >= old_params)
    if old_base == new_base == "NUMERIC":
        if new_params is None:
            return True
        if old_params is None:
            return False
        old_precision, old_scale = (*old_params, 0)[:2]
        new_precision, new_scale = (*new_params, 0)[:2]
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


def _alter_table(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {clause};"


def _alter_column(table: str, column: str, clause: str) -> str:
    return _alter_table(table, f"ALTER COLUMN {quote_identifier(column)} {clause}")


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"ADD {constraint.constraint_sql()}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}")


def _set_default_sql(table: str, column: Column) -> str:
    if column.default is None:
        return _alter_column(table, column.name, "DROP DEFAULT")
    return _alter_column(table, column.name, f"SET DEFAULT {column.default}")


def _set_nullability_sql(table: str, column: Column) -> str:
    clause = "DROP NOT NULL" if column.nullable else "SET NOT NULL"
    return _alter_column(table, column.name, clause)


class _Differ:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base_tables = {table.name: table for table in base.tables}
        self.target_tables = {table.name: table for table in target.tables}
        self.added = sorted(self.target_tables.keys() - self.base_tables.keys())
        self.dropped = sorted(self.base_tables.keys() - self.target_tables.keys())
        self.kept = sorted(self.base_tables.keys() & self.target_tables.keys())
        # Indexes on dropped tables disappear with the table.
        self.base_indexes = {i.name: i for i in base.indexes if i.table not in self.dropped}
        self.target_indexes = {i.name: i for i in target.indexes}

    def operations(self) -> tuple[Operation, ...]:
        return (
            *self.drop_indexes(),
            *self.drop_constraints(),
            *self.create_tables(),
            *self.add_columns(),
            *self.alter_columns(),
            *self.rebuild_indexes(),
            *self.add_constraints(),
            *self.create_indexes(),
            *self.drop_columns(),
            *self.drop_tables(),
        )

    def _constraint_changes(self, name: str) -> tuple[list[Constraint], list[Constraint]]:
        """Return (removed, added) constraints of a table kept by the migration."""
        base = {c.name: c for c in self.base_tables[name].constraints}
        target = {c.name: c for c in self.target_tables[name].constraints}
        removed = [c for n, c in sorted(base.items()) if target.get(n) != c]
        added = [c for n, c in sorted(target.items()) if base.get(n) != c]
        return removed, added

    def drop_indexes(self) -> list[Operation]:
        return [
            Operation(
                DROP_INDEX,
                index.table,
                name,
                LOCK_WARNING,
                (index.drop_sql(),),
                (index.create_sql(),),
                "dropping an index takes an exclusive lock on the table",
            )
            for name, index in sorted(self.base_indexes.items())
            if name not in self.target_indexes
        ]

    def drop_constraints(self) -> list[Operation]:
        operations = []
        for table in self.dropped:
            for constraint in self.base_tables[table].constraints:
                if constraint.kind == FOREIGN_KEY:
                    operations.append(
                        Operation(
                            DROP_CONSTRAINT,
                            table,
                            constraint.name,
                            DESTRUCTIVE,
                            (_drop_constraint_sql(table, constraint),),
                            None,
                            f"foreign key removed ahead of dropping table {table!r}",
                        )
                    )
        for table in self.kept:
            removed, _ = self._constraint_changes(table)
            operations += [
                Operation(
                    DROP_CONSTRAINT,
                    table,
                    constraint.name,
                    LOCK_WARNING,
                    (_drop_constraint_sql(table, constraint),),
                    (_add_constraint_sql(table, constraint),),
                    "dropping a constraint takes an exclusive lock on the table",
                )
                for constraint in removed
            ]
        return operations

    def create_tables(self) -> list[Operation]:
        return [
            Operation(
                CREATE_TABLE,
                name,
                None,
                SAFE,
                (self.target_tables[name].create_sql(include_foreign_keys=False),),
                (f"DROP TABLE {quote_identifier(name)};",),
                "new table; foreign keys are added once every table exists",
            )
            for name in self.added
        ]

    def add_columns(self) -> list[Operation]:
        operations = []
        for table in self.kept:
            base = self.base_tables[table]
            for column in self.target_tables[table].columns:
                if base.column(column.name) is not None:
                    continue
                needs_backfill = not column.nullable and column.default is None
                operations.append(
                    Operation(
                        ADD_COLUMN,
                        table,
                        column.name,
                        LOCK_WARNING if needs_backfill else SAFE,
                        (_alter_table(table, f"ADD COLUMN {column.definition_sql()}"),),
                        (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                        "NOT NULL column without a default fails on non-empty tables"
                        if needs_backfill
                        else "nullable or defaulted column",
                    )
                )
        return operations

    def alter_columns(self) -> list[Operation]:
        operations = []
        for table in self.kept:
            base = self.base_tables[table]
            for new in self.target_tables[table].columns:
                old = base.column(new.name)
                if old is not None:
                    operations += self._column_changes(table, old, new)
        return operations

    def _column_changes(self, table: str, old: Column, new: Column) -> list[Operation]:
        operations = []
        if old.data_type != new.data_type:
            widening = is_widening(old.data_type, new.data_type)
            operations.append(
                Operation(
                    ALTER_COLUMN_TYPE,
                    table,
                    new.name,
                    LOCK_WARNING if widening else DESTRUCTIVE,
                    (_alter_column(table, new.name, f"TYPE {new.data_type}"),),
                    (_alter_column(table, new.name, f"TYPE {old.data_type}"),) if widening else None,
                    f"{old.data_type} -> {new.data_type} "
                    + ("widens the type but rewrites the table" if widening else "may truncate or reject data"),
                )
            )
        if old.nullable != new.nullable:
            operations.append(
                Operation(
                    ALTER_COLUMN_NULLABILITY,
                    table,
                    new.name,
                    SAFE if new.nullable else LOCK_WARNING,
                    (_set_nullability_sql(table, new),),
                    (_set_nullability_sql(table, old),),
                    "relaxes NOT NULL" if new.nullable else "SET NOT NULL scans the whole table",
                )
            )
        if old.default != new.default:
            operations.append(
                Operation(
                    ALTER_COLUMN_DEFAULT,
                    table,
                    new.name,
                    SAFE,
                    (_set_default_sql(table, new),),
                    (_set_default_sql(table, old),),
                    "default changes only affect future rows",
                )
            )
        return operations

    def rebuild_indexes(self) -> list[Operation]:
        operations = []
        for name, new in sorted(self.target_indexes.items()):
            old = self.base_indexes.get(name)
            if old is None or old == new:
                continue
            operations.append(
                Operation(
                    REBUILD_INDEX,
                    new.table,
                    name,
                    LOCK_WARNING,
                    (old.drop_sql(), new.create_sql()),
                    (new.drop_sql(), old.create_sql()),
                    "index definition changed; rebuilding blocks writes to the table",
                )
            )
        return operations

    def add_constraints(self) -> list[Operation]:
        pending: list[tuple[str, Constraint, bool]] = []
        for table in self.added:
            pending += [
                (table, constraint, True)
                for constraint in self.target_tables[table].constraints
                if constraint.kind == FOREIGN_KEY
            ]
        for table in self.kept:
            _, added = self._constraint_changes(table)
            pending += [(table, constraint, False) for constraint in added]
        pending.sort(key=lambda item: (_CONSTRAINT_ORDER[item[1].kind], item[0], item[1].name))
        return [
            Operation(
                ADD_CONSTRAINT,
                table,
                constraint.name,
                SAFE if new_table else LOCK_WARNING,
                (_add_constraint_sql(table, constraint),),
                (_drop_constraint_sql(table, constraint),),
                "constraint on a new, empty table"
                if new_table
                else "validates existing rows under lock and fails on violations",
            )
            for table, constraint, new_table in pending
        ]

    def create_indexes(self) -> list[Operation]:
        operations = []
        for name, index in sorted(self.target_indexes.items()):
            if name in self.base_indexes:
                continue
            new_table = index.table in self.added
            operations.append(
                Operation(
                    CREATE_INDEX,
                    index.table,
                    name,
                    SAFE if new_table else LOCK_WARNING,
                    (index.create_sql(),),
                    (index.drop_sql(),),
                    "index on a new, empty table"
                    if new_table
                    else "building an index blocks writes to the table",
                )
            )
        return operations

    def drop_columns(self) -> list[Operation]:
        return [
            Operation(
                DROP_COLUMN,
                table,
                column.name,
                DESTRUCTIVE,
                (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                None,
                "column data is lost",
            )
            for table in self.kept
            for column in self.base_tables[table].columns
            if self.target_tables[table].column(column.name) is None
        ]

    def drop_tables(self) -> list[Operation]:
        return [
            Operation(
                DROP_TABLE,
                name,
                None,
                DESTRUCTIVE,
                (f"DROP TABLE {quote_identifier(name)};",),
                None,
                "table data is lost",
            )
            for name in self.dropped
        ]


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[Operation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``."""
    return _Differ(_coerce(base), _coerce(target)).operations()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` with forward and rollback SQL."""
    return MigrationPlan(diff_schemas(base, target))
