"""Diff two SQL schemas and plan an ordered, risk-classified migration.

Pure standard library.  :func:`plan_migration` compares a base and a target
schema (DDL text or :class:`~repo_ready.sql_schema_model_l23_d02.Schema`)
and returns a :class:`MigrationPlan` of :class:`MigrationOperation` values.
Both schemas are validated first, so invalid DDL raises ``DdlParseError`` or
``SchemaValidationError`` before anything is planned.

Tables, columns, indexes and constraints are matched by name; a rename is a
drop plus an add.  Every operation has a risk level from
:data:`RISK_LEVELS`:

``safe``
    No data loss and no long lock: creating tables, adding nullable or
    defaulted columns, dropping indexes and constraints, changing defaults.
``lock_warning``
    No data loss, but the statement may scan or rewrite a populated table
    while holding a lock, or fail on existing rows: building indexes, adding
    constraints, ``SET NOT NULL``, widening a column type, adding a
    ``NOT NULL`` column without a default.  Indexes and constraints on a
    table created by the same plan are ``safe``.
``destructive``
    Data is lost: dropping tables or columns, and type changes that are not
    a known widening (such as ``VARCHAR(255)`` to ``VARCHAR(50)``).

Each operation carries its forward SQL and, when it loses no data, the SQL
that undoes it; destructive operations have ``rollback_sql`` ``None``.

Operations run in :data:`OPERATION_KINDS` order so that every statement's
dependencies exist: obsolete constraints and indexes are dropped first
(foreign keys before the keys they reference), then tables and columns are
created and altered, indexes and constraints built (foreign keys last), and
finally columns and tables are dropped, so the destructive steps come last.
Ties are broken by constraint kind, table name and object name, so the plan
depends only on the two schemas.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_ddl,
    quote_identifier,
)

__all__ = [
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "MigrationOperation",
    "MigrationPlan",
    "plan_migration",
]

#: Risk levels, from least to most dangerous.
RISK_LEVELS = ("safe", "lock_warning", "destructive")

#: Operation kinds, in the order their statements run.
OPERATION_KINDS = (
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column_type",
    "alter_column_default",
    "alter_column_nullability",
    "rebuild_index",
    "create_index",
    "rebuild_constraint",
    "add_constraint",
    "drop_column",
    "drop_table",
)
_KIND_ORDER = {kind: index for index, kind in enumerate(OPERATION_KINDS)}

# Constraints are added keys first and foreign keys last; drops run reversed.
_CONSTRAINT_ADD_ORDER = {"primary_key": 0, "unique": 1, "check": 2, "foreign_key": 3}

_INTEGER_RANKS = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_TYPE_RE = re.compile(r"([A-Z][A-Z ]*?)(?:\((\d+)(?:,(\d+))?\))?")


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change with its forward and (if lossless) rollback SQL.

    ``name`` is the column, index or constraint name, ``None`` for table
    operations.  ``rollback_sql`` is ``None`` when the change loses data.
    """

    kind: str
    table: str
    name: str | None
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    detail: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered operations turning a base schema into a target schema."""

    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(statement for operation in self.operations for statement in operation.forward_sql)

    @property
    def is_reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Statements undoing the whole plan, or ``None`` if any step loses data."""
        if not self.is_reversible:
            return None
        return tuple(
            statement for operation in reversed(self.operations) for statement in operation.rollback_sql or ()
        )

    @property
    def risk(self) -> str:
        """The highest risk level of any operation; ``safe`` for an empty plan."""
        return max((operation.risk for operation in self.operations), key=RISK_LEVELS.index, default="safe")

    def to_dict(self) -> dict:
        return {
            "risk": self.risk,
            "is_reversible": self.is_reversible,
            "operations": [asdict(operation) for operation in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
        }


# An operation paired with the constraint-kind rank used to order it.
_Ranked = tuple[int, MigrationOperation]


def _alter_table(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {clause};"


def _alter_column(table: str, column: str, clause: str) -> str:
    return _alter_table(table, f"ALTER COLUMN {quote_identifier(column)} {clause}")


def _add_constraint(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"ADD {constraint.to_sql()}")


def _drop_constraint(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}")


def _create_index(index: Index) -> str:
    return f"{index.to_sql()};"


def _drop_index(index: Index) -> str:
    return f"DROP INDEX {quote_identifier(index.name)};"


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.fullmatch(data_type)
    if match is None:
        return None
    return match.group(1), tuple(int(arg) for arg in match.group(2, 3) if arg is not None)


def _is_widening(old_type: str, new_type: str) -> bool:
    """Whether every value of ``old_type`` converts to ``new_type`` unchanged."""
    old, new = _split_type(old_type), _split_type(new_type)
    if old is None or new is None:
        return False
    (old_base, old_args), (new_base, new_args) = old, new
    if old_base in _INTEGER_RANKS and new_base in _INTEGER_RANKS:
        return _INTEGER_RANKS[new_base] >= _INTEGER_RANKS[old_base]
    if (old_base, new_base) == ("REAL", "DOUBLE PRECISION"):
        return True
    if old_base in ("VARCHAR", "TEXT") and new_base in ("VARCHAR", "TEXT"):
        if new_base == "TEXT" or not new_args:
            return True
        return old_base == "VARCHAR" and bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_scale, new_scale = (old_args + (0,))[1], (new_args + (0,))[1]
        return new_scale >= old_scale and new_args[0] - new_scale >= old_args[0] - old_scale
    return False


def _foreign_keys(table: Table) -> list[Constraint]:
    return [constraint for constraint in table.constraints if constraint.kind == "foreign_key"]


def _create_table_operations(table: Table) -> list[_Ranked]:
    name = table.name
    # Foreign keys are added after every table exists, so creation order (and
    # reference cycles) never matter.
    inline = replace(table, constraints=tuple(c for c in table.constraints if c.kind != "foreign_key"))
    operations = [
        (
            0,
            MigrationOperation(
                "create_table",
                name,
                None,
                "safe",
                (f"{inline.to_sql()};",),
                (f"DROP TABLE {quote_identifier(name)};",),
                f"create table {name}",
            ),
        )
    ]
    operations += [
        (
            _CONSTRAINT_ADD_ORDER["foreign_key"],
            MigrationOperation(
                "add_constraint",
                name,
                fk.name,
                "safe",
                (_add_constraint(name, fk),),
                (_drop_constraint(name, fk),),
                f"add foreign key {fk.name} on new table {name}",
            ),
        )
        for fk in _foreign_keys(table)
    ]
    return operations


def _drop_table_operations(table: Table, dropped: set[str]) -> list[_Ranked]:
    name = table.name
    # Foreign keys between tables dropped together are released first so the
    # DROP TABLE statements can run in any order.
    operations = [
        (
            0,
            MigrationOperation(
                "drop_constraint",
                name,
                fk.name,
                "safe",
                (_drop_constraint(name, fk),),
                (_add_constraint(name, fk),),
                f"release foreign key {fk.name} to dropped table {fk.ref_table}",
            ),
        )
        for fk in _foreign_keys(table)
        if fk.ref_table in dropped and fk.ref_table != name
    ]
    operations.append(
        (
            0,
            MigrationOperation(
                "drop_table",
                name,
                None,
                "destructive",
                (f"DROP TABLE {quote_identifier(name)};",),
                None,
                f"drop table {name} and all of its rows",
            ),
        )
    )
    return operations


def _column_operations(old_table: Table, new_table: Table) -> list[_Ranked]:
    table = new_table.name
    operations: list[MigrationOperation] = []
    for column in new_table.columns:
        if old_table.column(column.name) is None:
            blocking = not column.nullable and column.default is None
            operations.append(
                MigrationOperation(
                    "add_column",
                    table,
                    column.name,
                    "lock_warning" if blocking else "safe",
                    (_alter_table(table, f"ADD COLUMN {column.to_sql()}"),),
                    (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                    f"add NOT NULL column {table}.{column.name} without a default; fails if the table has rows"
                    if blocking
                    else f"add column {table}.{column.name}",
                )
            )
    for column in old_table.columns:
        if new_table.column(column.name) is None:
            operations.append(
                MigrationOperation(
                    "drop_column",
                    table,
                    column.name,
                    "destructive",
                    (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                    None,
                    f"drop column {table}.{column.name} and its data",
                )
            )
    for old in old_table.columns:
        new = new_table.column(old.name)
        if new is not None:
            operations.extend(_alter_column_operations(table, old, new))
    return [(0, operation) for operation in operations]


def _alter_column_operations(table: str, old: Column, new: Column) -> list[MigrationOperation]:
    operations = []
    subject = f"{table}.{new.name}"
    if old.data_type != new.data_type:
        widening = _is_widening(old.data_type, new.data_type)
        operations.append(
            MigrationOperation(
                "alter_column_type",
                table,
                new.name,
                "lock_warning" if widening else "destructive",
                (_alter_column(table, new.name, f"TYPE {new.data_type}"),),
                (_alter_column(table, new.name, f"TYPE {old.data_type}"),) if widening else None,
                f"widen {subject} from {old.data_type} to {new.data_type}; rewrites the table"
                if widening
                else f"change {subject} from {old.data_type} to {new.data_type}; values may be truncated or rejected",
            )
        )
    if old.default != new.default:

        def set_default(default: str | None) -> str:
            clause = "DROP DEFAULT" if default is None else f"SET DEFAULT {default}"
            return _alter_column(table, new.name, clause)

        operations.append(
            MigrationOperation(
                "alter_column_default",
                table,
                new.name,
                "safe",
                (set_default(new.default),),
                (set_default(old.default),),
                f"change default of {subject}",
            )
        )
    if old.nullable != new.nullable:
        operations.append(
            MigrationOperation(
                "alter_column_nullability",
                table,
                new.name,
                "safe" if new.nullable else "lock_warning",
                (_alter_column(table, new.name, "DROP NOT NULL" if new.nullable else "SET NOT NULL"),),
                (_alter_column(table, new.name, "SET NOT NULL" if new.nullable else "DROP NOT NULL"),),
                f"allow NULL in {subject}"
                if new.nullable
                else f"require NOT NULL in {subject}; scans the table and fails if NULLs exist",
            )
        )
    return operations


def _constraint_operations(old_table: Table, new_table: Table) -> list[_Ranked]:
    table = new_table.name
    old = {constraint.name: constraint for constraint in old_table.constraints}
    new = {constraint.name: constraint for constraint in new_table.constraints}
    operations: list[_Ranked] = []
    for name in old.keys() - new.keys():
        constraint = old[name]
        operations.append(
            (
                -_CONSTRAINT_ADD_ORDER[constraint.kind],
                MigrationOperation(
                    "drop_constraint",
                    table,
                    name,
                    "safe",
                    (_drop_constraint(table, constraint),),
                    (_add_constraint(table, constraint),),
                    f"drop constraint {name} on {table}",
                ),
            )
        )
    for name in new.keys() - old.keys():
        constraint = new[name]
        operations.append(
            (
                _CONSTRAINT_ADD_ORDER[constraint.kind],
                MigrationOperation(
                    "add_constraint",
                    table,
                    name,
                    "lock_warning",
                    (_add_constraint(table, constraint),),
                    (_drop_constraint(table, constraint),),
                    f"add constraint {name} on {table}; validates existing rows under lock",
                ),
            )
        )
    for name in old.keys() & new.keys():
        before, after = old[name], new[name]
        if before != after:
            operations.append(
                (
                    _CONSTRAINT_ADD_ORDER[after.kind],
                    MigrationOperation(
                        "rebuild_constraint",
                        table,
                        name,
                        "lock_warning",
                        (_drop_constraint(table, before), _add_constraint(table, after)),
                        (_drop_constraint(table, after), _add_constraint(table, before)),
                        f"redefine constraint {name} on {table}; validates existing rows under lock",
                    ),
                )
            )
    return operations


def _index_operations(base: Schema, target: Schema, created: set[str], dropped: set[str]) -> list[_Ranked]:
    old = {index.name: index for index in base.indexes}
    new = {index.name: index for index in target.indexes}
    operations: list[MigrationOperation] = []
    for name in old.keys() - new.keys():
        index = old[name]
        if index.table not in dropped:
            operations.append(
                MigrationOperation(
                    "drop_index",
                    index.table,
                    name,
                    "safe",
                    (_drop_index(index),),
                    (_create_index(index),),
                    f"drop index {name} on {index.table}",
                )
            )
    for name in new.keys() - old.keys():
        index = new[name]
        on_new_table = index.table in created
        operations.append(
            MigrationOperation(
                "create_index",
                index.table,
                name,
                "safe" if on_new_table else "lock_warning",
                (_create_index(index),),
                (_drop_index(index),),
                f"create index {name} on new table {index.table}"
                if on_new_table
                else f"build index {name} on {index.table}; blocks writes while it builds",
            )
        )
    for name in old.keys() & new.keys():
        before, after = old[name], new[name]
        if before != after:
            operations.append(
                MigrationOperation(
                    "rebuild_index",
                    after.table,
                    name,
                    "lock_warning",
                    (_drop_index(before), _create_index(after)),
                    (_drop_index(after), _create_index(before)),
                    f"rebuild index {name} on {after.table}; blocks writes while it builds",
                )
            )
    return [(0, operation) for operation in operations]


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` (DDL text or schemas)."""
    base_schema = parse_ddl(base) if isinstance(base, str) else base
    target_schema = parse_ddl(target) if isinstance(target, str) else target
    base_names = {table.name for table in base_schema.tables}
    target_names = {table.name for table in target_schema.tables}
    created, dropped = target_names - base_names, base_names - target_names

    ranked: list[_Ranked] = []
    for table in target_schema.tables:
        if table.name in created:
            ranked += _create_table_operations(table)
    for table in base_schema.tables:
        if table.name in dropped:
            ranked += _drop_table_operations(table, dropped)
        else:
            new_table = target_schema.table(table.name)
            ranked += _column_operations(table, new_table)
            ranked += _constraint_operations(table, new_table)
    ranked += _index_operations(base_schema, target_schema, created, dropped)

    ranked.sort(key=lambda item: (_KIND_ORDER[item[1].kind], item[0], item[1].table, item[1].name or ""))
    return MigrationPlan(tuple(operation for _, operation in ranked))
