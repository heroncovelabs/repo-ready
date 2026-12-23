"""Deterministic schema diff and safe migration/rollback planner (standard library only).

:func:`plan_migration` compares a *base* schema with a *target* schema and
returns a :class:`MigrationPlan`.  Either side may be a :class:`Schema` from
:mod:`repo_ready.sql_schema_model_l23_a02` or DDL text, which is parsed with
:func:`parse_schema`.  Invalid DDL raises :class:`SchemaValidationError`.

Detected changes:

- table adds and drops;
- column adds, drops and type changes (``NULL``/``NOT NULL`` and default
  changes are reported as a column change too);
- index adds, drops and rebuilds (an index whose columns, uniqueness or table
  changed is dropped and recreated).

Each :class:`MigrationOperation` carries a ``risk``:

- ``safe``: no existing data is touched or locked for long
  (table/column add that is nullable, index drop);
- ``lock_warning``: the statement takes a long lock or rewrites data
  (index create, type change, ``NOT NULL`` column add without default);
- ``destructive``: data or structure is lost (table drop, column drop).

``forward_sql`` is the statement applied to move base to target.
``rollback_sql`` is the statement that undoes it, or ``None`` when the undo
would not be lossless (dropping data, changing a type).  Operations are
emitted in a safe order: index drops, column drops, table drops, table adds,
column adds, type changes, index creates.  :attr:`MigrationPlan.rollback`
lists the rollback statements in reverse order for the reversible operations
only, and :attr:`MigrationPlan.rollback_complete` tells whether every operation
could be reversed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    Index,
    Schema,
    Table,
    _quote,
    parse_schema,
)

__all__ = [
    "RISK_LEVELS",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_RISK_ORDER = {level: index for index, level in enumerate(RISK_LEVELS)}

# Phase order used to emit operations: lower phases run first.
_PHASE = {
    "drop_index": 0,
    "drop_column": 1,
    "drop_table": 2,
    "create_table": 3,
    "add_column": 4,
    "alter_type": 5,
    "create_index": 6,
}

SchemaLike = Union[Schema, str]


@dataclass(frozen=True)
class MigrationOperation:
    """One change between base and target.

    ``kind`` is one of the phase names (``create_table``, ``drop_table``,
    ``add_column``, ``drop_column``, ``alter_type``, ``create_index``,
    ``drop_index``).  ``table`` is the table name; ``object`` is the column or
    index name (equal to the table name for table operations).  ``rollback_sql``
    is ``None`` when the change cannot be undone losslessly; ``note`` explains
    why.
    """

    kind: str
    table: str
    object: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    note: str


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered migration: ``operations`` forward, ``rollback`` reverse statements."""

    operations: tuple[MigrationOperation, ...]

    @property
    def forward(self) -> tuple[str, ...]:
        """Forward SQL statements in execution order."""
        return tuple(op.forward_sql for op in self.operations)

    @property
    def rollback(self) -> tuple[str, ...]:
        """Rollback statements for reversible operations, in reverse execution order."""
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql is not None)

    @property
    def rollback_complete(self) -> bool:
        """``True`` when every operation has a lossless rollback statement."""
        return all(op.rollback_sql is not None for op in self.operations)

    @property
    def is_empty(self) -> bool:
        """``True`` when base and target are identical."""
        return not self.operations

    @property
    def max_risk(self) -> str:
        """Most severe risk among operations, or ``safe`` for an empty plan."""
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=lambda risk: _RISK_ORDER[risk])


def _as_schema(value: object, label: str) -> Schema:
    if isinstance(value, Schema):
        return value
    if isinstance(value, str):
        return parse_schema(value)
    raise TypeError(f"{label} must be a Schema or DDL text, got {type(value).__name__}")


def _column_sql(column: Column) -> str:
    parts = [_quote(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    cols = ", ".join(_quote(c) for c in index.columns)
    return f"CREATE {unique}INDEX {_quote(index.name)} ON {_quote(index.table)} ({cols})"


def _drop_index_sql(name: str) -> str:
    return f"DROP INDEX {_quote(name)}"


def _create_table_op(table: Table) -> MigrationOperation:
    return MigrationOperation(
        kind="create_table",
        table=table.name,
        object=table.name,
        risk=SAFE,
        forward_sql=table.to_sql(),
        rollback_sql=f"DROP TABLE {_quote(table.name)}",
        note="new table; rollback drops the empty structure",
    )


def _drop_table_op(table: Table) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_table",
        table=table.name,
        object=table.name,
        risk=DESTRUCTIVE,
        forward_sql=f"DROP TABLE {_quote(table.name)}",
        rollback_sql=None,
        note="table and all its rows are lost; not reversible",
    )


def _add_column_op(table: str, column: Column) -> MigrationOperation:
    if column.nullable or column.default is not None:
        risk = SAFE
        note = "nullable column added; existing rows are unaffected"
    else:
        risk = LOCK_WARNING
        note = "NOT NULL column without default; rewrites or locks the table"
    return MigrationOperation(
        kind="add_column",
        table=table,
        object=column.name,
        risk=risk,
        forward_sql=f"ALTER TABLE {_quote(table)} ADD COLUMN {_column_sql(column)}",
        rollback_sql=f"ALTER TABLE {_quote(table)} DROP COLUMN {_quote(column.name)}",
        note=note,
    )


def _drop_column_op(table: str, column: Column) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_column",
        table=table,
        object=column.name,
        risk=DESTRUCTIVE,
        forward_sql=f"ALTER TABLE {_quote(table)} DROP COLUMN {_quote(column.name)}",
        rollback_sql=None,
        note="column data is lost; re-adding it cannot restore the values",
    )


def _alter_type_op(table: str, old: Column, new: Column) -> MigrationOperation:
    return MigrationOperation(
        kind="alter_type",
        table=table,
        object=new.name,
        risk=LOCK_WARNING,
        forward_sql=f"ALTER TABLE {_quote(table)} ALTER COLUMN {_quote(new.name)} TYPE {new.type}",
        rollback_sql=None,
        note=f"type change {old.type} -> {new.type} may rewrite or truncate values; not reversible",
    )


def _create_index_op(index: Index) -> MigrationOperation:
    return MigrationOperation(
        kind="create_index",
        table=index.table,
        object=index.name,
        risk=LOCK_WARNING,
        forward_sql=_index_sql(index),
        rollback_sql=_drop_index_sql(index.name),
        note="index build locks writes on the table while it runs",
    )


def _drop_index_op(index: Index) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_index",
        table=index.table,
        object=index.name,
        risk=SAFE,
        forward_sql=_drop_index_sql(index.name),
        rollback_sql=_index_sql(index),
        note="index removed; rollback recreates it from the base definition",
    )


def diff_schemas(base: Schema, target: Schema) -> list[MigrationOperation]:
    """Return the operations that turn ``base`` into ``target``, in safe execution order."""
    base_tables = {t.name: t for t in base.tables}
    target_tables = {t.name: t for t in target.tables}
    base_indexes = {i.name: i for i in base.indexes}
    target_indexes = {i.name: i for i in target.indexes}

    drop_indexes: list[MigrationOperation] = []
    create_indexes: list[MigrationOperation] = []
    for name in sorted(base_indexes):
        old = base_indexes[name]
        new = target_indexes.get(name)
        if new is None or new != old:
            drop_indexes.append(_drop_index_op(old))
    for name in sorted(target_indexes):
        new = target_indexes[name]
        old = base_indexes.get(name)
        if old is None or old != new:
            create_indexes.append(_create_index_op(new))

    drop_columns: list[MigrationOperation] = []
    add_columns: list[MigrationOperation] = []
    alter_types: list[MigrationOperation] = []
    drop_tables: list[MigrationOperation] = []
    create_tables: list[MigrationOperation] = []

    for name in sorted(base_tables):
        if name not in target_tables:
            drop_tables.append(_drop_table_op(base_tables[name]))
    for name in sorted(target_tables):
        if name not in base_tables:
            create_tables.append(_create_table_op(target_tables[name]))
            continue
        old_table = base_tables[name]
        new_table = target_tables[name]
        for column in old_table.columns:
            if new_table.column(column.name) is None:
                drop_columns.append(_drop_column_op(name, column))
        for column in new_table.columns:
            old_column = old_table.column(column.name)
            if old_column is None:
                add_columns.append(_add_column_op(name, column))
            elif old_column != column:
                alter_types.append(_alter_type_op(name, old_column, column))

    operations = drop_indexes + drop_columns + drop_tables + create_tables + add_columns + alter_types + create_indexes
    return sorted(operations, key=lambda op: _PHASE[_phase_of(op)])


def _phase_of(op: MigrationOperation) -> str:
    return op.kind


def plan_migration(base: SchemaLike, target: SchemaLike) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``.

    Both arguments may be :class:`Schema` objects or DDL text.  Raises
    :class:`TypeError` for other types and :class:`SchemaValidationError` for
    invalid DDL.  Identical schemas yield an empty plan.
    """
    base_schema = _as_schema(base, "base")
    target_schema = _as_schema(target, "target")
    return MigrationPlan(operations=tuple(diff_schemas(base_schema, target_schema)))
