"""Deterministic schema diff and safe migration/rollback planner.

``plan_migration(base, target)`` accepts two schemas (DDL strings or
:class:`~repo_ready.sql_schema_model_l23_d02.SchemaModel` objects), compares
them and returns a :class:`MigrationPlan`:

- table adds and drops;
- column adds, drops and type changes;
- index adds, drops and rebuilds (an index whose definition changed is dropped
  and recreated).

Each :class:`Operation` carries a risk level:

- ``safe``: no existing data is rewritten or removed;
- ``lock_warning``: the statement may rewrite a table or take a long lock
  (type changes, columns added as NOT NULL without a default, unique indexes);
- ``destructive``: existing data is removed (drops).

Forward SQL is ordered so that referenced tables are created before their
referrers, columns and indexes are changed before tables are dropped.
``rollback_sql`` contains the inverse statements in reverse order, but only for
operations whose inverse is lossless; a drop has no rollback because the data
cannot be restored, so ``reversible`` is ``False`` whenever such an operation
is present and ``irreversible`` names them.

Inputs that fail schema validation raise
:class:`~repo_ready.sql_schema_model_l23_d02.SchemaValidationError`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Index,
    SchemaModel,
    SchemaValidationError,
    Table,
    parse_schema,
)

__all__ = [
    "MigrationPlan",
    "Operation",
    "RISK_LEVELS",
    "SchemaValidationError",
    "plan_migration",
    "diff_schemas",
]

RISK_LEVELS = ("safe", "lock_warning", "destructive")
_RISK_RANK = {level: rank for rank, level in enumerate(RISK_LEVELS)}

SchemaInput = Union[str, SchemaModel]


@dataclass(frozen=True)
class Operation:
    """One schema change with its risk and SQL.

    ``rollback_sql`` is ``None`` when the inverse cannot restore the original
    state losslessly (for example after a column or table drop).
    """

    kind: str
    table: str
    subject: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    detail: str = ""


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered forward plan plus its rollback script.

    ``operations`` is in forward order.  ``rollback_sql`` holds the inverses of
    the reversible operations in reverse order.  ``irreversible`` lists the
    descriptions of operations that have no lossless inverse.
    """

    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward_sql for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        return tuple(
            op.rollback_sql for op in reversed(self.operations) if op.rollback_sql is not None
        )

    @property
    def irreversible(self) -> tuple[str, ...]:
        # Table-level operations use the bare table name as their subject.
        return tuple(
            f"{op.kind} {op.subject}" if op.subject == op.table else f"{op.kind} {op.table}.{op.subject}"
            for op in self.operations
            if op.rollback_sql is None
        )

    @property
    def reversible(self) -> bool:
        return not self.irreversible

    @property
    def max_risk(self) -> str:
        """Highest risk among operations, ``safe`` for an empty plan."""
        if not self.operations:
            return "safe"
        return max((op.risk for op in self.operations), key=_RISK_RANK.__getitem__)

    @property
    def is_empty(self) -> bool:
        return not self.operations


def _as_model(schema: SchemaInput) -> SchemaModel:
    if isinstance(schema, SchemaModel):
        return schema
    if isinstance(schema, str):
        return parse_schema(schema)
    raise TypeError("schema must be DDL text or a SchemaModel")


def _column_def(col: Column) -> str:
    parts = [col.name, col.type]
    if not col.nullable:
        parts.append("NOT NULL")
    if col.default is not None:
        parts.append(f"DEFAULT {col.default}")
    return " ".join(parts)


def _create_table_sql(table: Table) -> str:
    items = [_column_def(col) for col in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY ({', '.join(table.primary_key)})")
    for fk in table.foreign_keys:
        items.append(
            f"FOREIGN KEY ({', '.join(fk.columns)}) "
            f"REFERENCES {fk.ref_table} ({', '.join(fk.ref_columns)})"
        )
    return f"CREATE TABLE {table.name} ({', '.join(items)})"


def _index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {index.name} ON {index.table} ({', '.join(index.columns)})"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {index.name}"


def _index_risk(index: Index) -> str:
    # A unique index must scan the whole table to validate existing rows.
    return "lock_warning" if index.unique else "safe"


def _table_fk_order(tables: list[Table]) -> list[Table]:
    """Order ``tables`` so referenced tables come before their referrers.

    Self-references are ignored; the input order breaks remaining ties.
    """
    pending = {tbl.name: tbl for tbl in tables}
    ordered: list[Table] = []
    while pending:
        ready = [
            tbl
            for tbl in pending.values()
            if all(
                fk.ref_table == tbl.name or fk.ref_table not in pending
                for fk in tbl.foreign_keys
            )
        ]
        if not ready:  # cannot happen after validation; fail closed anyway
            raise SchemaValidationError("cyclic foreign keys between added tables")
        ready.sort(key=lambda tbl: tbl.name)
        for tbl in ready:
            ordered.append(tbl)
            del pending[tbl.name]
    return ordered


def diff_schemas(base: SchemaInput, target: SchemaInput) -> MigrationPlan:
    """Return the ordered migration that turns ``base`` into ``target``.

    Forward order: drop changed or removed indexes, create new tables (referenced
    tables first), add columns, alter column types, drop columns, create new or
    rebuilt indexes, drop removed tables.  Raises
    :class:`SchemaValidationError` if either schema is invalid and
    ``TypeError`` for unsupported input types.
    """
    old = _as_model(base)
    new = _as_model(target)
    old_tables = {tbl.name: tbl for tbl in old.tables}
    new_tables = {tbl.name: tbl for tbl in new.tables}

    drop_indexes: list[Operation] = []
    create_tables: list[Operation] = []
    add_columns: list[Operation] = []
    alter_types: list[Operation] = []
    drop_columns: list[Operation] = []
    create_indexes: list[Operation] = []
    drop_tables: list[Operation] = []

    added = [tbl for tbl in new.tables if tbl.name not in old_tables]
    for tbl in _table_fk_order(added):
        create_tables.append(
            Operation(
                kind="create_table",
                table=tbl.name,
                subject=tbl.name,
                risk="safe",
                forward_sql=_create_table_sql(tbl),
                rollback_sql=f"DROP TABLE {tbl.name}",
            )
        )
        for index in tbl.indexes:
            create_indexes.append(_create_index_op(index))

    for tbl in new.tables:
        old_tbl = old_tables.get(tbl.name)
        if old_tbl is None:
            continue
        _diff_table(
            old_tbl,
            tbl,
            drop_indexes,
            add_columns,
            alter_types,
            drop_columns,
            create_indexes,
        )

    for tbl in old.tables:
        if tbl.name not in new_tables:
            for index in tbl.indexes:
                drop_indexes.append(_drop_index_op(index))
            drop_tables.append(
                Operation(
                    kind="drop_table",
                    table=tbl.name,
                    subject=tbl.name,
                    risk="destructive",
                    forward_sql=f"DROP TABLE {tbl.name}",
                    rollback_sql=None,
                    detail="all rows are lost",
                )
            )

    ordered = (
        drop_indexes
        + create_tables
        + add_columns
        + alter_types
        + drop_columns
        + create_indexes
        + drop_tables
    )
    return MigrationPlan(operations=tuple(ordered))


def _create_index_op(index: Index) -> Operation:
    return Operation(
        kind="create_index",
        table=index.table,
        subject=index.name,
        risk=_index_risk(index),
        forward_sql=_index_sql(index),
        rollback_sql=_drop_index_sql(index),
    )


def _drop_index_op(index: Index) -> Operation:
    return Operation(
        kind="drop_index",
        table=index.table,
        subject=index.name,
        risk="safe",
        forward_sql=_drop_index_sql(index),
        rollback_sql=_index_sql(index),
    )


def _diff_table(
    old_tbl: Table,
    new_tbl: Table,
    drop_indexes: list[Operation],
    add_columns: list[Operation],
    alter_types: list[Operation],
    drop_columns: list[Operation],
    create_indexes: list[Operation],
) -> None:
    name = new_tbl.name
    for col in new_tbl.columns:
        old_col = old_tbl.column(col.name)
        if old_col is None:
            # NOT NULL without a default cannot be satisfied by existing rows.
            risky = not col.nullable and col.default is None
            add_columns.append(
                Operation(
                    kind="add_column",
                    table=name,
                    subject=col.name,
                    risk="lock_warning" if risky else "safe",
                    forward_sql=f"ALTER TABLE {name} ADD COLUMN {_column_def(col)}",
                    rollback_sql=f"ALTER TABLE {name} DROP COLUMN {col.name}",
                )
            )
        elif old_col.type != col.type:
            alter_types.append(
                Operation(
                    kind="alter_type",
                    table=name,
                    subject=col.name,
                    risk="lock_warning",
                    forward_sql=(
                        f"ALTER TABLE {name} ALTER COLUMN {col.name} TYPE {col.type}"
                    ),
                    rollback_sql=(
                        f"ALTER TABLE {name} ALTER COLUMN {col.name} TYPE {old_col.type}"
                    ),
                    detail=f"{old_col.type} -> {col.type}",
                )
            )
    for col in old_tbl.columns:
        if new_tbl.column(col.name) is None:
            drop_columns.append(
                Operation(
                    kind="drop_column",
                    table=name,
                    subject=col.name,
                    risk="destructive",
                    forward_sql=f"ALTER TABLE {name} DROP COLUMN {col.name}",
                    rollback_sql=None,
                    detail="column data is lost",
                )
            )

    old_indexes = {idx.name: idx for idx in old_tbl.indexes}
    new_indexes = {idx.name: idx for idx in new_tbl.indexes}
    for idx_name in sorted(old_indexes):
        old_idx = old_indexes[idx_name]
        new_idx = new_indexes.get(idx_name)
        if new_idx is None:
            drop_indexes.append(_drop_index_op(old_idx))
        elif new_idx != old_idx:
            # Definition changed: rebuild by dropping now and recreating later.
            drop_indexes.append(_drop_index_op(old_idx))
            create_indexes.append(_create_index_op(new_idx))
    for idx_name in sorted(new_indexes):
        if idx_name not in old_indexes:
            create_indexes.append(_create_index_op(new_indexes[idx_name]))
