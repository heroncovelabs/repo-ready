"""Deterministic schema diff and safe migration/rollback planner.

:func:`plan_migration` takes a base and a target schema (DDL text or
:class:`~repo_ready.sql_schema_model_l23_b02.Schema`) and returns a
:class:`MigrationPlan` with:

- ``operations``: every change, ordered by phase and then by object name;
- ``forward_sql``: the ordered forward statements;
- ``rollback_sql``: the reverse-ordered statements that undo the changes which
  are lossless to undo;
- ``reversible``: true only when every operation has a lossless rollback;
- ``risk``: the highest risk of any operation (``"safe"`` for an empty plan).

Detected changes: table adds and drops, column adds, drops and type changes,
and index adds, drops and rebuilds (an index whose table, columns or uniqueness
changed is dropped and re-created).

Risk levels (:data:`RISKS`):

- ``safe``: metadata-only or additive change with no data loss;
- ``lock_warning``: takes a long lock or rewrites data (index build, type
  change, ``NOT NULL`` column added without a default);
- ``destructive``: discards data or structure, so it has no rollback.

Rollback is generated only when it restores the prior state losslessly:
``CREATE TABLE`` is undone by ``DROP TABLE``, ``ADD COLUMN`` by ``DROP COLUMN``,
and index operations by their inverse.  Dropped tables and columns and type
changes have no rollback.

Validation errors from parsing (duplicates, invalid foreign keys) propagate
unchanged as :class:`~repo_ready.sql_schema_model_l23_b02.SchemaError`
subclasses; nothing is planned for an invalid input.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from repo_ready.sql_schema_model_l23_b02 import Index, Schema, Table, parse_schema

__all__ = ["RISKS", "MigrationPlan", "Operation", "diff_schemas", "plan_migration"]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

# Risk levels from least to most severe.
RISKS = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_ORDER = {risk: index for index, risk in enumerate(RISKS)}

# Phases in forward execution order; operations are emitted phase by phase.
_PHASES = (
    "drop_index",
    "create_table",
    "add_column",
    "alter_column_type",
    "drop_column",
    "add_index",
    "drop_table",
)


@dataclass(frozen=True)
class Operation:
    """One schema change.

    ``target`` names the object: a table, ``table.column`` or an index name.
    ``rollback_sql`` is ``None`` when the change cannot be undone losslessly.
    """

    kind: str
    target: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    reversible: bool
    risk: str

    def to_dict(self) -> dict:
        return asdict(self)


def _column_sql(table: Table, name: str) -> str:
    col = table.column(name)
    text = f"{col.name} {col.type}"
    if not col.nullable:
        text += " NOT NULL"
    if col.default is not None:
        text += f" DEFAULT {col.default}"
    return text


def _create_table_sql(table: Table) -> str:
    lines = [_column_sql(table, c.name) for c in table.columns]
    if table.primary_key:
        lines.append(f"PRIMARY KEY ({', '.join(table.primary_key)})")
    for fk in table.foreign_keys:
        lines.append(
            f"FOREIGN KEY ({', '.join(fk.columns)}) REFERENCES {fk.ref_table} ({', '.join(fk.ref_columns)})"
        )
    body = ",\n    ".join(lines)
    return f"CREATE TABLE {table.name} (\n    {body}\n)"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {index.name} ON {index.table} ({', '.join(index.columns)})"


def _op(kind, target, risk, forward, rollback, reason) -> Operation:
    return Operation(kind, target, risk, forward, rollback, reason)


def _table_ops(base: Schema, target: Schema, phase: str) -> list[Operation]:
    """Return the table-level operations for ``phase`` (create_table or drop_table)."""
    ops: list[Operation] = []
    if phase == "create_table":
        for name in sorted(set(target.tables) - set(base.tables)):
            table = target.tables[name]
            ops.append(
                _op(
                    "create_table",
                    name,
                    SAFE,
                    _create_table_sql(table),
                    f"DROP TABLE {name}",
                    "new table; undo by dropping it",
                )
            )
    else:
        for name in sorted(set(base.tables) - set(target.tables)):
            ops.append(
                _op(
                    "drop_table",
                    name,
                    DESTRUCTIVE,
                    f"DROP TABLE {name}",
                    None,
                    "table and all its rows are dropped; no lossless rollback",
                )
            )
    return ops


def _column_ops(base: Schema, target: Schema, phase: str) -> list[Operation]:
    """Return column operations for ``phase`` on tables present in both schemas."""
    ops: list[Operation] = []
    for name in sorted(set(base.tables) & set(target.tables)):
        old, new = base.tables[name], target.tables[name]
        if phase == "add_column":
            for col in new.columns:
                if old.column(col.name) is None:
                    risk = SAFE if (col.nullable or col.default is not None) else LOCK_WARNING
                    reason = "nullable or defaulted column added" if risk == SAFE else (
                        "NOT NULL column without default fails on existing rows and locks the table"
                    )
                    ops.append(
                        _op(
                            "add_column",
                            f"{name}.{col.name}",
                            risk,
                            f"ALTER TABLE {name} ADD COLUMN {_column_sql(new, col.name)}",
                            f"ALTER TABLE {name} DROP COLUMN {col.name}",
                            reason,
                        )
                    )
        elif phase == "alter_column_type":
            for col in new.columns:
                prev = old.column(col.name)
                if prev is not None and prev.type != col.type:
                    ops.append(
                        _op(
                            "alter_column_type",
                            f"{name}.{col.name}",
                            LOCK_WARNING,
                            f"ALTER TABLE {name} ALTER COLUMN {col.name} TYPE {col.type}",
                            None,
                            f"type {prev.type} to {col.type} rewrites the column and may be lossy",
                        )
                    )
        else:  # drop_column
            for col in old.columns:
                if new.column(col.name) is None:
                    ops.append(
                        _op(
                            "drop_column",
                            f"{name}.{col.name}",
                            DESTRUCTIVE,
                            f"ALTER TABLE {name} DROP COLUMN {col.name}",
                            None,
                            "column data is discarded; no lossless rollback",
                        )
                    )
    return ops


def _index_key(index: Index) -> tuple:
    return (index.table, index.columns, index.unique)


def _index_ops(base: Schema, target: Schema, phase: str) -> list[Operation]:
    """Return index operations: ``drop_index`` or ``add_index`` phase.

    Indexes on tables that are dropped are removed implicitly with the table
    and produce no operation.  A changed index is rebuilt: dropped in the
    first phase and created in the second.
    """
    ops: list[Operation] = []
    kept_tables = set(base.tables) & set(target.tables)
    new_tables = set(target.tables) - set(base.tables)
    if phase == "drop_index":
        for name in sorted(base.indexes):
            old = base.indexes[name]
            if old.table not in kept_tables and old.table not in new_tables:
                continue
            new = target.indexes.get(name)
            if new is None:
                if old.table in kept_tables:
                    ops.append(
                        _op(
                            "drop_index",
                            name,
                            SAFE,
                            f"DROP INDEX {name}",
                            _create_index_sql(old),
                            "index removed",
                        )
                    )
            elif _index_key(new) != _index_key(old):
                ops.append(
                    _op(
                        "rebuild_index",
                        name,
                        SAFE,
                        f"DROP INDEX {name}",
                        _create_index_sql(old),
                        "index definition changed; dropped before rebuild",
                    )
                )
    else:
        for name in sorted(target.indexes):
            new = target.indexes[name]
            if new.table in new_tables:
                ops.append(
                    _op(
                        "add_index",
                        name,
                        LOCK_WARNING,
                        _create_index_sql(new),
                        f"DROP INDEX {name}",
                        "index on new table",
                    )
                )
                continue
            old = base.indexes.get(name)
            if old is None:
                if new.table in kept_tables:
                    ops.append(
                        _op(
                            "add_index",
                            name,
                            LOCK_WARNING,
                            _create_index_sql(new),
                            f"DROP INDEX {name}",
                            "index build locks writes on the table",
                        )
                    )
            elif _index_key(new) != _index_key(old):
                ops.append(
                    _op(
                        "rebuild_index",
                        name,
                        LOCK_WARNING,
                        _create_index_sql(new),
                        f"DROP INDEX {name}",
                        "index rebuilt with new definition; build locks writes",
                    )
                )
    return ops


def _coerce(value: object) -> Schema:
    if isinstance(value, Schema):
        return value
    if isinstance(value, str):
        return parse_schema(value)
    raise TypeError("schema must be a DDL string or a Schema")


def diff_schemas(base: object, target: object) -> tuple[Operation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``.

    Raises:
        TypeError: When either argument is neither a string nor a ``Schema``.
        SchemaError: When a string argument is invalid.
    """
    base_schema = _coerce(base)
    target_schema = _coerce(target)
    ops: list[Operation] = []
    builders = {
        "drop_index": lambda: _index_ops(base_schema, target_schema, "drop_index"),
        "create_table": lambda: _table_ops(base_schema, target_schema, "create_table"),
        "add_column": lambda: _column_ops(base_schema, target_schema, "add_column"),
        "alter_column_type": lambda: _column_ops(base_schema, target_schema, "alter_column_type"),
        "drop_column": lambda: _column_ops(base_schema, target_schema, "drop_column"),
        "add_index": lambda: _index_ops(base_schema, target_schema, "add_index"),
        "drop_table": lambda: _table_ops(base_schema, target_schema, "drop_table"),
    }
    for phase in _PHASES:
        ops.extend(builders[phase]())
    return tuple(ops)


def plan_migration(base: object, target: object) -> MigrationPlan:
    """Plan the forward and rollback SQL that migrate ``base`` to ``target``.

    Raises:
        TypeError: When either argument is neither a string nor a ``Schema``.
        SchemaError: When a string argument is invalid.
    """
    operations = diff_schemas(base, target)
    forward = tuple(op.forward_sql for op in operations)
    rollback = tuple(op.rollback_sql for op in reversed(operations) if op.rollback_sql is not None)
    reversible = all(op.rollback_sql is not None for op in operations)
    risk = SAFE
    for op in operations:
        if _RISK_ORDER[op.risk] > _RISK_ORDER[risk]:
            risk = op.risk
    return MigrationPlan(operations, forward, rollback, reversible, risk)
