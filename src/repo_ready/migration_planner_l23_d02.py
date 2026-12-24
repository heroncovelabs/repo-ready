"""Diff two DDL schemas and plan a safe, ordered migration with rollback SQL.

Pure standard library.  :func:`plan_migration` takes a base and a target
schema (each either a :class:`~repo_ready.sql_schema_model_l23_d02.Schema` or
DDL text parsed with :func:`parse_ddl`) and returns a :class:`MigrationPlan`.

Detected changes:

- table added / dropped;
- column added / dropped / type changed / nullability changed;
- index added / dropped / changed (a changed index is dropped and recreated).

Every :class:`Operation` carries a risk level from :data:`RISK_LEVELS`:

``safe``
    Additive or metadata-only change that takes no meaningful lock: adding a
    table, adding a nullable column or a column with a default, dropping a
    NOT NULL restriction.
``lock_warning``
    Change that takes a long or blocking lock or may fail on existing rows:
    adding an index, dropping an index, changing a column type, adding a
    NOT NULL restriction, adding a NOT NULL column without a default.
``destructive``
    Change that discards data: dropping a table or a column.

Forward SQL is ordered so that dependants go first on the way down and
referenced objects exist before use on the way up:
index drops, column drops, column alterations, table drops (referencing tables
first), table creates (referenced tables first), column adds, index creates.

Rollback: each operation has ``rollback_sql`` only when reversing it is
lossless (it recovers the exact prior structure without discarding data).
Dropping a table or column and changing a column type are not lossless and
have no rollback SQL; they are listed in :attr:`MigrationPlan.rollback_blockers`.
The rollback script is the lossless rollbacks in reverse forward order.
:attr:`MigrationPlan.rollback_lossless` is ``True`` only when there are no
blockers.

Identifiers are emitted double-quoted with embedded quotes doubled.  CHECK
constraints are not modelled by the parser and are not diffed or emitted.
Validation errors from the DDL model propagate as
:class:`~repo_ready.sql_schema_model_l23_d02.SchemaValidationError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
)

__all__ = [
    "RISK_LEVELS",
    "MigrationPlan",
    "Operation",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels, from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_RISK_RANK: dict[str, int] = {level: rank for rank, level in enumerate(RISK_LEVELS)}

#: Operation kinds, in forward execution order.
_KIND_ORDER: dict[str, int] = {
    "drop_index": 0,
    "drop_column": 1,
    "alter_column_type": 2,
    "alter_nullability": 2,
    "drop_table": 3,
    "create_table": 4,
    "add_column": 5,
    "create_index": 6,
}


@dataclass(frozen=True)
class Operation:
    """One schema change.

    ``kind`` is one of the keys of ``_KIND_ORDER``; ``table`` is the affected
    table; ``object_name`` is the column or index name (``None`` for tables);
    ``risk`` is one of :data:`RISK_LEVELS`; ``forward_sql`` runs the change;
    ``rollback_sql`` reverses it, or is ``None`` when that is not lossless.
    """

    kind: str
    table: str
    object_name: str | None
    risk: str
    forward_sql: str
    rollback_sql: str | None
    description: str


@dataclass(frozen=True)
class MigrationPlan:
    """The ordered forward operations and the rollback script for them.

    ``forward_sql`` and ``rollback_sql`` are tuples of statements.
    ``rollback_blockers`` lists the descriptions of operations that have no
    lossless rollback.  ``risk`` is the most severe risk among the operations
    (``safe`` for an empty plan).
    """

    operations: tuple[Operation, ...]
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    rollback_blockers: tuple[str, ...]
    risk: str

    @property
    def is_empty(self) -> bool:
        """``True`` when base and target are structurally identical."""
        return not self.operations

    @property
    def rollback_lossless(self) -> bool:
        """``True`` when every operation can be rolled back without data loss."""
        return not self.rollback_blockers


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _qlist(names: Iterable[str]) -> str:
    return ", ".join(_q(name) for name in names)


def _column_definition(column: Column) -> str:
    text = f"{_q(column.name)} {column.type}"
    if not column.nullable:
        text += " NOT NULL"
    if column.default is not None:
        text += f" DEFAULT {column.default}"
    return text


def _create_table_sql(table: Table) -> str:
    items = [_column_definition(column) for column in table.columns]
    for constraint in table.constraints:
        if constraint.kind == "primary_key":
            items.append(f"PRIMARY KEY ({_qlist(constraint.columns)})")
        elif constraint.kind == "unique":
            items.append(f"UNIQUE ({_qlist(constraint.columns)})")
        elif constraint.kind == "foreign_key":
            target = f"{_q(constraint.ref_table or '')}"
            ref = f" ({_qlist(constraint.ref_columns)})" if constraint.ref_columns else ""
            items.append(f"FOREIGN KEY ({_qlist(constraint.columns)}) REFERENCES {target}{ref}")
    body = ",\n  ".join(items)
    return f"CREATE TABLE {_q(table.name)} (\n  {body}\n)"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} ({_qlist(index.columns)})"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {_q(index.name)}"


def _drop_table_sql(table: Table) -> str:
    return f"DROP TABLE {_q(table.name)}"


def _risk_of_column_add(column: Column) -> str:
    if not column.nullable and column.default is None:
        return LOCK_WARNING
    return SAFE


def _make(
    kind: str,
    table: str,
    object_name: str | None,
    risk: str,
    forward: str,
    rollback: str | None,
    description: str,
) -> Operation:
    return Operation(kind, table, object_name, risk, forward, rollback, description)


def _ordered_by_dependency(tables: Iterable[Table], *, referenced_first: bool) -> list[Table]:
    """Order ``tables`` so that referenced tables come first (or last).

    Foreign keys to tables outside the set are ignored.  Ties break by name.
    Raises:
        SchemaValidationError: When the foreign keys among ``tables`` form a cycle.
    """
    pending = {table.name: table for table in tables}
    references: dict[str, set[str]] = {
        name: {
            c.ref_table
            for c in table.constraints
            if c.kind == "foreign_key" and c.ref_table in pending and c.ref_table != name
        }
        for name, table in pending.items()
    }
    # A table may be emitted once everything it must follow has been emitted:
    # for creates that is the tables it references; for drops, the tables that
    # reference it.
    if referenced_first:
        waits_for = references
    else:
        waits_for = {name: {other for other in pending if name in references[other]} for name in pending}
    ordered: list[Table] = []
    done: set[str] = set()
    while len(done) < len(pending):
        ready = sorted(name for name in pending if name not in done and not (waits_for[name] - done))
        if not ready:
            raise SchemaValidationError(
                "invalid_foreign_key",
                "circular foreign keys among tables: " + ", ".join(sorted(set(pending) - done)),
            )
        for name in ready:
            ordered.append(pending[name])
            done.add(name)
    return ordered


# --------------------------------------------------------------------------- #
# Diff and planning
# --------------------------------------------------------------------------- #


def _check_schema(schema: object, label: str) -> Schema:
    if isinstance(schema, str):
        return parse_ddl(schema)
    if not isinstance(schema, Schema):
        raise TypeError(f"{label} must be a Schema or DDL text, got {type(schema).__name__}")
    seen_tables: set[str] = set()
    for table in schema.tables:
        if table.name in seen_tables:
            raise SchemaValidationError("duplicate_table", f"{label} declares table {table.name!r} twice")
        seen_tables.add(table.name)
        seen_columns: set[str] = set()
        for column in table.columns:
            if column.name in seen_columns:
                raise SchemaValidationError(
                    "duplicate_column", f"{label} repeats column {column.name!r} in table {table.name!r}"
                )
            seen_columns.add(column.name)
    seen_indexes: set[str] = set()
    for index in schema.indexes:
        if index.name in seen_indexes:
            raise SchemaValidationError("duplicate_index", f"{label} declares index {index.name!r} twice")
        seen_indexes.add(index.name)
    return schema


def _index_key(index: Index) -> tuple[str, tuple[str, ...], bool]:
    return (index.table, index.columns, index.unique)


def _alter_type_ops(table: str, base: Column, target: Column) -> Operation:
    forward = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(base.name)} TYPE {target.type}"
    return _make(
        "alter_column_type",
        table,
        base.name,
        LOCK_WARNING,
        forward,
        None,
        f"change type of {table}.{base.name} from {base.type} to {target.type}",
    )


def _nullability_op(table: str, base: Column, target: Column) -> Operation:
    """Return the operation that moves ``base`` nullability to ``target``'s."""
    if target.nullable:
        forward = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(base.name)} DROP NOT NULL"
        rollback = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(base.name)} SET NOT NULL"
        return _make(
            "alter_nullability",
            table,
            base.name,
            SAFE,
            forward,
            rollback,
            f"allow NULL in {table}.{base.name}",
        )
    forward = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(base.name)} SET NOT NULL"
    rollback = f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(base.name)} DROP NOT NULL"
    return _make(
        "alter_nullability",
        table,
        base.name,
        LOCK_WARNING,
        forward,
        rollback,
        f"forbid NULL in {table}.{base.name}",
    )


def diff_schemas(base: Schema, target: Schema) -> list[Operation]:
    """Return the operations that turn ``base`` into ``target``, unordered.

    Both arguments must be :class:`Schema` instances.  The result is sorted by
    kind order, table and object name so it is deterministic.
    """
    base = _check_schema(base, "base")
    target = _check_schema(target, "target")
    ops: list[Operation] = []

    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}

    for name in sorted(set(target_tables) - set(base_tables)):
        table = target_tables[name]
        ops.append(
            _make(
                "create_table",
                name,
                None,
                SAFE,
                _create_table_sql(table),
                _drop_table_sql(table),
                f"create table {name}",
            )
        )

    for name in sorted(set(base_tables) - set(target_tables)):
        table = base_tables[name]
        ops.append(
            _make(
                "drop_table",
                name,
                None,
                DESTRUCTIVE,
                _drop_table_sql(table),
                None,
                f"drop table {name} (data lost)",
            )
        )

    for name in sorted(set(base_tables) & set(target_tables)):
        base_table = base_tables[name]
        target_table = target_tables[name]
        base_cols = {c.name: c for c in base_table.columns}
        target_cols = {c.name: c for c in target_table.columns}

        for col_name in sorted(set(target_cols) - set(base_cols)):
            column = target_cols[col_name]
            ops.append(
                _make(
                    "add_column",
                    name,
                    col_name,
                    _risk_of_column_add(column),
                    f"ALTER TABLE {_q(name)} ADD COLUMN {_column_definition(column)}",
                    f"ALTER TABLE {_q(name)} DROP COLUMN {_q(col_name)}",
                    f"add column {name}.{col_name}",
                )
            )

        for col_name in sorted(set(base_cols) - set(target_cols)):
            column = base_cols[col_name]
            ops.append(
                _make(
                    "drop_column",
                    name,
                    col_name,
                    DESTRUCTIVE,
                    f"ALTER TABLE {_q(name)} DROP COLUMN {_q(col_name)}",
                    None,
                    f"drop column {name}.{col_name} (data lost)",
                )
            )

        for col_name in sorted(set(base_cols) & set(target_cols)):
            old = base_cols[col_name]
            new = target_cols[col_name]
            if old.type != new.type:
                ops.append(_alter_type_ops(name, old, new))
            if old.nullable != new.nullable:
                ops.append(_nullability_op(name, old, new))

    base_indexes = {index.name: index for index in base.indexes}
    target_indexes = {index.name: index for index in target.indexes}

    for index_name in sorted(set(base_indexes) - set(target_indexes)):
        index = base_indexes[index_name]
        ops.append(
            _make(
                "drop_index",
                index.table,
                index_name,
                LOCK_WARNING,
                _drop_index_sql(index),
                _create_index_sql(index),
                f"drop index {index_name} on {index.table}",
            )
        )

    for index_name in sorted(set(target_indexes) - set(base_indexes)):
        index = target_indexes[index_name]
        ops.append(
            _make(
                "create_index",
                index.table,
                index_name,
                LOCK_WARNING,
                _create_index_sql(index),
                _drop_index_sql(index),
                f"create index {index_name} on {index.table}",
            )
        )

    for index_name in sorted(set(base_indexes) & set(target_indexes)):
        old = base_indexes[index_name]
        new = target_indexes[index_name]
        if _index_key(old) == _index_key(new):
            continue
        ops.append(
            _make(
                "drop_index",
                old.table,
                index_name,
                LOCK_WARNING,
                _drop_index_sql(old),
                _create_index_sql(old),
                f"rebuild index {index_name}: drop old definition",
            )
        )
        ops.append(
            _make(
                "create_index",
                new.table,
                index_name,
                LOCK_WARNING,
                _create_index_sql(new),
                _drop_index_sql(new),
                f"rebuild index {index_name}: create new definition",
            )
        )

    return sorted(ops, key=_op_sort_key)


def _op_sort_key(op: Operation) -> tuple[int, str, str, str]:
    return (_KIND_ORDER[op.kind], op.table, op.object_name or "", op.forward_sql)


def plan_migration(base: object, target: object) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``.

    Args:
        base: A :class:`Schema` or DDL text describing the current database.
        target: A :class:`Schema` or DDL text describing the desired database.

    Returns:
        A :class:`MigrationPlan` with operations in forward execution order,
        forward SQL, the rollback script, blockers and the overall risk.

    Raises:
        TypeError: When an argument is neither a Schema nor a string.
        SchemaValidationError: When either schema fails validation.
    """
    base_schema = _check_schema(base, "base") if not isinstance(base, str) else parse_ddl(base)
    target_schema = _check_schema(target, "target") if not isinstance(target, str) else parse_ddl(target)
    ops = diff_schemas(base_schema, target_schema)

    forward_ops = _forward_order(ops, base_schema, target_schema)
    forward_sql = tuple(op.forward_sql for op in forward_ops)

    rollback_sql: list[str] = []
    blockers: list[str] = []
    for op in reversed(forward_ops):
        if op.rollback_sql is None:
            blockers.append(op.description)
        else:
            rollback_sql.append(op.rollback_sql)

    risk = SAFE
    for op in forward_ops:
        if _RISK_RANK[op.risk] > _RISK_RANK[risk]:
            risk = op.risk

    return MigrationPlan(
        operations=tuple(forward_ops),
        forward_sql=forward_sql,
        rollback_sql=tuple(rollback_sql),
        rollback_blockers=tuple(blockers),
        risk=risk,
    )


def _forward_order(ops: list[Operation], base: Schema, target: Schema) -> list[Operation]:
    """Order operations so that dependencies are respected.

    Index drops run first, then column drops and alterations, then table drops
    (referencing tables first), table creates (referenced tables first), column
    adds, and finally index creates.
    """
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}

    def of_kind(kind: str) -> list[Operation]:
        return sorted((op for op in ops if op.kind == kind), key=_op_sort_key)

    dropped = [base_tables[op.table] for op in of_kind("drop_table")]
    created = [target_tables[op.table] for op in of_kind("create_table")]
    drop_ops = {op.table: op for op in of_kind("drop_table")}
    create_ops = {op.table: op for op in of_kind("create_table")}

    ordered: list[Operation] = []
    ordered.extend(of_kind("drop_index"))
    ordered.extend(of_kind("drop_column"))
    ordered.extend(of_kind("alter_column_type"))
    ordered.extend(of_kind("alter_nullability"))
    ordered.extend(drop_ops[t.name] for t in _ordered_by_dependency(dropped, referenced_first=False))
    ordered.extend(create_ops[t.name] for t in _ordered_by_dependency(created, referenced_first=True))
    ordered.extend(of_kind("add_column"))
    ordered.extend(of_kind("create_index"))
    return ordered
