"""Deterministic schema diff and safe migration/rollback planner.

``plan_migration(base, target)`` compares two :class:`Schema` objects (see
:mod:`repo_ready.sql_schema_model_l23_a02`) and returns a :class:`MigrationPlan`
with:

- one :class:`Operation` per detected change: table adds/drops, column
  adds/drops/type/nullability/default changes and index adds/drops/rebuilds;
- a ``risk`` for every operation: ``safe`` (metadata-only or additive),
  ``lock_warning`` (rewrites, table locks or index builds on existing data)
  or ``destructive`` (data loss on forward migration);
- ordered forward SQL, where drops run after the things that depend on them
  are created or rebuilt;
- rollback SQL that restores the base schema, but only when every operation
  is losslessly reversible.  If any operation is not (for example a dropped
  column, whose data cannot be restored) ``rollback_sql`` is ``None``, so a
  caller can never mistake a partial rollback for a complete one.

Both inputs are re-validated, so duplicate names and dangling references raise
:class:`SchemaValidationError`.  Output is sorted, so identical inputs always
produce identical plans.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

from .sql_schema_model_l23_a02 import Column, Index, Schema, Table, validate_schema

__all__ = [
    "MigrationPlan",
    "Operation",
    "RISK_LEVELS",
    "diff_schemas",
    "plan_migration",
]

RISK_LEVELS = ("safe", "lock_warning", "destructive")
_RISK_RANK = {risk: rank for rank, risk in enumerate(RISK_LEVELS)}

# Forward phases: index drops first, then creates, then column changes, then
# index builds, then column drops and table drops last.
_PHASE_DROP_INDEX = 0
_PHASE_CREATE_TABLE = 1
_PHASE_COLUMN_CHANGE = 2
_PHASE_CREATE_INDEX = 3
_PHASE_DROP_COLUMN = 4
_PHASE_DROP_TABLE = 5


@dataclass(frozen=True)
class Operation:
    """One classified schema change.

    ``name`` is the column or index name (``None`` for table operations).
    ``rollback_sql`` is ``None`` when the change cannot be reversed without
    loss; ``forward_sql`` and ``rollback_sql`` are tuples of statements.
    """

    phase: int
    kind: str
    table: str
    name: str | None
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered operations plus the combined forward and rollback scripts.

    ``risk`` is the highest risk among the operations (``safe`` when there are
    none).  ``rollback_sql`` is ``None`` unless every operation is reversible.
    ``blockers`` lists the operations that prevent a lossless rollback.
    """

    operations: tuple[Operation, ...]
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None

    @property
    def risk(self) -> str:
        """Return the highest operation risk, or ``safe`` for an empty plan."""
        if not self.operations:
            return "safe"
        return max((op.risk for op in self.operations), key=_RISK_RANK.__getitem__)

    @property
    def rollback_lossless(self) -> bool:
        """Return ``True`` when the whole plan can be rolled back without loss."""
        return self.rollback_sql is not None

    @property
    def blockers(self) -> tuple[Operation, ...]:
        """Return the operations that have no lossless rollback."""
        return tuple(op for op in self.operations if op.rollback_sql is None)


def _q(identifier: str) -> str:
    """Quote an identifier for SQL, doubling any embedded double quotes."""
    return '"' + identifier.replace('"', '""') + '"'


def _column_def(column: Column) -> str:
    text = f"{_q(column.name)} {column.type}"
    if not column.nullable:
        text += " NOT NULL"
    if column.default is not None:
        text += f" DEFAULT {column.default}"
    return text


def _index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    cols = ", ".join(_q(c) for c in index.columns)
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} ({cols})"


def _create_table_sql(table: Table) -> str:
    parts = [_column_def(col) for col in table.columns]
    if table.primary_key:
        parts.append("PRIMARY KEY (" + ", ".join(_q(c) for c in table.primary_key) + ")")
    for key in table.unique_keys:
        parts.append("UNIQUE (" + ", ".join(_q(c) for c in key) + ")")
    for fk in table.foreign_keys:
        parts.append(
            "FOREIGN KEY ("
            + ", ".join(_q(c) for c in fk.columns)
            + f") REFERENCES {_q(fk.ref_table)} ("
            + ", ".join(_q(c) for c in fk.ref_columns)
            + ")"
        )
    return f"CREATE TABLE {_q(table.name)} (" + ", ".join(parts) + ")"


def _create_table_order(tables: list[Table]) -> list[Table]:
    """Order new tables so a referenced table is created before its referrers.

    Cycles (which a single statement order cannot satisfy) fall back to name
    order for the remaining tables, keeping the output deterministic.
    """
    pending = sorted(tables, key=lambda tbl: tbl.name)
    names = {tbl.name for tbl in pending}
    done: set[str] = set()
    ordered: list[Table] = []
    while pending:
        ready = next(
            (
                tbl
                for tbl in pending
                if all(
                    fk.ref_table == tbl.name or fk.ref_table not in names or fk.ref_table in done
                    for fk in tbl.foreign_keys
                )
            ),
            pending[0],
        )
        pending.remove(ready)
        done.add(ready.name)
        ordered.append(ready)
    return ordered


def _index_key(index: Index) -> tuple[str, tuple[str, ...], bool]:
    return (index.table, index.columns, index.unique)


def _operation(
    phase: int,
    kind: str,
    table: str,
    name: str | None,
    risk: str,
    reason: str,
    forward: tuple[str, ...],
    rollback: tuple[str, ...] | None,
) -> Operation:
    return Operation(phase, kind, table, name, risk, reason, forward, rollback)


def _column_ops(base: Table, target: Table) -> list[Operation]:
    """Diff the columns of a table that exists in both schemas."""
    ops: list[Operation] = []
    table = target.name
    base_cols = {col.name: col for col in base.columns}
    target_cols = {col.name: col for col in target.columns}
    for name in sorted(target_cols.keys() - base_cols.keys()):
        col = target_cols[name]
        needs_backfill = not col.nullable and col.default is None
        ops.append(
            _operation(
                _PHASE_COLUMN_CHANGE,
                "add_column",
                table,
                name,
                "lock_warning" if needs_backfill else "safe",
                "NOT NULL column without default must be backfilled" if needs_backfill
                else "additive nullable or defaulted column",
                (f"ALTER TABLE {_q(table)} ADD COLUMN {_column_def(col)}",),
                (f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",),
            )
        )
    for name in sorted(base_cols.keys() - target_cols.keys()):
        ops.append(
            _operation(
                _PHASE_DROP_COLUMN,
                "drop_column",
                table,
                name,
                "destructive",
                "column data is discarded and cannot be restored",
                (f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",),
                None,
            )
        )
    for name in sorted(base_cols.keys() & target_cols.keys()):
        old, new = base_cols[name], target_cols[name]
        if old.type != new.type:
            ops.append(
                _operation(
                    _PHASE_COLUMN_CHANGE,
                    "alter_column_type",
                    table,
                    name,
                    "lock_warning",
                    "type change rewrites data; narrowing rollback is not provably lossless",
                    (f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} TYPE {new.type}",),
                    None,
                )
            )
        if old.nullable != new.nullable:
            forward = "DROP NOT NULL" if new.nullable else "SET NOT NULL"
            back = "SET NOT NULL" if new.nullable else "DROP NOT NULL"
            ops.append(
                _operation(
                    _PHASE_COLUMN_CHANGE,
                    "alter_column_nullability",
                    table,
                    name,
                    "safe" if new.nullable else "lock_warning",
                    "relaxing NOT NULL is metadata-only" if new.nullable
                    else "SET NOT NULL scans the table and fails on existing NULLs",
                    (f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} {forward}",),
                    (f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} {back}",),
                )
            )
        if old.default != new.default:
            forward = (
                f"SET DEFAULT {new.default}" if new.default is not None else "DROP DEFAULT"
            )
            back = f"SET DEFAULT {old.default}" if old.default is not None else "DROP DEFAULT"
            ops.append(
                _operation(
                    _PHASE_COLUMN_CHANGE,
                    "alter_column_default",
                    table,
                    name,
                    "safe",
                    "default change affects only future rows",
                    (f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} {forward}",),
                    (f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} {back}",),
                )
            )
    return ops


def _index_ops(base: Schema, target: Schema, dropped_tables: set[str], new_tables: set[str]) -> list[Operation]:
    """Diff standalone indexes; indexes on dropped tables go with their table."""
    ops: list[Operation] = []
    base_idx = {idx.name: idx for idx in base.indexes if idx.table not in dropped_tables}
    target_idx = {idx.name: idx for idx in target.indexes}
    for name in sorted(base_idx.keys() - target_idx.keys()):
        old = base_idx[name]
        ops.append(
            _operation(
                _PHASE_DROP_INDEX,
                "drop_index",
                old.table,
                name,
                "safe",
                "index removal only affects query plans",
                (f"DROP INDEX {_q(name)}",),
                (_index_sql(old),),
            )
        )
    for name in sorted(target_idx.keys() - base_idx.keys()):
        new = target_idx[name]
        ops.append(_create_index_op(new, new_tables, "index added"))
    for name in sorted(base_idx.keys() & target_idx.keys()):
        old, new = base_idx[name], target_idx[name]
        if _index_key(old) == _index_key(new):
            continue
        ops.append(
            _operation(
                _PHASE_DROP_INDEX,
                "drop_index",
                old.table,
                name,
                "safe",
                "index definition changed; rebuild drops the old index first",
                (f"DROP INDEX {_q(name)}",),
                (_index_sql(old),),
            )
        )
        ops.append(_create_index_op(new, new_tables, "index rebuilt"))
    return ops


def _create_index_op(index: Index, new_tables: set[str], reason: str) -> Operation:
    """Build a create-index operation; building on an existing table is a lock warning."""
    on_new_table = index.table in new_tables
    return _operation(
        _PHASE_CREATE_INDEX,
        "create_index",
        index.table,
        index.name,
        "safe" if on_new_table else "lock_warning",
        reason if on_new_table else f"{reason}; building on existing data locks writes",
        (_index_sql(index),),
        (f"DROP INDEX {_q(index.name)}",),
    )


def diff_schemas(base: Schema, target: Schema) -> tuple[Operation, ...]:
    """Return the classified operations that turn ``base`` into ``target``.

    Operations are returned in forward execution order (phase, then table
    name, then object name), so identical inputs always give identical output.
    """
    base_tables = {tbl.name: tbl for tbl in base.tables}
    target_tables = {tbl.name: tbl for tbl in target.tables}
    added = sorted(target_tables.keys() - base_tables.keys())
    dropped = sorted(base_tables.keys() - target_tables.keys())
    ops: list[Operation] = []

    for tbl in _create_table_order([target_tables[name] for name in added]):
        ops.append(
            _operation(
                _PHASE_CREATE_TABLE,
                "create_table",
                tbl.name,
                None,
                "safe",
                "new table",
                (_create_table_sql(tbl),),
                (f"DROP TABLE {_q(tbl.name)}",),
            )
        )
    for name in sorted(base_tables.keys() & target_tables.keys()):
        ops.extend(_column_ops(base_tables[name], target_tables[name]))
    # Referrers are dropped before the tables they reference.
    for tbl in reversed(_create_table_order([base_tables[name] for name in dropped])):
        ops.append(
            _operation(
                _PHASE_DROP_TABLE,
                "drop_table",
                tbl.name,
                None,
                "destructive",
                "table and all of its rows are removed",
                (f"DROP TABLE {_q(tbl.name)}",),
                None,
            )
        )
    ops.extend(_index_ops(base, target, set(dropped), set(added)))
    # Stable sort by phase only: tables were already emitted in dependency
    # order, so re-sorting by name here would break foreign-key ordering.
    return tuple(sorted(ops, key=lambda op: op.phase))


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` with safety classification.

    Both schemas are re-validated first; invalid input raises
    :class:`SchemaValidationError`.  ``rollback_sql`` is the reverse-ordered
    concatenation of every operation's rollback, or ``None`` when any operation
    has no lossless rollback.
    """
    if not isinstance(base, Schema) or not isinstance(target, Schema):
        raise TypeError("base and target must be Schema instances")
    validate_schema(base)
    validate_schema(target)
    operations = diff_schemas(base, target)
    forward = tuple(stmt for op in operations for stmt in op.forward_sql)
    if all(op.rollback_sql is not None for op in operations):
        rollback: tuple[str, ...] | None = tuple(
            stmt for op in reversed(operations) for stmt in op.rollback_sql or ()
        )
    else:
        rollback = None
    return MigrationPlan(operations=operations, forward_sql=forward, rollback_sql=rollback)
