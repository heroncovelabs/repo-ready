"""Diff two schemas and plan an ordered, classified migration with rollback SQL.

:func:`plan_migration` takes a base and a target schema (each a
:class:`~repo_ready.sql_schema_model_l23_b02.Schema` or DDL text, parsed with
:func:`parse_ddl`) and returns a dict with:

- ``operations``: the planned operations as dicts, in forward execution order;
- ``forward_sql``: the forward statements, one per operation;
- ``rollback_sql``: the rollback statements in reverse order, for every
  operation whose rollback is lossless;
- ``irreversible``: indexes into ``operations`` of operations with no lossless
  rollback (dropped tables and columns cannot be restored with their data);
- ``fully_reversible``: true when ``irreversible`` is empty;
- ``summary``: operation count, a count per risk level, ``max_risk`` (``None``
  when there are no operations) and ``reversible`` count.

Detected changes: table adds and drops; column adds, drops, type changes and
nullability changes; primary key changes; foreign key adds and drops; index
adds, drops and definition changes (a changed index is planned as a drop and a
create, reason ``rebuild``).

Risk levels:

- ``safe``: additive or relaxing changes (create table, nullable column add,
  relaxing NOT NULL, index or foreign key drop);
- ``lock_warning``: changes that scan or lock existing data (NOT NULL column
  add, tightening to NOT NULL, primary key change, index create, foreign key
  add);
- ``destructive``: changes that lose data or may fail on existing data (drop
  table, drop column, type change).

Operations run in phases so that dependencies are satisfied: foreign keys are
dropped before indexes and tables, tables are created before their columns and
constraints are added, and foreign keys and indexes are added after the tables
they reference. Operation order and output are fully deterministic.

Only the Python standard library is used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    Column,
    ForeignKey,
    Index,
    Schema,
    Table,
    build_schema,
    parse_ddl,
)

__all__ = ["KINDS", "RISKS", "MigrationOperation", "plan_migration"]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

# Risk levels from least to most severe.
RISKS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Operation kinds mapped to their execution phase (lower runs first).
KINDS = {
    "drop_foreign_key": 1,
    "drop_index": 2,
    "create_table": 3,
    "add_column": 4,
    "alter_column": 5,
    "set_primary_key": 6,
    "drop_column": 7,
    "add_foreign_key": 8,
    "create_index": 9,
    "drop_table": 10,
}

_RISK_ORDER = {risk: index for index, risk in enumerate(RISKS)}


@dataclass(frozen=True)
class MigrationOperation:
    """One planned change. ``rollback_sql`` is ``None`` when no lossless rollback exists."""

    phase: int
    kind: str
    table: str
    name: str | None
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _q(name: str) -> str:
    return f'"{name}"'


def _cols(columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(_q(column) for column in columns) + ")"


def _column_def(column: Column) -> str:
    return f"{_q(column.name)} {column.type}" + ("" if column.nullable else " NOT NULL")


def _create_table_sql(table: Table) -> str:
    parts = [_column_def(column) for column in table.columns]
    if table.primary_key:
        parts.append(f"PRIMARY KEY {_cols(table.primary_key)}")
    return f"CREATE TABLE {_q(table.name)} (" + ", ".join(parts) + ")"


def _fk_name(table: str, foreign_key: ForeignKey) -> str:
    return f"fk_{table}_{'_'.join(foreign_key.columns)}__{foreign_key.ref_table}"


def _fk_add_sql(table: str, foreign_key: ForeignKey) -> str:
    return (
        f"ALTER TABLE {_q(table)} ADD CONSTRAINT {_q(_fk_name(table, foreign_key))} "
        f"FOREIGN KEY {_cols(foreign_key.columns)} REFERENCES {_q(foreign_key.ref_table)} "
        f"{_cols(foreign_key.ref_columns)}"
    )


def _fk_drop_sql(table: str, foreign_key: ForeignKey) -> str:
    return f"ALTER TABLE {_q(table)} DROP CONSTRAINT {_q(_fk_name(table, foreign_key))}"


def _index_create_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} {_cols(index.columns)}"


def _index_drop_sql(index: Index) -> str:
    return f"DROP INDEX {_q(index.name)}"


def _pk_sql(table: str, source: tuple[str, ...], target: tuple[str, ...]) -> str:
    """Build one ALTER TABLE that turns primary key ``source`` into ``target``."""
    actions = []
    if source:
        actions.append(f"DROP CONSTRAINT {_q(table + '_pkey')}")
    if target:
        actions.append(f"ADD PRIMARY KEY {_cols(target)}")
    return f"ALTER TABLE {_q(table)} " + ", ".join(actions)


def _coerce(value: object, label: str) -> Schema:
    if isinstance(value, str):
        return parse_ddl(value)
    if isinstance(value, Schema):
        # Re-validate so that a hand-built Schema with duplicates or bad FKs fails closed.
        return build_schema(value.tables)
    raise TypeError(f"{label} must be a Schema or DDL string")


def _make(
    kind: str,
    table: str,
    name: str | None,
    risk: str,
    forward: str,
    rollback: str | None,
    reason: str,
) -> MigrationOperation:
    return MigrationOperation(KINDS[kind], kind, table, name, risk, forward, rollback, reason)


def _diff_table_columns(base: Table, target: Table, ops: list[MigrationOperation]) -> None:
    for column in target.columns:
        if base.column(column.name) is None:
            if column.nullable:
                risk, reason = SAFE, "new nullable column"
            else:
                risk, reason = LOCK_WARNING, "new NOT NULL column"
            forward = f"ALTER TABLE {_q(target.name)} ADD COLUMN {_column_def(column)}"
            rollback = f"ALTER TABLE {_q(target.name)} DROP COLUMN {_q(column.name)}"
            ops.append(_make("add_column", target.name, column.name, risk, forward, rollback, reason))

    for column in target.columns:
        old = base.column(column.name)
        if old is None:
            continue
        if old.type != column.type:
            forward = f"ALTER TABLE {_q(target.name)} ALTER COLUMN {_q(column.name)} TYPE {column.type}"
            ops.append(
                _make(
                    "alter_column", target.name, column.name, DESTRUCTIVE, forward, None,
                    f"type changes from {old.type} to {column.type}; rollback would not be lossless",
                )
            )
        if old.nullable != column.nullable:
            if column.nullable:
                forward = f"ALTER TABLE {_q(target.name)} ALTER COLUMN {_q(column.name)} DROP NOT NULL"
                back = f"ALTER TABLE {_q(target.name)} ALTER COLUMN {_q(column.name)} SET NOT NULL"
                risk, reason = SAFE, "relaxes NOT NULL"
            else:
                forward = f"ALTER TABLE {_q(target.name)} ALTER COLUMN {_q(column.name)} SET NOT NULL"
                back = f"ALTER TABLE {_q(target.name)} ALTER COLUMN {_q(column.name)} DROP NOT NULL"
                risk, reason = LOCK_WARNING, "tightens to NOT NULL and scans existing rows"
            ops.append(_make("alter_column", target.name, column.name, risk, forward, back, reason))

    for column in base.columns:
        if target.column(column.name) is None:
            forward = f"ALTER TABLE {_q(target.name)} DROP COLUMN {_q(column.name)}"
            ops.append(
                _make(
                    "drop_column", target.name, column.name, DESTRUCTIVE, forward, None,
                    "drops column and its data; rollback is not lossless",
                )
            )


def _diff_primary_keys(base: Table, target: Table, ops: list[MigrationOperation]) -> None:
    if base.primary_key == target.primary_key:
        return
    forward = _pk_sql(target.name, base.primary_key, target.primary_key)
    rollback = _pk_sql(target.name, target.primary_key, base.primary_key)
    ops.append(
        _make(
            "set_primary_key", target.name, None, LOCK_WARNING, forward, rollback,
            f"primary key changes from {base.primary_key} to {target.primary_key}",
        )
    )


def plan_migration(base: Schema | str, target: Schema | str) -> dict:
    """Diff ``base`` against ``target`` and plan the ordered migration.

    Raises:
        TypeError: When either argument is neither a Schema nor a DDL string.
        SchemaValidationError: When either schema fails validation.
    """
    base_schema = _coerce(base, "base")
    target_schema = _coerce(target, "target")
    base_tables = {table.name: table for table in base_schema.tables}
    target_tables = {table.name: table for table in target_schema.tables}
    ops: list[MigrationOperation] = []

    # Foreign keys of kept tables that are removed or changed.
    for name in sorted(base_tables.keys() & target_tables.keys()):
        base_table, target_table = base_tables[name], target_tables[name]
        for foreign_key in base_table.foreign_keys:
            if foreign_key not in target_table.foreign_keys:
                ops.append(
                    _make(
                        "drop_foreign_key", name, _fk_name(name, foreign_key), SAFE,
                        _fk_drop_sql(name, foreign_key), _fk_add_sql(name, foreign_key),
                        "foreign key removed or changed",
                    )
                )

    # Indexes of kept tables that are removed or whose definition changes.
    base_indexes = {index.name: index for index in _all_index_list(base_schema)}
    target_indexes = {index.name: index for index in _all_index_list(target_schema)}
    kept = set(base_tables) & set(target_tables)
    for name in sorted(base_indexes):
        index = base_indexes[name]
        if index.table not in kept:
            continue
        new = target_indexes.get(name)
        if new == index:
            continue
        reason = "index removed" if new is None else "index definition changed; rebuild"
        ops.append(
            _make(
                "drop_index", index.table, name, SAFE,
                _index_drop_sql(index), _index_create_sql(index), reason,
            )
        )

    # New tables.
    for name in sorted(target_tables.keys() - base_tables.keys()):
        table = target_tables[name]
        ops.append(
            _make(
                "create_table", name, None, SAFE, _create_table_sql(table),
                f"DROP TABLE {_q(name)}", "new table",
            )
        )

    # Column and primary key changes on kept tables.
    for name in sorted(kept):
        _diff_table_columns(base_tables[name], target_tables[name], ops)
        _diff_primary_keys(base_tables[name], target_tables[name], ops)

    # Foreign keys that are new (new tables included).
    for name in sorted(target_tables):
        base_fks = base_tables[name].foreign_keys if name in base_tables else ()
        for foreign_key in target_tables[name].foreign_keys:
            if foreign_key not in base_fks:
                ops.append(
                    _make(
                        "add_foreign_key", name, _fk_name(name, foreign_key), LOCK_WARNING,
                        _fk_add_sql(name, foreign_key), _fk_drop_sql(name, foreign_key),
                        "new foreign key validates existing rows",
                    )
                )

    # Indexes that are new or rebuilt.
    for name in sorted(target_indexes):
        index = target_indexes[name]
        if base_indexes.get(name) == index:
            continue
        reason = "new index" if name not in base_indexes else "index definition changed; rebuild"
        ops.append(
            _make(
                "create_index", index.table, name, LOCK_WARNING,
                _index_create_sql(index), _index_drop_sql(index), reason,
            )
        )

    # Dropped tables.
    for name in sorted(base_tables.keys() - target_tables.keys()):
        ops.append(
            _make(
                "drop_table", name, None, DESTRUCTIVE, f"DROP TABLE {_q(name)}", None,
                "drops table and all its data; rollback is not lossless",
            )
        )

    ops.sort(key=lambda op: (op.phase, op.table, op.name or ""))
    return _result(ops)


def _all_index_list(schema: Schema) -> list[Index]:
    return [index for table in schema.tables for index in table.indexes]


def _result(ops: list[MigrationOperation]) -> dict:
    forward_sql = [op.forward_sql for op in ops]
    rollback_sql = [op.rollback_sql for op in reversed(ops) if op.rollback_sql is not None]
    irreversible = [position for position, op in enumerate(ops) if op.rollback_sql is None]
    counts = {risk: sum(op.risk == risk for op in ops) for risk in RISKS}
    max_risk = max((op.risk for op in ops), key=_RISK_ORDER.__getitem__, default=None)
    summary = {
        "operations": len(ops),
        **counts,
        "max_risk": max_risk,
        "reversible": len(ops) - len(irreversible),
    }
    return {
        "operations": [op.to_dict() for op in ops],
        "forward_sql": forward_sql,
        "rollback_sql": rollback_sql,
        "irreversible": irreversible,
        "fully_reversible": not irreversible,
        "summary": summary,
    }
