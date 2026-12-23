"""Deterministic schema diff and safe migration/rollback planner (standard library only).

:func:`plan_migration` compares a base schema with a target schema and returns a
:class:`MigrationPlan`.  Both inputs may be :class:`~repo_ready.sql_schema_model_l23_c02.Schema`
objects or DDL text, which is parsed with
:func:`~repo_ready.sql_schema_model_l23_c02.parse_schema` (so validation errors
surface unchanged).

Detected changes:

- table adds and drops;
- column adds and drops;
- column type changes and nullability changes;
- index adds, drops and rebuilds (an index whose definition changed is dropped
  and re-created);
- foreign-key adds and drops (named ``fk_<table>_<columns>_<ref_table>``).

Every operation carries a risk level (see :data:`RISK_LEVELS`):

``safe``
    Additive or metadata-only steps that do not block readers or writers.
``lock_warning``
    Steps that take locks or scan/rewrite data (type changes, ``NOT NULL``
    additions, index builds, foreign-key validation).
``destructive``
    Steps that discard schema or data (table and column drops).

Each operation has ordered forward SQL and rollback SQL.  Rollback SQL is only
emitted when it restores the base schema without losing data that existed in the
base: a rollback is *lossless* exactly when ``rollback_lossless`` is true.  Dropped
tables and columns, type changes and ``DROP NOT NULL`` have no lossless rollback,
so their ``rollback_sql`` is empty.

Forward order is fixed: drop foreign keys, drop indexes, drop tables, drop columns,
add tables, add columns, alter columns, add indexes, add foreign keys.  The
rollback is the reverse of that order, so dependent objects are removed before the
objects they depend on are restored.

Determinism: all collections are processed in sorted name order, so the same
inputs always produce the same plan.  Inputs of the wrong type raise
:class:`TypeError`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .sql_schema_model_l23_c02 import Column, ForeignKey, Index, Schema, Table, parse_schema

__all__ = [
    "RISK_DESTRUCTIVE",
    "RISK_LEVELS",
    "RISK_LOCK_WARNING",
    "RISK_SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "plan_migration",
]

RISK_SAFE = "safe"
RISK_LOCK_WARNING = "lock_warning"
RISK_DESTRUCTIVE = "destructive"

#: Risk levels from least to most severe.
RISK_LEVELS: tuple[str, ...] = (RISK_SAFE, RISK_LOCK_WARNING, RISK_DESTRUCTIVE)

_RISK_ORDER = {level: index for index, level in enumerate(RISK_LEVELS)}

# Forward execution stages, in order. Each operation kind belongs to one stage.
_STAGE_DROP_FK = 0
_STAGE_DROP_INDEX = 1
_STAGE_DROP_TABLE = 2
_STAGE_DROP_COLUMN = 3
_STAGE_ADD_TABLE = 4
_STAGE_ADD_COLUMN = 5
_STAGE_ALTER_COLUMN = 6
_STAGE_ADD_INDEX = 7
_STAGE_ADD_FK = 8


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change.

    ``kind`` is one of ``add_table``, ``drop_table``, ``add_column``,
    ``drop_column``, ``alter_column_type``, ``alter_column_nullability``,
    ``add_index``, ``drop_index``, ``add_foreign_key``, ``drop_foreign_key``.
    ``target`` names the column, index or constraint (``None`` for table-level
    operations).  ``rollback_sql`` is empty when no lossless rollback exists.
    """

    kind: str
    table: str
    target: str | None
    risk: str
    description: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    rollback_lossless: bool


@dataclass(frozen=True)
class MigrationPlan:
    """An ordered migration.

    ``operations`` are in forward order.  ``forward_sql`` is the concatenated
    forward script.  ``rollback_sql`` is the script that undoes the lossless
    operations, in reverse order.  ``rollback_lossless`` is true only when every
    operation can be rolled back without loss.  ``max_risk`` is the most severe
    operation risk, or ``"safe"`` for an empty plan.
    """

    operations: tuple[MigrationOperation, ...]
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    rollback_lossless: bool
    max_risk: str

    @property
    def is_empty(self) -> bool:
        return not self.operations


# --------------------------------------------------------------------------- #
# SQL rendering
# --------------------------------------------------------------------------- #


def _q(name: str) -> str:
    """Quote an identifier, doubling embedded double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _column_sql(column: Column) -> str:
    parts = [_q(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _column_list(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(_q(n) for n in names) + ")"


def _create_table_sql(table: Table) -> str:
    items = [_column_sql(c) for c in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY {_column_list(table.primary_key)}")
    for unique in table.unique_constraints:
        items.append(f"UNIQUE {_column_list(unique)}")
    return f"CREATE TABLE {_q(table.name)} (" + ", ".join(items) + ")"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} {_column_list(index.columns)}"


def _fk_name(table: str, fk: ForeignKey) -> str:
    return "fk_" + "_".join([table, *fk.columns, fk.ref_table])


def _add_fk_sql(table: str, fk: ForeignKey) -> str:
    refs = f" {_column_list(fk.ref_columns)}" if fk.ref_columns else ""
    return (
        f"ALTER TABLE {_q(table)} ADD CONSTRAINT {_q(_fk_name(table, fk))} "
        f"FOREIGN KEY {_column_list(fk.columns)} REFERENCES {_q(fk.ref_table)}{refs}"
    )


def _drop_fk_sql(table: str, fk: ForeignKey) -> str:
    return f"ALTER TABLE {_q(table)} DROP CONSTRAINT {_q(_fk_name(table, fk))}"


def _fk_sort_key(fk: ForeignKey) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    return (fk.columns, fk.ref_table, fk.ref_columns)


# --------------------------------------------------------------------------- #
# Operation builders
# --------------------------------------------------------------------------- #


def _op(
    kind: str,
    table: str,
    target: str | None,
    risk: str,
    description: str,
    forward: str,
    rollback: str | None,
    stage: int,
) -> tuple[int, MigrationOperation]:
    """Build an operation; ``rollback`` of ``None`` means no lossless rollback exists."""
    operation = MigrationOperation(
        kind=kind,
        table=table,
        target=target,
        risk=risk,
        description=description,
        forward_sql=(forward,),
        rollback_sql=(rollback,) if rollback is not None else (),
        rollback_lossless=rollback is not None,
    )
    return stage, operation


def _column_ops(table: str, base: Table, target: Table) -> list[tuple[int, MigrationOperation]]:
    ops: list[tuple[int, MigrationOperation]] = []
    base_cols = {c.name: c for c in base.columns}
    target_cols = {c.name: c for c in target.columns}

    for name in sorted(set(base_cols) - set(target_cols)):
        ops.append(
            _op(
                "drop_column",
                table,
                name,
                RISK_DESTRUCTIVE,
                f"drop column {table}.{name}",
                f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",
                None,
                _STAGE_DROP_COLUMN,
            )
        )

    for name in sorted(set(target_cols) - set(base_cols)):
        column = target_cols[name]
        risk = RISK_SAFE if column.nullable or column.default is not None else RISK_LOCK_WARNING
        ops.append(
            _op(
                "add_column",
                table,
                name,
                risk,
                f"add column {table}.{name}",
                f"ALTER TABLE {_q(table)} ADD COLUMN {_column_sql(column)}",
                f"ALTER TABLE {_q(table)} DROP COLUMN {_q(name)}",
                _STAGE_ADD_COLUMN,
            )
        )

    for name in sorted(set(base_cols) & set(target_cols)):
        old, new = base_cols[name], target_cols[name]
        if old.type != new.type:
            ops.append(
                _op(
                    "alter_column_type",
                    table,
                    name,
                    RISK_LOCK_WARNING,
                    f"change type of {table}.{name} from {old.type} to {new.type}",
                    f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} TYPE {new.type}",
                    None,
                    _STAGE_ALTER_COLUMN,
                )
            )
        if old.nullable != new.nullable:
            if new.nullable:
                ops.append(
                    _op(
                        "alter_column_nullability",
                        table,
                        name,
                        RISK_SAFE,
                        f"allow NULL in {table}.{name}",
                        f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} DROP NOT NULL",
                        None,
                        _STAGE_ALTER_COLUMN,
                    )
                )
            else:
                ops.append(
                    _op(
                        "alter_column_nullability",
                        table,
                        name,
                        RISK_LOCK_WARNING,
                        f"forbid NULL in {table}.{name}",
                        f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} SET NOT NULL",
                        f"ALTER TABLE {_q(table)} ALTER COLUMN {_q(name)} DROP NOT NULL",
                        _STAGE_ALTER_COLUMN,
                    )
                )
    return ops


def _table_ops(base: Schema, target: Schema) -> list[tuple[int, MigrationOperation]]:
    ops: list[tuple[int, MigrationOperation]] = []
    base_names = {t.name: t for t in base.tables}
    target_names = {t.name: t for t in target.tables}

    for name in sorted(set(base_names) - set(target_names)):
        table = base_names[name]
        ops.append(
            _op(
                "drop_table",
                name,
                None,
                RISK_DESTRUCTIVE,
                f"drop table {name}",
                f"DROP TABLE {_q(name)}",
                None,
                _STAGE_DROP_TABLE,
            )
        )

    for name in sorted(set(target_names) - set(base_names)):
        table = target_names[name]
        ops.append(
            _op(
                "add_table",
                name,
                None,
                RISK_SAFE,
                f"add table {name}",
                _create_table_sql(table),
                f"DROP TABLE {_q(name)}",
                _STAGE_ADD_TABLE,
            )
        )

    for name in sorted(set(base_names) & set(target_names)):
        ops.extend(_column_ops(name, base_names[name], target_names[name]))
    return ops


def _index_ops(base: Schema, target: Schema) -> list[tuple[int, MigrationOperation]]:
    ops: list[tuple[int, MigrationOperation]] = []
    base_idx = {ix.name: ix for ix in base.indexes}
    target_idx = {ix.name: ix for ix in target.indexes}

    for name in sorted(set(base_idx) - set(target_idx)):
        ix = base_idx[name]
        ops.append(
            _op(
                "drop_index",
                ix.table,
                name,
                RISK_SAFE,
                f"drop index {name} on {ix.table}",
                f"DROP INDEX {_q(name)}",
                _create_index_sql(ix),
                _STAGE_DROP_INDEX,
            )
        )

    for name in sorted(set(target_idx) - set(base_idx)):
        ix = target_idx[name]
        ops.append(
            _op(
                "add_index",
                ix.table,
                name,
                RISK_LOCK_WARNING,
                f"add index {name} on {ix.table}",
                _create_index_sql(ix),
                f"DROP INDEX {_q(name)}",
                _STAGE_ADD_INDEX,
            )
        )

    for name in sorted(set(base_idx) & set(target_idx)):
        old, new = base_idx[name], target_idx[name]
        if old == new:
            continue
        # A changed definition is a rebuild: drop the old index, create the new one.
        ops.append(
            _op(
                "drop_index",
                old.table,
                name,
                RISK_SAFE,
                f"drop index {name} on {old.table} for rebuild",
                f"DROP INDEX {_q(name)}",
                _create_index_sql(old),
                _STAGE_DROP_INDEX,
            )
        )
        ops.append(
            _op(
                "add_index",
                new.table,
                name,
                RISK_LOCK_WARNING,
                f"rebuild index {name} on {new.table}",
                _create_index_sql(new),
                f"DROP INDEX {_q(name)}",
                _STAGE_ADD_INDEX,
            )
        )
    return ops


def _fk_ops(base: Schema, target: Schema) -> list[tuple[int, MigrationOperation]]:
    ops: list[tuple[int, MigrationOperation]] = []
    base_fks = {(t.name, _fk_name(t.name, fk)): (t.name, fk) for t in base.tables for fk in t.foreign_keys}
    target_fks = {(t.name, _fk_name(t.name, fk)): (t.name, fk) for t in target.tables for fk in t.foreign_keys}

    for key in sorted(set(base_fks) - set(target_fks)):
        table, fk = base_fks[key]
        ops.append(
            _op(
                "drop_foreign_key",
                table,
                key[1],
                RISK_SAFE,
                f"drop foreign key {key[1]} on {table}",
                _drop_fk_sql(table, fk),
                _add_fk_sql(table, fk),
                _STAGE_DROP_FK,
            )
        )
    for key in sorted(set(target_fks) - set(base_fks)):
        table, fk = target_fks[key]
        ops.append(
            _op(
                "add_foreign_key",
                table,
                key[1],
                RISK_LOCK_WARNING,
                f"add foreign key {key[1]} on {table}",
                _add_fk_sql(table, fk),
                _drop_fk_sql(table, fk),
                _STAGE_ADD_FK,
            )
        )
    return ops


def diff_schemas(base: Schema, target: Schema) -> tuple[tuple[int, MigrationOperation], ...]:
    """Return unordered ``(stage, operation)`` pairs describing ``base`` -> ``target``."""
    if not isinstance(base, Schema) or not isinstance(target, Schema):
        raise TypeError("diff_schemas expects two Schema objects")
    return tuple(_table_ops(base, target) + _index_ops(base, target) + _fk_ops(base, target))


def _coerce(value: Schema | str, label: str) -> Schema:
    if isinstance(value, Schema):
        return value
    if isinstance(value, str):
        return parse_schema(value)
    raise TypeError(f"{label} must be a Schema or DDL text, got {type(value).__name__}")


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``.

    Args:
        base: The current schema, as a :class:`Schema` or DDL text.
        target: The desired schema, as a :class:`Schema` or DDL text.

    Returns:
        A :class:`MigrationPlan`.  Identical schemas give an empty plan with
        ``max_risk == "safe"`` and ``rollback_lossless`` true.

    Raises:
        TypeError: When an argument is neither a schema nor a string.
        SchemaValidationError: When DDL text is malformed or invalid.
    """
    base_schema = _coerce(base, "base")
    target_schema = _coerce(target, "target")
    pairs = sorted(diff_schemas(base_schema, target_schema), key=lambda p: (p[0], p[1].table, p[1].kind, p[1].target or ""))
    operations = tuple(op for _, op in pairs)

    forward: list[str] = []
    for op in operations:
        forward.extend(op.forward_sql)

    rollback: list[str] = []
    for op in reversed(operations):
        rollback.extend(op.rollback_sql)

    lossless = all(op.rollback_lossless for op in operations)
    max_risk = RISK_SAFE
    for op in operations:
        if _RISK_ORDER[op.risk] > _RISK_ORDER[max_risk]:
            max_risk = op.risk

    return MigrationPlan(
        operations=operations,
        forward_sql=tuple(forward),
        rollback_sql=tuple(rollback),
        rollback_lossless=lossless,
        max_risk=max_risk,
    )
