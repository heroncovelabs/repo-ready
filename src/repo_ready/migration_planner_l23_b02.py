"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares a *base* and a *target* :class:`Schema` (see
:mod:`repo_ready.sql_schema_model_l23_b02`) and reports added/dropped tables,
added/dropped/changed columns, added/dropped/changed indexes and
added/dropped constraints.  Indexes declared on newly added tables are listed
as added indexes (they need their own ``CREATE INDEX``); everything owned by a
dropped table disappears with it and is not listed separately.

:func:`plan_migration` turns that diff into a :class:`MigrationPlan` of
:class:`MigrationOperation` objects.  Each operation carries forward SQL, a
risk level and, when the forward step loses no data, the SQL that reverses
it:

``safe``
    Metadata-only or empty-table changes: creating tables, adding nullable or
    defaulted columns, relaxing ``NOT NULL``, changing defaults, and indexes or
    foreign keys on tables created by the same plan.
``lock_warning``
    Lossless changes that scan, rewrite or exclusively lock existing tables:
    building/dropping indexes (including rebuilds), adding/dropping
    constraints, widening column types, tightening ``NOT NULL`` and adding a
    ``NOT NULL`` column without a default.
``destructive``
    Changes that discard data: dropping tables or columns and narrowing or
    otherwise incompatible type changes.  These have no rollback SQL.

Operations are emitted in dependency-safe phases: drop foreign keys, drop
other constraints and indexes, drop tables (referencing tables first), create
tables (referenced tables first, with cyclic foreign keys deferred), add,
alter and drop columns, create indexes, then add constraints with foreign
keys last.  Within a phase, ordering is by table and object name, so the same
inputs always yield the same plan.  :attr:`MigrationPlan.rollback_sql` lists
the reversible operations' rollback statements in reverse order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_ident,
    validate_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "ColumnChange",
    "IndexChange",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaDiff",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}


@dataclass(frozen=True)
class ColumnChange:
    table: str
    before: Column
    after: Column


@dataclass(frozen=True)
class IndexChange:
    before: Index
    after: Index


@dataclass(frozen=True)
class SchemaDiff:
    added_tables: tuple[Table, ...] = ()
    dropped_tables: tuple[Table, ...] = ()
    added_columns: tuple[tuple[str, Column], ...] = ()
    dropped_columns: tuple[tuple[str, Column], ...] = ()
    changed_columns: tuple[ColumnChange, ...] = ()
    added_indexes: tuple[Index, ...] = ()
    dropped_indexes: tuple[Index, ...] = ()
    changed_indexes: tuple[IndexChange, ...] = ()
    added_constraints: tuple[tuple[str, Constraint], ...] = ()
    dropped_constraints: tuple[tuple[str, Constraint], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(getattr(self, name) for name in self.__dataclass_fields__)


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    subject: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward_sql for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of reversible operations, in reverse order."""
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql)

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def operations_with_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if op.risk == risk)

    def forward_script(self) -> str:
        return "".join(f"{sql};\n" for sql in self.forward_sql)

    def rollback_script(self) -> str:
        return "".join(f"{sql};\n" for sql in self.rollback_sql)


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    validate_schema(schema)
    return schema


# --------------------------------------------------------------------------- diff


def diff_schemas(base: Schema | str, target: Schema | str) -> SchemaDiff:
    """Compare two schemas (or DDL scripts) and return a deterministic diff."""
    base, target = _coerce(base), _coerce(target)
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}
    kept = sorted(base_tables.keys() & target_tables.keys())

    added_columns, dropped_columns, changed_columns = [], [], []
    added_constraints, dropped_constraints = [], []
    for name in kept:
        old, new = base_tables[name], target_tables[name]
        added_columns += [(name, c) for c in new.columns if old.column(c.name) is None]
        dropped_columns += [(name, c) for c in old.columns if new.column(c.name) is None]
        for column in old.columns:
            after = new.column(column.name)
            if after is not None and after != column:
                changed_columns.append(ColumnChange(name, column, after))
        old_constraints = {c.name: c for c in old.constraints}
        new_constraints = {c.name: c for c in new.constraints}
        added_constraints += [
            (name, c) for key, c in sorted(new_constraints.items()) if old_constraints.get(key) != c
        ]
        dropped_constraints += [
            (name, c) for key, c in sorted(old_constraints.items()) if new_constraints.get(key) != c
        ]

    # Indexes on dropped tables vanish with the table, so only kept tables count.
    base_indexes = {ix.name: ix for name in kept for ix in base_tables[name].indexes}
    target_indexes = {ix.name: ix for ix in target.indexes}
    return SchemaDiff(
        added_tables=tuple(target_tables[n] for n in sorted(target_tables.keys() - base_tables.keys())),
        dropped_tables=tuple(base_tables[n] for n in sorted(base_tables.keys() - target_tables.keys())),
        added_columns=tuple(added_columns),
        dropped_columns=tuple(dropped_columns),
        changed_columns=tuple(changed_columns),
        added_indexes=tuple(
            ix for key, ix in sorted(target_indexes.items()) if key not in base_indexes
        ),
        dropped_indexes=tuple(
            ix for key, ix in sorted(base_indexes.items()) if key not in target_indexes
        ),
        changed_indexes=tuple(
            IndexChange(ix, target_indexes[key])
            for key, ix in sorted(base_indexes.items())
            if key in target_indexes and target_indexes[key] != ix
        ),
        added_constraints=tuple(added_constraints),
        dropped_constraints=tuple(dropped_constraints),
    )


# --------------------------------------------------------------------------- planning


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan ordered, risk-classified forward and rollback SQL from base to target."""
    diff = diff_schemas(base, target)
    new_tables = {table.name for table in diff.added_tables}
    creation_ops, deferred_fk_ops = _create_table_ops(diff.added_tables)
    dropped_fks = [item for item in diff.dropped_constraints if item[1].kind == FOREIGN_KEY]
    dropped_other = [item for item in diff.dropped_constraints if item[1].kind != FOREIGN_KEY]
    added_fks = [item for item in diff.added_constraints if item[1].kind == FOREIGN_KEY]
    added_other = [item for item in diff.added_constraints if item[1].kind != FOREIGN_KEY]
    rebuilt = {change.after.name for change in diff.changed_indexes}

    operations = [
        *(_drop_constraint_op(table, c) for table, c in dropped_fks),
        *(_drop_constraint_op(table, c) for table, c in dropped_other),
        *(
            _drop_index_op(ix, ix.name in rebuilt)
            for ix in sorted(
                [*diff.dropped_indexes, *(change.before for change in diff.changed_indexes)],
                key=lambda ix: ix.name,
            )
        ),
        *_drop_table_ops(diff.dropped_tables),
        *creation_ops,
        *(_add_column_op(table, column) for table, column in diff.added_columns),
        *(op for change in diff.changed_columns for op in _alter_column_ops(change)),
        *(_drop_column_op(table, column) for table, column in diff.dropped_columns),
        *(
            _create_index_op(ix, ix.table in new_tables, ix.name in rebuilt)
            for ix in sorted(
                [*diff.added_indexes, *(change.after for change in diff.changed_indexes)],
                key=lambda ix: ix.name,
            )
        ),
        *(_add_constraint_op(table, c, new_table=False) for table, c in added_other),
        *(_add_constraint_op(table, c, new_table=False) for table, c in added_fks),
        *deferred_fk_ops,
    ]
    return MigrationPlan(tuple(operations))


def _dependency_order(tables: Mapping[str, Table], referenced_first: bool) -> list[str]:
    """Order tables along foreign keys (targets first or last); cycles break by name."""
    refs = {
        name: {fk.ref_table for fk in table.foreign_keys if fk.ref_table != name}
        for name, table in tables.items()
    }
    if not referenced_first:
        refs = {name: {other for other, targets in refs.items() if name in targets} for name in tables}
    remaining, order = set(tables), []
    while remaining:
        ready = [name for name in remaining if not refs[name] & remaining]
        chosen = min(ready or remaining)
        order.append(chosen)
        remaining.remove(chosen)
    return order


def _cycle_breaking_fks(
    tables: Mapping[str, Table], order: list[str], referenced_first: bool
) -> list[tuple[str, Constraint]]:
    """Foreign keys that violate ``order`` and must be handled separately."""
    position = {name: index for index, name in enumerate(order)}
    return [
        (name, fk)
        for name in order
        for fk in tables[name].foreign_keys
        if fk.ref_table in position
        and fk.ref_table != name
        and (position[fk.ref_table] > position[name]) == referenced_first
    ]


def _create_table_ops(
    added: Iterable[Table],
) -> tuple[list[MigrationOperation], list[MigrationOperation]]:
    tables = {table.name: table for table in added}
    order = _dependency_order(tables, referenced_first=True)
    deferred = _cycle_breaking_fks(tables, order, referenced_first=True)
    deferred_names = {(table, fk.name) for table, fk in deferred}
    creates = [
        MigrationOperation(
            "create_table",
            name,
            name,
            SAFE,
            tables[name].create_sql(
                omit_constraints={fk for table, fk in deferred_names if table == name}
            ),
            tables[name].drop_sql(),
            "new table",
        )
        for name in order
    ]
    return creates, [_add_constraint_op(table, fk, new_table=True) for table, fk in deferred]


def _drop_table_ops(dropped: Iterable[Table]) -> list[MigrationOperation]:
    tables = {table.name: table for table in dropped}
    order = _dependency_order(tables, referenced_first=False)
    operations = [
        MigrationOperation(
            "drop_constraint",
            table,
            fk.name,
            DESTRUCTIVE,
            _alter(table, f"DROP CONSTRAINT {quote_ident(fk.name)}"),
            None,
            "breaks a foreign-key cycle between dropped tables",
        )
        for table, fk in _cycle_breaking_fks(tables, order, referenced_first=False)
    ]
    operations += [
        MigrationOperation(
            "drop_table",
            name,
            name,
            DESTRUCTIVE,
            tables[name].drop_sql(),
            None,
            "drops the table and all of its rows",
        )
        for name in order
    ]
    return operations


def _alter(table: str, action: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {action}"


def _alter_column(table: str, column: str, action: str) -> str:
    return _alter(table, f"ALTER COLUMN {quote_ident(column)} {action}")


def _add_column_op(table: str, column: Column) -> MigrationOperation:
    if column.nullable or column.default is not None:
        risk, reason = SAFE, "nullable or defaulted column"
    else:
        risk, reason = LOCK_WARNING, "NOT NULL column without default fails on non-empty tables"
    return MigrationOperation(
        "add_column",
        table,
        column.name,
        risk,
        _alter(table, f"ADD COLUMN {column.sql()}"),
        _alter(table, f"DROP COLUMN {quote_ident(column.name)}"),
        reason,
    )


def _drop_column_op(table: str, column: Column) -> MigrationOperation:
    return MigrationOperation(
        "drop_column",
        table,
        column.name,
        DESTRUCTIVE,
        _alter(table, f"DROP COLUMN {quote_ident(column.name)}"),
        None,
        "drops the column and its data",
    )


def _alter_column_ops(change: ColumnChange) -> list[MigrationOperation]:
    table, before, after = change.table, change.before, change.after
    operations = []
    if before.data_type != after.data_type:
        forward = _alter_column(table, after.name, f"TYPE {after.data_type}")
        if _is_widening(before.data_type, after.data_type):
            operations.append(
                MigrationOperation(
                    "alter_column_type",
                    table,
                    after.name,
                    LOCK_WARNING,
                    forward,
                    _alter_column(table, after.name, f"TYPE {before.data_type}"),
                    f"widens {before.data_type} to {after.data_type}; may rewrite the table",
                )
            )
        else:
            operations.append(
                MigrationOperation(
                    "alter_column_type",
                    table,
                    after.name,
                    DESTRUCTIVE,
                    forward,
                    None,
                    f"{before.data_type} to {after.data_type} may truncate or reject data",
                )
            )
    if before.nullable != after.nullable:
        set_not_null = _alter_column(table, after.name, "SET NOT NULL")
        drop_not_null = _alter_column(table, after.name, "DROP NOT NULL")
        if after.nullable:
            operations.append(
                MigrationOperation(
                    "alter_column_nullability",
                    table,
                    after.name,
                    SAFE,
                    drop_not_null,
                    set_not_null,
                    "relaxes NOT NULL",
                )
            )
        else:
            operations.append(
                MigrationOperation(
                    "alter_column_nullability",
                    table,
                    after.name,
                    LOCK_WARNING,
                    set_not_null,
                    drop_not_null,
                    "scans the table and fails if NULLs exist",
                )
            )
    if before.default != after.default:
        operations.append(
            MigrationOperation(
                "alter_column_default",
                table,
                after.name,
                SAFE,
                _set_default(table, after),
                _set_default(table, before),
                "changes the column default",
            )
        )
    return operations


def _set_default(table: str, column: Column) -> str:
    if column.default is None:
        return _alter_column(table, column.name, "DROP DEFAULT")
    return _alter_column(table, column.name, f"SET DEFAULT {column.default}")


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    base, _, rest = data_type.partition("(")
    if not rest:
        return base, ()
    args, _, suffix = rest.partition(")")
    if suffix:
        return data_type, ()
    return base, tuple(int(arg) for arg in args.split(","))


def _is_widening(old: str, new: str) -> bool:
    """True when every value of type ``old`` is representable in type ``new``."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] >= _INTEGER_RANK[old_base]
    if old_base in ("CHAR", "VARCHAR", "TEXT") and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return not new_args or bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_precision, old_scale = (*old_args, 0)[:2]
        new_precision, new_scale = (*new_args, 0)[:2]
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return (old_base, new_base) == ("REAL", "DOUBLE PRECISION")


def _create_index_op(index: Index, new_table: bool, rebuild: bool) -> MigrationOperation:
    if new_table:
        risk, reason = SAFE, "index on a table created by this plan"
    else:
        risk = LOCK_WARNING
        reason = "rebuilds the index; " if rebuild else ""
        reason += "blocks writes while the index builds"
    return MigrationOperation(
        "create_index", index.table, index.name, risk, index.create_sql(), index.drop_sql(), reason
    )


def _drop_index_op(index: Index, rebuild: bool) -> MigrationOperation:
    reason = "rebuilds the index; " if rebuild else ""
    return MigrationOperation(
        "drop_index",
        index.table,
        index.name,
        LOCK_WARNING,
        index.drop_sql(),
        index.create_sql(),
        reason + "takes an exclusive lock and may slow queries",
    )


def _add_constraint_op(table: str, constraint: Constraint, *, new_table: bool) -> MigrationOperation:
    if new_table:
        risk, reason = SAFE, "constraint on a table created by this plan"
    else:
        risk, reason = LOCK_WARNING, "validates existing rows under lock"
    return MigrationOperation(
        "add_constraint",
        table,
        constraint.name,
        risk,
        _alter(table, f"ADD {constraint.sql()}"),
        _alter(table, f"DROP CONSTRAINT {quote_ident(constraint.name)}"),
        reason,
    )


def _drop_constraint_op(table: str, constraint: Constraint) -> MigrationOperation:
    return MigrationOperation(
        "drop_constraint",
        table,
        constraint.name,
        LOCK_WARNING,
        _alter(table, f"DROP CONSTRAINT {quote_ident(constraint.name)}"),
        _alter(table, f"ADD {constraint.sql()}"),
        "takes an exclusive lock; lossless to re-add",
    )
