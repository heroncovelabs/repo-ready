"""Deterministic schema diff engine and safe migration/rollback planner.

Pure standard library.  Both sides are :class:`~repo_ready.sql_schema_model_l23_c02.Schema`
values or DDL strings (parsed with
:func:`~repo_ready.sql_schema_model_l23_c02.parse_schema`); each side is
validated first, so a duplicate table/column name or a foreign key to a
missing table or column fails closed with
:class:`~repo_ready.sql_schema_model_l23_c02.SchemaValidationError` before any
SQL is planned.

:func:`diff_schemas` returns a :class:`SchemaDiff` listing table adds/drops,
column adds/drops/type/nullability/default changes, index adds/drops/changes
and constraint adds/drops/changes, each sorted by name.

:func:`plan_migration` turns the diff into a :class:`MigrationPlan`: an ordered
tuple of :class:`MigrationOperation` records.  Every operation carries a risk
level from :data:`RISK_LEVELS`:

``safe``
    Metadata-only or lossless and quick: creating a table, adding a nullable
    column or one with a default, dropping ``NOT NULL``, changing a default,
    dropping an index or a constraint.
``lock_warning``
    Lossless but takes locks or scans/rewrites the table and may fail on
    existing data: building or rebuilding an index, adding a constraint,
    setting ``NOT NULL``, adding a ``NOT NULL`` column without a default,
    widening a column type.
``destructive``
    Loses data: dropping a table or a column, narrowing or otherwise
    incompatibly changing a column type.

Forward steps run in phases so every statement's prerequisites exist: drop
indexes, drop constraints (foreign keys first), create tables (without their
foreign keys), add columns, alter columns, add constraints (foreign keys
last), create/rebuild indexes, drop columns, drop tables (referencing tables
first).  Within a phase operations are sorted by table and name, so the plan
does not depend on input order.

Each lossless operation carries rollback SQL that restores the base schema;
destructive operations carry none.  :attr:`MigrationPlan.rollback_sql` is the
reversed concatenation of all rollback steps and is ``None`` unless every
operation is reversible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from repo_ready.sql_schema_model_l23_c02 import (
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
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "SAFE",
    "ColumnChange",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaDiff",
    "diff_schemas",
    "is_widening",
    "plan_migration",
    "render_migration_plan",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels, from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_RANK = {risk: i for i, risk in enumerate(RISK_LEVELS)}

#: Operation kinds, in the phase order forward SQL is emitted.
OPERATION_KINDS: tuple[str, ...] = (
    "drop_index",
    "drop_constraint",
    "create_table",
    "add_column",
    "change_column_type",
    "drop_not_null",
    "set_not_null",
    "change_column_default",
    "add_constraint",
    "create_index",
    "rebuild_index",
    "drop_column",
    "drop_table",
)
_PHASE = {
    "drop_index": 0,
    "drop_constraint": 1,
    "create_table": 2,
    "add_column": 3,
    "change_column_type": 4,
    "drop_not_null": 4,
    "set_not_null": 4,
    "change_column_default": 4,
    "add_constraint": 5,
    "create_index": 6,
    "rebuild_index": 6,
    "drop_column": 7,
    "drop_table": 8,
}


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnChange:
    """A column present on both sides whose definition differs."""

    table: str
    before: Column
    after: Column

    @property
    def name(self) -> str:
        return self.after.name

    @property
    def type_changed(self) -> bool:
        return self.before.type != self.after.type

    @property
    def nullability_changed(self) -> bool:
        return self.before.nullable != self.after.nullable

    @property
    def default_changed(self) -> bool:
        return self.before.default != self.after.default


@dataclass(frozen=True)
class SchemaDiff:
    """Structural differences between a base and a target schema."""

    added_tables: tuple[Table, ...] = ()
    dropped_tables: tuple[Table, ...] = ()
    added_columns: tuple[tuple[str, Column], ...] = ()
    dropped_columns: tuple[tuple[str, Column], ...] = ()
    changed_columns: tuple[ColumnChange, ...] = ()
    added_indexes: tuple[Index, ...] = ()
    dropped_indexes: tuple[Index, ...] = ()
    changed_indexes: tuple[tuple[Index, Index], ...] = ()
    added_constraints: tuple[tuple[str, Constraint], ...] = ()
    dropped_constraints: tuple[tuple[str, Constraint], ...] = ()
    changed_constraints: tuple[tuple[str, Constraint, Constraint], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(getattr(self, f) for f in self.__dataclass_fields__)

    @property
    def type_changes(self) -> tuple[ColumnChange, ...]:
        return tuple(c for c in self.changed_columns if c.type_changed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_tables": [t.name for t in self.added_tables],
            "dropped_tables": [t.name for t in self.dropped_tables],
            "added_columns": [f"{t}.{c.name}" for t, c in self.added_columns],
            "dropped_columns": [f"{t}.{c.name}" for t, c in self.dropped_columns],
            "changed_columns": [
                {
                    "column": f"{c.table}.{c.name}",
                    "before": c.before.to_dict(),
                    "after": c.after.to_dict(),
                }
                for c in self.changed_columns
            ],
            "added_indexes": [i.name for i in self.added_indexes],
            "dropped_indexes": [i.name for i in self.dropped_indexes],
            "changed_indexes": [new.name for _, new in self.changed_indexes],
            "added_constraints": [f"{t}.{c.name}" for t, c in self.added_constraints],
            "dropped_constraints": [f"{t}.{c.name}" for t, c in self.dropped_constraints],
            "changed_constraints": [f"{t}.{new.name}" for t, _, new in self.changed_constraints],
        }


def _coerce(schema: Schema | str, side: str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    if isinstance(schema, Schema):
        validate_schema(schema)
        return schema
    raise TypeError(f"{side} must be a Schema or a DDL string, not {type(schema).__name__}")


def diff_schemas(base: Schema | str, target: Schema | str) -> SchemaDiff:
    """Compare two schemas; the result is sorted and input-order independent."""
    base_s = _coerce(base, "base")
    target_s = _coerce(target, "target")
    base_tables = {t.name: t for t in base_s.tables}
    target_tables = {t.name: t for t in target_s.tables}

    added_tables = tuple(target_tables[n] for n in sorted(target_tables.keys() - base_tables.keys()))
    dropped_tables = tuple(base_tables[n] for n in sorted(base_tables.keys() - target_tables.keys()))

    added_columns: list[tuple[str, Column]] = []
    dropped_columns: list[tuple[str, Column]] = []
    changed_columns: list[ColumnChange] = []
    added_cons: list[tuple[str, Constraint]] = []
    dropped_cons: list[tuple[str, Constraint]] = []
    changed_cons: list[tuple[str, Constraint, Constraint]] = []

    for name in sorted(base_tables.keys() & target_tables.keys()):
        old, new = base_tables[name], target_tables[name]
        old_cols = {c.name: c for c in old.columns}
        new_cols = {c.name: c for c in new.columns}
        for col in new.columns:
            if col.name not in old_cols:
                added_columns.append((name, col))
        for col_name in sorted(old_cols.keys() - new_cols.keys()):
            dropped_columns.append((name, old_cols[col_name]))
        for col_name in sorted(old_cols.keys() & new_cols.keys()):
            if old_cols[col_name] != new_cols[col_name]:
                changed_columns.append(ColumnChange(name, old_cols[col_name], new_cols[col_name]))
        old_cons = {c.name: c for c in old.constraints}
        new_cons = {c.name: c for c in new.constraints}
        for con_name in sorted(new_cons.keys() - old_cons.keys()):
            added_cons.append((name, new_cons[con_name]))
        for con_name in sorted(old_cons.keys() - new_cons.keys()):
            dropped_cons.append((name, old_cons[con_name]))
        for con_name in sorted(old_cons.keys() & new_cons.keys()):
            if old_cons[con_name] != new_cons[con_name]:
                changed_cons.append((name, old_cons[con_name], new_cons[con_name]))

    base_idx = {i.name: i for i in base_s.indexes}
    target_idx = {i.name: i for i in target_s.indexes}
    added_indexes = tuple(target_idx[n] for n in sorted(target_idx.keys() - base_idx.keys()))
    # Indexes of dropped tables disappear with the table.
    dropped_indexes = tuple(
        base_idx[n] for n in sorted(base_idx.keys() - target_idx.keys()) if base_idx[n].table in target_tables
    )
    changed_indexes = tuple(
        (base_idx[n], target_idx[n]) for n in sorted(base_idx.keys() & target_idx.keys()) if base_idx[n] != target_idx[n]
    )

    return SchemaDiff(
        added_tables=added_tables,
        dropped_tables=dropped_tables,
        added_columns=tuple(added_columns),
        dropped_columns=tuple(dropped_columns),
        changed_columns=tuple(changed_columns),
        added_indexes=added_indexes,
        dropped_indexes=dropped_indexes,
        changed_indexes=changed_indexes,
        added_constraints=tuple(added_cons),
        dropped_constraints=tuple(dropped_cons),
        changed_constraints=tuple(changed_cons),
    )


# --------------------------------------------------------------------------
# Type widening
# --------------------------------------------------------------------------

_INT_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TEXTUAL = ("VARCHAR", "CHAR", "TEXT")
_SHAPE = re.compile(r"([A-Z ]+?)(?:\((\d+)(?:,(\d+))?\))?\Z")


def _split_type(type_name: str) -> tuple[str, int | None, int | None] | None:
    m = _SHAPE.match(type_name)
    if not m:
        return None
    p = int(m.group(2)) if m.group(2) else None
    s = int(m.group(3)) if m.group(3) else None
    return m.group(1), p, s


def is_widening(before: str, after: str) -> bool:
    """True when every value of type ``before`` fits ``after`` unchanged."""
    if before == after:
        return True
    a, b = _split_type(before), _split_type(after)
    if a is None or b is None:
        return False
    (base_a, pa, sa), (base_b, pb, sb) = a, b
    if base_a in _INT_RANK and base_b in _INT_RANK:
        return _INT_RANK[base_b] >= _INT_RANK[base_a]
    if base_a in _FLOAT_RANK and base_b in _FLOAT_RANK:
        return _FLOAT_RANK[base_b] >= _FLOAT_RANK[base_a]
    if base_a in _INT_RANK and base_b == "NUMERIC":
        if pb is None:
            return True
        digits = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}[base_a]
        return pb - (sb or 0) >= digits
    if base_a == "NUMERIC" and base_b == "NUMERIC":
        if pb is None:
            return True
        if pa is None:
            return False
        return (sb or 0) >= (sa or 0) and pb - (sb or 0) >= pa - (sa or 0)
    if base_a == "VARCHAR" and base_b == "VARCHAR":
        return pb is None or (pa is not None and pb >= pa)
    if base_a in ("VARCHAR", "CHAR") and base_b == "TEXT":
        return True
    return False


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrationOperation:
    """One planned change with its forward and (if lossless) rollback SQL."""

    kind: str
    table: str
    name: str
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    detail: str = ""

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reversible": self.reversible,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MigrationPlan:
    """An ordered, risk-classified migration between two schemas."""

    operations: tuple[MigrationOperation, ...]
    diff: SchemaDiff

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        if not self.reversible:
            return None
        return tuple(sql for op in reversed(self.operations) for sql in (op.rollback_sql or ()))

    @property
    def max_risk(self) -> str:
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=_RISK_RANK.__getitem__)

    @property
    def risk_counts(self) -> dict[str, int]:
        counts = {risk: 0 for risk in RISK_LEVELS}
        for op in self.operations:
            counts[op.risk] += 1
        return counts

    @property
    def is_empty(self) -> bool:
        return not self.operations

    def to_dict(self) -> dict[str, Any]:
        return {
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reversible": self.reversible,
            "max_risk": self.max_risk,
            "risk_counts": self.risk_counts,
        }


def _alter(table: str, action: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {action};"


def _add_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"ADD {con.definition_sql()}")


def _drop_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_ident(con.name)}")


def _add_constraint_op(table: str, con: Constraint, detail: str = "") -> MigrationOperation:
    return MigrationOperation(
        kind="add_constraint",
        table=table,
        name=con.name,
        risk=LOCK_WARNING,
        forward_sql=(_add_constraint_sql(table, con),),
        rollback_sql=(_drop_constraint_sql(table, con),),
        detail=detail or f"add {con.kind.replace('_', ' ')} constraint; validates existing rows under lock",
    )


def _drop_constraint_op(table: str, con: Constraint, detail: str = "") -> MigrationOperation:
    return MigrationOperation(
        kind="drop_constraint",
        table=table,
        name=con.name,
        risk=SAFE,
        forward_sql=(_drop_constraint_sql(table, con),),
        rollback_sql=(_add_constraint_sql(table, con),),
        detail=detail or f"drop {con.kind.replace('_', ' ')} constraint",
    )


def _column_ops(change: ColumnChange) -> list[MigrationOperation]:
    table, col = change.table, quote_ident(change.name)
    before, after = change.before, change.after
    ops: list[MigrationOperation] = []
    if change.type_changed:
        widening = is_widening(before.type, after.type)
        ops.append(
            MigrationOperation(
                kind="change_column_type",
                table=table,
                name=change.name,
                risk=LOCK_WARNING if widening else DESTRUCTIVE,
                forward_sql=(_alter(table, f"ALTER COLUMN {col} TYPE {after.type}"),),
                rollback_sql=(_alter(table, f"ALTER COLUMN {col} TYPE {before.type}"),) if widening else None,
                detail=(
                    f"widen {before.type} -> {after.type}; rewrites the table under lock"
                    if widening
                    else f"narrow or incompatible {before.type} -> {after.type}; values may be truncated or lost"
                ),
            )
        )
    if change.nullability_changed:
        set_nn = (_alter(table, f"ALTER COLUMN {col} SET NOT NULL"),)
        drop_nn = (_alter(table, f"ALTER COLUMN {col} DROP NOT NULL"),)
        if after.nullable:
            ops.append(MigrationOperation("drop_not_null", table, change.name, SAFE, drop_nn, set_nn, "allow NULLs"))
        else:
            ops.append(
                MigrationOperation(
                    "set_not_null",
                    table,
                    change.name,
                    LOCK_WARNING,
                    set_nn,
                    drop_nn,
                    "scans the table under lock; fails if NULLs exist",
                )
            )
    if change.default_changed:

        def default_sql(default: str | None) -> str:
            if default is None:
                return _alter(table, f"ALTER COLUMN {col} DROP DEFAULT")
            return _alter(table, f"ALTER COLUMN {col} SET DEFAULT {default}")

        ops.append(
            MigrationOperation(
                "change_column_default",
                table,
                change.name,
                SAFE,
                (default_sql(after.default),),
                (default_sql(before.default),),
                f"default {before.default!s} -> {after.default!s}",
            )
        )
    return ops


def _drop_table_order(tables: tuple[Table, ...]) -> tuple[list[str], list[tuple[str, Constraint]]]:
    """Order dropped tables referencing-first; return FKs to drop to break cycles."""
    names = {t.name for t in tables}
    by_name = {t.name: t for t in tables}
    # referenced_by[x] = dropped tables (other than x) still holding an FK to x
    referenced_by: dict[str, set[str]] = {n: set() for n in names}
    for t in tables:
        for fk in t.foreign_keys:
            if fk.ref_table in names and fk.ref_table != t.name:
                referenced_by[fk.ref_table].add(t.name)
    order: list[str] = []
    cycle_fks: list[tuple[str, Constraint]] = []
    remaining = set(names)
    while remaining:
        ready = sorted(n for n in remaining if not (referenced_by[n] & remaining))
        if not ready:
            victim = min(remaining)
            for ref in sorted(referenced_by[victim] & remaining):
                for fk in by_name[ref].foreign_keys:
                    if fk.ref_table == victim:
                        cycle_fks.append((ref, fk))
            referenced_by[victim] = set()
            ready = [victim]
        for n in ready:
            order.append(n)
            remaining.discard(n)
    return order, cycle_fks


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan ordered forward and rollback SQL that turns ``base`` into ``target``."""
    base_s = _coerce(base, "base")
    target_s = _coerce(target, "target")
    diff = diff_schemas(base_s, target_s)
    ops: list[MigrationOperation] = []

    for idx in diff.dropped_indexes:
        ops.append(
            MigrationOperation("drop_index", idx.table, idx.name, SAFE, (idx.drop_sql(),), (idx.create_sql(),), "drop index")
        )
    for table, con in diff.dropped_constraints:
        ops.append(_drop_constraint_op(table, con))
    for table, old, new in diff.changed_constraints:
        ops.append(_drop_constraint_op(table, old, "drop changed constraint before re-adding it"))
        ops.append(_add_constraint_op(table, new, "re-add changed constraint; validates existing rows under lock"))

    for tbl in diff.added_tables:
        ops.append(
            MigrationOperation(
                "create_table",
                tbl.name,
                tbl.name,
                SAFE,
                (tbl.create_sql(include_foreign_keys=False),),
                (f"DROP TABLE {quote_ident(tbl.name)};",),
                "create new table",
            )
        )
        for fk in tbl.foreign_keys:
            ops.append(
                MigrationOperation(
                    "add_constraint",
                    tbl.name,
                    fk.name,
                    SAFE,
                    (_add_constraint_sql(tbl.name, fk),),
                    (_drop_constraint_sql(tbl.name, fk),),
                    "add foreign key to new (empty) table",
                )
            )
        for idx in target_s.indexes_for(tbl.name):
            ops.append(
                MigrationOperation(
                    "create_index",
                    idx.table,
                    idx.name,
                    SAFE,
                    (idx.create_sql(),),
                    (idx.drop_sql(),),
                    "index on new (empty) table",
                )
            )

    for table, col in diff.added_columns:
        no_default_nn = not col.nullable and col.default is None
        ops.append(
            MigrationOperation(
                "add_column",
                table,
                col.name,
                LOCK_WARNING if no_default_nn else SAFE,
                (_alter(table, f"ADD COLUMN {col.definition_sql()}"),),
                (_alter(table, f"DROP COLUMN {quote_ident(col.name)}"),),
                "NOT NULL without DEFAULT; fails on a non-empty table" if no_default_nn else "add column",
            )
        )
    for change in diff.changed_columns:
        ops.extend(_column_ops(change))
    for table, con in diff.added_constraints:
        ops.append(_add_constraint_op(table, con))

    added_table_names = {t.name for t in diff.added_tables}
    for idx in diff.added_indexes:
        if idx.table in added_table_names:
            continue
        ops.append(
            MigrationOperation(
                "create_index",
                idx.table,
                idx.name,
                LOCK_WARNING,
                (idx.create_sql(),),
                (idx.drop_sql(),),
                "builds index; blocks writes while building",
            )
        )
    for old, new in diff.changed_indexes:
        ops.append(
            MigrationOperation(
                "rebuild_index",
                new.table,
                new.name,
                LOCK_WARNING,
                (old.drop_sql(), new.create_sql()),
                (new.drop_sql(), old.create_sql()),
                "definition changed; drops and rebuilds index",
            )
        )

    for table, col in diff.dropped_columns:
        ops.append(
            MigrationOperation(
                "drop_column",
                table,
                col.name,
                DESTRUCTIVE,
                (_alter(table, f"DROP COLUMN {quote_ident(col.name)}"),),
                None,
                "column data is lost",
            )
        )

    drop_order, cycle_fks = _drop_table_order(diff.dropped_tables)
    for table, fk in cycle_fks:
        ops.append(_drop_constraint_op(table, fk, "break foreign-key cycle between dropped tables"))
    by_name = {t.name: t for t in diff.dropped_tables}
    drop_ops = [
        MigrationOperation(
            "drop_table",
            name,
            name,
            DESTRUCTIVE,
            (f"DROP TABLE {quote_ident(name)};",),
            None,
            "table and its data are lost",
        )
        for name in drop_order
        if name in by_name
    ]

    def sort_key(op: MigrationOperation) -> tuple[Any, ...]:
        fk_rank = 0
        if op.kind in ("drop_constraint", "add_constraint"):
            con = _find_constraint(base_s, target_s, op.table, op.name)
            is_fk = con is not None and con.kind == FOREIGN_KEY
            # Drop foreign keys first; add them last.
            fk_rank = (0 if is_fk else 1) if op.kind == "drop_constraint" else (1 if is_fk else 0)
        group = 0
        if op.kind in ("create_table", "add_constraint", "create_index") and op.table in added_table_names:
            group = 0 if op.kind == "create_table" else 1
        return (_PHASE[op.kind], fk_rank, group, op.table, op.name, op.forward_sql)

    ordered = sorted(ops, key=sort_key)
    return MigrationPlan(operations=tuple(ordered + drop_ops), diff=diff)


def _find_constraint(base: Schema, target: Schema, table: str, name: str) -> Constraint | None:
    for schema in (target, base):
        tbl = schema.table(table)
        if tbl is not None:
            con = tbl.constraint(name)
            if con is not None:
                return con
    return None


def render_migration_plan(plan: MigrationPlan) -> str:
    """Render a plan as an annotated SQL script with a rollback section."""
    lines = [
        f"-- migration plan: {len(plan.operations)} operation(s), max risk {plan.max_risk}",
        "-- forward",
    ]
    for op in plan.operations:
        lines.append(f"-- [{op.risk}] {op.kind} {op.table}.{op.name}: {op.detail}".rstrip())
        lines.extend(op.forward_sql)
    lines.append("-- rollback")
    rollback = plan.rollback_sql
    if rollback is None:
        for op in plan.irreversible_operations:
            lines.append(f"-- irreversible: {op.kind} {op.table}.{op.name}")
    else:
        lines.extend(rollback)
    return "\n".join(lines) + "\n"
