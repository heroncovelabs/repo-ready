"""Deterministic schema diff and safe migration/rollback planner.

:func:`plan_migration` compares a *base* schema with a *target* schema (both
:class:`~repo_ready.sql_schema_model_l23_b02.Schema`, or DDL text parsed with
:func:`parse_schema`) and returns a :class:`MigrationPlan`.

Detected changes: table adds and drops, column adds, drops, type changes and
nullability changes, and index adds, drops and rebuilds (an index whose
definition changed is planned as a drop followed by a create).  Foreign keys
and check constraints are validated by the model but not diffed.

Every operation carries a risk level (:data:`RISK_LEVELS`):

``safe``
    Additive or metadata-only change: create table, add nullable or defaulted
    column, drop NOT NULL, drop index.
``lock_warning``
    Change that takes locks or rewrites/scans data: add NOT NULL column without
    default, alter column type, set NOT NULL, create index.
``destructive``
    Change that discards schema or data: drop table, drop column.

Forward SQL runs in phase order: create tables (dependencies first), add
columns, alter columns, drop indexes, create indexes, drop columns, drop
tables.  Rollback SQL is emitted only for operations whose undo is lossless
(``reversible`` True) and runs in the reverse order of the forward steps.
Operations that are not lossless (dropping tables or columns, type changes,
re-adding NOT NULL) have ``rollback_sql`` of ``None`` and make the plan
``reversible`` False.

Invalid input raises :class:`~repo_ready.sql_schema_model_l23_b02.SchemaValidationError`
(duplicate names, invalid foreign keys, cyclic table dependencies) or
:class:`TypeError` for wrong argument types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .sql_schema_model_l23_b02 import (
    Column,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
    validate_schema,
)

__all__ = [
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "MigrationPlan",
    "PlannedOperation",
    "plan_migration",
    "render_create_index",
    "render_create_table",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

#: Operation kinds in forward execution phase order.
OPERATION_KINDS: tuple[str, ...] = (
    "create_table",
    "add_column",
    "alter_column_type",
    "set_column_nullable",
    "drop_index",
    "create_index",
    "drop_column",
    "drop_table",
)

_PHASE = {kind: index for index, kind in enumerate(OPERATION_KINDS)}
_RISK_ORDER = {level: index for index, level in enumerate(RISK_LEVELS)}


@dataclass(frozen=True)
class PlannedOperation:
    """One schema change.

    ``rollback_sql`` is ``None`` when the undo would not be lossless, in which
    case ``reversible`` is False.
    """

    index: int
    kind: str
    table: str
    risk: str
    reversible: bool
    forward_sql: str
    rollback_sql: str | None
    subject: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "table": self.table,
            "subject": self.subject,
            "risk": self.risk,
            "reversible": self.reversible,
            "forward_sql": self.forward_sql,
            "rollback_sql": self.rollback_sql,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered operations plus aggregate risk and rollback information."""

    operations: tuple[PlannedOperation, ...] = ()
    risk: str = SAFE
    reversible: bool = True
    forward_sql: tuple[str, ...] = field(default=())
    rollback_sql: tuple[str, ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        return not self.operations

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk": self.risk,
            "reversible": self.reversible,
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
        }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _qlist(names: tuple[str, ...] | list[str]) -> str:
    return ", ".join(_q(n) for n in names)


def _column_sql(col: Column) -> str:
    parts = [_q(col.name), col.type]
    if not col.nullable:
        parts.append("NOT NULL")
    if col.default is not None:
        parts.append("DEFAULT " + col.default)
    return " ".join(parts)


def _index_sql(idx: Index) -> str:
    unique = "UNIQUE " if idx.unique else ""
    return f"CREATE {unique}INDEX {_q(idx.name)} ON {_q(idx.table)} ({_qlist(idx.columns)})"


def render_create_index(idx: Index) -> str:
    """Return the ``CREATE [UNIQUE] INDEX`` statement for ``idx``."""
    return _index_sql(idx)


def render_create_table(table: Table) -> str:
    """Return a ``CREATE TABLE`` statement for ``table`` including its constraints."""
    items = [_column_sql(c) for c in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY ({_qlist(table.primary_key)})")
    for key in table.unique_constraints:
        items.append(f"UNIQUE ({_qlist(key)})")
    for fk in table.foreign_keys:
        ref = f" ({_qlist(fk.ref_columns)})" if fk.ref_columns else ""
        items.append(f"FOREIGN KEY ({_qlist(fk.columns)}) REFERENCES {_q(fk.ref_table)}{ref}")
    for check in table.checks:
        items.append(f"CHECK {check}")
    return f"CREATE TABLE {_q(table.name)} (" + ", ".join(items) + ")"


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------

def _as_schema(value: Any, label: str) -> Schema:
    if isinstance(value, str):
        return parse_schema(value)
    if isinstance(value, Schema):
        return validate_schema(value)
    raise TypeError(f"{label} must be a Schema or DDL text, not {type(value).__name__}")


def _creation_order(tables: list[Table]) -> list[Table]:
    """Order tables so referenced tables come before referencing ones; ties by name."""
    by_name = {t.name: t for t in tables}
    remaining = set(by_name)
    ordered: list[Table] = []
    while remaining:
        ready = sorted(
            name for name in remaining
            if all(fk.ref_table not in remaining or fk.ref_table == name
                   for fk in by_name[name].foreign_keys)
        )
        if not ready:
            raise SchemaValidationError(
                "invalid_foreign_key",
                "cyclic foreign key dependency among " + ", ".join(sorted(remaining)),
            )
        for name in ready:
            ordered.append(by_name[name])
            remaining.discard(name)
    return ordered


def _add_column_op(tbl: Table, col: Column) -> tuple[str, str, str | None, str, bool]:
    """Return (risk, forward SQL, rollback SQL, detail, reversible) for adding ``col``."""
    risk = SAFE if (col.nullable or col.default is not None) else LOCK_WARNING
    forward = f"ALTER TABLE {_q(tbl.name)} ADD COLUMN {_column_sql(col)}"
    rollback = f"ALTER TABLE {_q(tbl.name)} DROP COLUMN {_q(col.name)}"
    return risk, forward, rollback, f"added column {col.name}", True


def _column_ops(base_tbl: Table, tgt_tbl: Table) -> list[tuple[str, str | None, str, str, str | None, str, bool]]:
    """Return tuples (kind, column, risk, forward SQL, rollback SQL, detail, reversible)."""
    ops: list[tuple[str, str | None, str, str, str | None, str, bool]] = []
    tname = tgt_tbl.name
    base_cols = {c.name: c for c in base_tbl.columns}
    tgt_cols = {c.name: c for c in tgt_tbl.columns}
    for name in sorted(set(tgt_cols) - set(base_cols)):
        col = tgt_cols[name]
        risk, fwd, rb, detail, rev = _add_column_op(tgt_tbl, col)
        ops.append(("add_column", name, risk, fwd, rb, detail, rev))
    for name in sorted(set(base_cols) & set(tgt_cols)):
        old, new = base_cols[name], tgt_cols[name]
        if old.type != new.type:
            fwd = f"ALTER TABLE {_q(tname)} ALTER COLUMN {_q(name)} TYPE {new.type}"
            ops.append(("alter_column_type", name, LOCK_WARNING, fwd, None,
                        f"type {old.type} -> {new.type}", False))
        if old.nullable != new.nullable:
            if new.nullable:
                fwd = f"ALTER TABLE {_q(tname)} ALTER COLUMN {_q(name)} DROP NOT NULL"
                ops.append(("set_column_nullable", name, SAFE, fwd, None,
                            "column becomes nullable", False))
            else:
                fwd = f"ALTER TABLE {_q(tname)} ALTER COLUMN {_q(name)} SET NOT NULL"
                rb = f"ALTER TABLE {_q(tname)} ALTER COLUMN {_q(name)} DROP NOT NULL"
                ops.append(("set_column_nullable", name, LOCK_WARNING, fwd, rb,
                            "column becomes NOT NULL", True))
    for name in sorted(set(base_cols) - set(tgt_cols)):
        fwd = f"ALTER TABLE {_q(tname)} DROP COLUMN {_q(name)}"
        ops.append(("drop_column", name, DESTRUCTIVE, fwd, None, f"drops column {name}", False))
    return ops


def _index_ops(base: Schema, tgt: Schema) -> list[tuple[str, str, str, str, str, str | None, str, bool]]:
    """Return tuples (kind, table, index name, risk, forward, rollback, detail, reversible)."""
    base_idx = base.index_map()
    tgt_idx = tgt.index_map()
    ops = []
    for name in sorted(set(base_idx) - set(tgt_idx)):
        old = base_idx[name]
        fwd = f"DROP INDEX {_q(name)}"
        ops.append(("drop_index", old.table, name, SAFE, fwd, render_create_index(old),
                    f"drops index {name}", True))
    for name in sorted(set(tgt_idx) - set(base_idx)):
        new = tgt_idx[name]
        ops.append(("create_index", new.table, name, LOCK_WARNING, render_create_index(new),
                    f"DROP INDEX {_q(name)}", f"creates index {name}", True))
    for name in sorted(set(base_idx) & set(tgt_idx)):
        old, new = base_idx[name], tgt_idx[name]
        if old != new:
            ops.append(("drop_index", old.table, name, SAFE, f"DROP INDEX {_q(name)}",
                        render_create_index(old), f"rebuilds index {name}: drop", True))
            ops.append(("create_index", new.table, name, LOCK_WARNING, render_create_index(new),
                        f"DROP INDEX {_q(name)}", f"rebuilds index {name}: create", True))
    return ops


# ---------------------------------------------------------------------------
# Plan assembly
# ---------------------------------------------------------------------------

def _raw_operations(base: Schema, tgt: Schema) -> list[tuple[str, str, str | None, str, str, str | None, str, bool]]:
    """Return raw tuples (kind, table, subject, risk, forward, rollback, detail, reversible)."""
    raw: list[tuple[str, str, str | None, str, str, str | None, str, bool]] = []
    base_names = {t.name for t in base.tables}
    tgt_names = {t.name for t in tgt.tables}

    for tbl in _creation_order([t for t in tgt.tables if t.name not in base_names]):
        raw.append(("create_table", tbl.name, None, SAFE, render_create_table(tbl),
                    f"DROP TABLE {_q(tbl.name)}", f"creates table {tbl.name}", True))

    for name in sorted(base_names & tgt_names):
        base_tbl = base.table(name)
        tgt_tbl = tgt.table(name)
        assert base_tbl is not None and tgt_tbl is not None
        for kind, subject, risk, fwd, rb, detail, rev in _column_ops(base_tbl, tgt_tbl):
            raw.append((kind, name, subject, risk, fwd, rb, detail, rev))

    raw.extend(
        ("drop_index", table, name, risk, fwd, rb, detail, rev)
        for kind, table, name, risk, fwd, rb, detail, rev in _index_ops(base, tgt)
        if kind == "drop_index"
    )
    raw.extend(
        ("create_index", table, name, risk, fwd, rb, detail, rev)
        for kind, table, name, risk, fwd, rb, detail, rev in _index_ops(base, tgt)
        if kind == "create_index"
    )

    dropped = [t for t in base.tables if t.name not in tgt_names]
    for tbl in reversed(_creation_order(dropped)):
        raw.append(("drop_table", tbl.name, None, DESTRUCTIVE, f"DROP TABLE {_q(tbl.name)}", None,
                    f"drops table {tbl.name}", False))
    return raw


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Diff ``base`` against ``target`` and return an ordered, risk-classified plan.

    Both arguments may be :class:`Schema` objects or DDL text.  Identical
    schemas give an empty plan with risk ``safe`` and ``reversible`` True.
    """
    base_schema = _as_schema(base, "base")
    tgt_schema = _as_schema(target, "target")

    # Phase order: the drop-index/create-index raw entries already appear in
    # their group; a stable sort by phase keeps the generated order within it.
    raw = _raw_operations(base_schema, tgt_schema)
    raw.sort(key=lambda r: _PHASE[r[0]])

    operations: list[PlannedOperation] = []
    for position, (kind, table, subject, risk, fwd, rb, detail, rev) in enumerate(raw):
        operations.append(PlannedOperation(
            index=position,
            kind=kind,
            table=table,
            risk=risk,
            reversible=rev,
            forward_sql=fwd,
            rollback_sql=rb if rev else None,
            subject=subject,
            detail=detail,
        ))

    ops = tuple(operations)
    if ops:
        overall = max((op.risk for op in ops), key=lambda r: _RISK_ORDER[r])
    else:
        overall = SAFE
    reversible = all(op.reversible for op in ops)
    rollback = tuple(
        op.rollback_sql for op in reversed(ops) if op.reversible and op.rollback_sql is not None
    )
    return MigrationPlan(
        operations=ops,
        risk=overall,
        reversible=reversible,
        forward_sql=tuple(op.forward_sql for op in ops),
        rollback_sql=rollback,
    )
