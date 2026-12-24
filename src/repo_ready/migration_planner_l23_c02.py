"""Deterministic SQL schema diff engine and safe migration/rollback planner.

Pure standard library.  :func:`diff_schemas` compares a *base* and a *target*
:class:`~repo_ready.sql_schema_model_l23_c02.Schema` (or DDL text, parsed with
:func:`~repo_ready.sql_schema_model_l23_c02.parse_schema`) and returns an
ordered tuple of :class:`MigrationOperation`; :func:`plan_migration` wraps
them into a :class:`MigrationPlan` with forward SQL, rollback SQL and a
summary.

Detected changes (:data:`OPERATION_KINDS`) and their risk (:data:`RISK_LEVELS`):

========================  ===============  ===========================================
kind                      risk             rollback
========================  ===============  ===========================================
``create_table``          safe             ``DROP TABLE`` (the table is new)
``drop_table``            destructive      none: rows are lost
``add_column``            safe             ``DROP COLUMN`` (the column is new)
                          lock_warning     when ``NOT NULL`` without a default on an
                                           existing table (rewrite / fails on rows)
``drop_column``           destructive      none: values are lost
``alter_column_type``     lock_warning     back to the old type, when the change only
                                           widens (``INTEGER`` -> ``BIGINT``,
                                           ``VARCHAR(n)`` -> ``VARCHAR(m>n)``/``TEXT``)
                          destructive      none, for any narrowing or incompatible
                                           change (values may be truncated or fail)
``set_not_null``          lock_warning     ``DROP NOT NULL``
``drop_not_null``         safe             ``SET NOT NULL``
``set_default``           safe             previous default (or ``DROP DEFAULT``)
``drop_default``          safe             ``SET DEFAULT`` previous value
``add_constraint``        lock_warning     ``DROP CONSTRAINT`` (safe on a new table)
``drop_constraint``       safe             ``ADD CONSTRAINT`` previous definition
``create_index``          lock_warning     ``DROP INDEX`` (safe on a new table)
``drop_index``            lock_warning     ``CREATE INDEX`` previous definition
``rebuild_index``         lock_warning     drop the new index and recreate the old one
========================  ===============  ===========================================

A constraint or index whose definition changed under the same name becomes a
drop plus an add (``drop_constraint`` + ``add_constraint``) or a single
``rebuild_index``.

Forward steps are emitted in a fixed phase order that keeps every statement
valid when run in sequence (:data:`PHASES`): foreign keys and indexes that go
away are dropped first, then other dropped constraints, then new tables are
created (without their foreign keys), columns are added and altered, new
constraints and indexes are created, new foreign keys are added, and finally
columns and tables are dropped.  Inside a phase operations are ordered by
table name and then by column declaration order / object name, so the plan
depends only on the two schemas.

Rollback SQL runs the reversible operations' rollback statements in reverse
order.  A plan with a destructive, lossy operation is not fully reversible:
:attr:`MigrationPlan.reversible` is ``False`` and
:attr:`MigrationPlan.irreversible_operations` lists what cannot be undone.

Invalid input schemas fail closed with
:class:`~repo_ready.sql_schema_model_l23_c02.SchemaValidationError`.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
    quote_ident,
    validate_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "OPERATION_KINDS",
    "PHASES",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaValidationError",
    "diff_schemas",
    "is_widening_type_change",
    "plan_migration",
    "render_plan",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels, from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

OPERATION_KINDS: tuple[str, ...] = (
    "create_table",
    "drop_table",
    "add_column",
    "drop_column",
    "alter_column_type",
    "set_not_null",
    "drop_not_null",
    "set_default",
    "drop_default",
    "add_constraint",
    "drop_constraint",
    "create_index",
    "drop_index",
    "rebuild_index",
)

#: Forward phases, in execution order.
PHASES: tuple[str, ...] = (
    "drop_foreign_keys",
    "drop_indexes",
    "drop_constraints",
    "create_tables",
    "add_columns",
    "alter_columns",
    "add_constraints",
    "create_indexes",
    "add_foreign_keys",
    "drop_columns",
    "drop_tables",
)


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change with its forward SQL, rollback SQL and risk level."""

    kind: str
    table: str
    target: str
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    reason: str
    phase: str
    details: tuple[tuple[str, Any], ...] = ()

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "target": self.target,
            "risk": self.risk,
            "phase": self.phase,
            "reason": self.reason,
            "reversible": self.reversible,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "details": {k: v for k, v in self.details},
        }


@dataclass(frozen=True)
class MigrationPlan:
    base: Schema
    target: Schema
    operations: tuple[MigrationOperation, ...] = field(default_factory=tuple)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(stmt for op in self.operations for stmt in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of every reversible operation, newest first."""
        return tuple(stmt for op in reversed(self.operations) if op.rollback_sql for stmt in op.rollback_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def is_empty(self) -> bool:
        return not self.operations

    @property
    def max_risk(self) -> str:
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index)

    def operations_by_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        if risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level: {risk!r}")
        return tuple(op for op in self.operations if op.risk == risk)

    def summary(self) -> dict[str, int]:
        counts = {risk: 0 for risk in RISK_LEVELS}
        for op in self.operations:
            counts[op.risk] += 1
        return counts

    def forward_script(self) -> str:
        return "".join(f"{stmt};\n" for stmt in self.forward_sql)

    def rollback_script(self) -> str:
        return "".join(f"{stmt};\n" for stmt in self.rollback_sql)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "reversible": self.reversible,
            "max_risk": self.max_risk,
            "summary": self.summary(),
            "irreversible": [f"{op.kind}:{op.target}" for op in self.irreversible_operations],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @property
    def digest(self) -> str:
        """SHA-256 over the canonical JSON form: identical inputs give identical digests."""
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- type widening

_INT_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_SERIAL_RANK = {"SMALLSERIAL": 0, "SERIAL": 1, "BIGSERIAL": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TYPE_RE = re.compile(r"([A-Z ]+?)(?:\((\d+)(?:,(\d+))?\))?\Z")


def _split_type(data_type: str) -> tuple[str, int | None, int | None] | None:
    match = _TYPE_RE.match(data_type)
    if not match:
        return None
    a = int(match.group(2)) if match.group(2) else None
    b = int(match.group(3)) if match.group(3) else None
    return match.group(1).strip(), a, b


def is_widening_type_change(old: str, new: str) -> bool:
    """Whether every value of type ``old`` is representable, unchanged, in type ``new``."""
    if old == new:
        return True
    a, b = _split_type(old), _split_type(new)
    if a is None or b is None:
        return False
    (ob, on, os_), (nb, nn, ns) = a, b
    for ranks in (_INT_RANK, _SERIAL_RANK, _FLOAT_RANK):
        if ob in ranks and nb in ranks:
            return ranks[nb] > ranks[ob]
    if ob in ("SMALLINT", "INTEGER") and nb == "DOUBLE PRECISION":
        return True
    if ob == "SMALLINT" and nb == "REAL":
        return True
    if ob in ("VARCHAR", "CHAR", "TEXT") and nb == "TEXT":
        return ob != "CHAR"  # CHAR pads, so the stored text differs
    if ob == "VARCHAR" and nb == "VARCHAR":
        if nn is None:
            return True
        return on is not None and nn >= on
    if ob == "NUMERIC" and nb == "NUMERIC":
        if nn is None:
            return True
        if on is None:
            return False
        osc, nsc = os_ or 0, ns or 0
        return nsc >= osc and nn - nsc >= on - osc
    if ob in _INT_RANK and nb == "NUMERIC":
        if nn is None:
            return True
        digits = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}[ob]
        return nn - (ns or 0) >= digits
    if ob == "TIMESTAMP" and nb == "TIMESTAMP WITH TIME ZONE":
        return False  # reinterpreted in the session time zone
    return False


# --------------------------------------------------------------------------- SQL helpers


def _q(name: str) -> str:
    return quote_ident(name)


def _alter(table: str, action: str) -> str:
    return f"ALTER TABLE {_q(table)} {action}"


def _add_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"ADD {con.to_sql()}")


def _drop_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {_q(con.name)}")


def _drop_index_sql(idx: Index) -> str:
    return f"DROP INDEX {_q(idx.name)}"


# --------------------------------------------------------------------------- diff


def _coerce(schema: Schema | str, label: str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    if isinstance(schema, Schema):
        return validate_schema(schema)
    raise TypeError(f"{label} must be a Schema or DDL str, not {type(schema).__name__}")


class _Builder:
    def __init__(self) -> None:
        self.ops: dict[str, list[tuple[tuple[Any, ...], MigrationOperation]]] = {p: [] for p in PHASES}

    def add(
        self,
        phase: str,
        sort_key: tuple[Any, ...],
        kind: str,
        table: str,
        target: str,
        risk: str,
        forward: tuple[str, ...],
        rollback: tuple[str, ...] | None,
        reason: str,
        **details: Any,
    ) -> None:
        op = MigrationOperation(
            kind, table, target, risk, forward, rollback, reason, phase, tuple(sorted(details.items()))
        )
        self.ops[phase].append((sort_key, op))

    def result(self) -> tuple[MigrationOperation, ...]:
        out: list[MigrationOperation] = []
        for phase in PHASES:
            out.extend(op for _, op in sorted(self.ops[phase], key=lambda item: item[0]))
        return tuple(out)


def _table_order(tables: list[Table], *, dependencies_first: bool) -> list[Table]:
    """Order tables so referenced tables come first (or last); cycles fall back to name order."""
    names = {t.name for t in tables}
    deps = {t.name: {fk.ref_table for fk in t.foreign_keys if fk.ref_table in names and fk.ref_table != t.name} for t in tables}
    by_name = {t.name: t for t in tables}
    ordered: list[str] = []
    remaining = sorted(names)
    while remaining:
        ready = [n for n in remaining if not (deps[n] - set(ordered))]
        pick = ready[0] if ready else remaining[0]
        ordered.append(pick)
        remaining.remove(pick)
    if not dependencies_first:
        ordered.reverse()
    return [by_name[n] for n in ordered]


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[MigrationOperation, ...]:
    """Ordered operations that turn ``base`` into ``target``."""
    old = _coerce(base, "base")
    new = _coerce(target, "target")
    b = _Builder()
    old_tables = {t.name: t for t in old.tables}
    new_tables = {t.name: t for t in new.tables}
    created = sorted(set(new_tables) - set(old_tables))
    dropped = sorted(set(old_tables) - set(new_tables))
    kept = sorted(set(old_tables) & set(new_tables))

    # ---- new tables (foreign keys added afterwards, so creation order never matters)
    for pos, tbl in enumerate(_table_order([new_tables[n] for n in created], dependencies_first=True)):
        b.add(
            "create_tables", (pos,), "create_table", tbl.name, tbl.name, SAFE,
            (tbl.to_sql(include_foreign_keys=False),), (f"DROP TABLE {_q(tbl.name)}",),
            "new table", columns=len(tbl.columns),
        )
        for fk in tbl.foreign_keys:
            b.add(
                "add_foreign_keys", (tbl.name, fk.name), "add_constraint", tbl.name, fk.name, SAFE,
                (_add_constraint_sql(tbl.name, fk),), (_drop_constraint_sql(tbl.name, fk),),
                "foreign key on a new, empty table", constraint_kind=fk.kind,
            )

    # ---- dropped tables
    drop_order = _table_order([old_tables[n] for n in dropped], dependencies_first=False)
    drop_pos = {tbl.name: pos for pos, tbl in enumerate(drop_order)}
    for pos, tbl in enumerate(drop_order):
        b.add(
            "drop_tables", (pos,), "drop_table", tbl.name, tbl.name, DESTRUCTIVE,
            (f"DROP TABLE {_q(tbl.name)}",), None,
            "dropping a table deletes all of its rows", columns=len(tbl.columns),
        )
        for fk in tbl.foreign_keys:
            # Only a dependency cycle leaves a referenced table to be dropped first.
            if fk.ref_table in drop_pos and drop_pos[fk.ref_table] < pos:
                b.add(
                    "drop_foreign_keys", (tbl.name, fk.name), "drop_constraint", tbl.name, fk.name, SAFE,
                    (_drop_constraint_sql(tbl.name, fk),), (_add_constraint_sql(tbl.name, fk),),
                    "breaks a foreign key cycle between dropped tables", constraint_kind=fk.kind,
                )

    # ---- kept tables: columns and constraints
    for name in kept:
        _diff_table(b, old_tables[name], new_tables[name])

    # ---- indexes
    old_idx = {i.name: i for i in old.indexes}
    new_idx = {i.name: i for i in new.indexes}
    for iname in sorted(set(old_idx) | set(new_idx)):
        before, after = old_idx.get(iname), new_idx.get(iname)
        if before == after:
            continue
        if after is None:
            assert before is not None
            if before.table in dropped:
                continue  # goes away with its table
            b.add(
                "drop_indexes", (before.table, iname), "drop_index", before.table, iname, LOCK_WARNING,
                (_drop_index_sql(before),), (before.to_sql(),),
                "queries relying on the index may slow down; recreating it locks writes",
            )
        elif before is None:
            on_new = after.table in created
            b.add(
                "create_indexes", (after.table, iname), "create_index", after.table, iname,
                SAFE if on_new else LOCK_WARNING,
                (after.to_sql(),), (_drop_index_sql(after),),
                "index on a new, empty table" if on_new else "building an index blocks writes on the table",
                unique=after.unique,
            )
        elif before.table in dropped:
            b.add(
                "create_indexes", (after.table, iname), "create_index", after.table, iname,
                SAFE if after.table in created else LOCK_WARNING,
                (after.to_sql(),), (_drop_index_sql(after),),
                "index moved to another table", unique=after.unique,
            )
        else:
            changed = sorted(
                key for key in ("table", "columns", "unique", "method", "where")
                if getattr(before, key) != getattr(after, key)
            )
            b.add(
                "create_indexes", (after.table, iname), "rebuild_index", after.table, iname, LOCK_WARNING,
                (_drop_index_sql(before), after.to_sql()), (_drop_index_sql(after), before.to_sql()),
                "index definition changed; it is dropped and rebuilt, blocking writes",
                changed=tuple(changed),
            )
    return b.result()


def _diff_table(b: _Builder, old: Table, new: Table) -> None:
    t = new.name
    old_cols = {c.name: c for c in old.columns}
    new_cols = {c.name: c for c in new.columns}

    for pos, col in enumerate(new.columns):
        before = old_cols.get(col.name)
        if before is None:
            risky = not col.nullable and col.default is None
            b.add(
                "add_columns", (t, pos), "add_column", t, col.name, LOCK_WARNING if risky else SAFE,
                (_alter(t, f"ADD COLUMN {col.to_sql()}"),), (_alter(t, f"DROP COLUMN {_q(col.name)}"),),
                "NOT NULL column without a default fails on existing rows and rewrites the table"
                if risky else "additive nullable or defaulted column",
                data_type=col.data_type,
            )
            continue
        _diff_column(b, t, pos, before, col)

    for pos, col in enumerate(old.columns):
        if col.name not in new_cols:
            b.add(
                "drop_columns", (t, pos), "drop_column", t, col.name, DESTRUCTIVE,
                (_alter(t, f"DROP COLUMN {_q(col.name)}"),), None,
                "dropping a column deletes its values", data_type=col.data_type,
            )

    old_cons = {c.name: c for c in old.constraints}
    new_cons = {c.name: c for c in new.constraints}
    for cname in sorted(set(old_cons) | set(new_cons)):
        before, after = old_cons.get(cname), new_cons.get(cname)
        if before == after:
            continue
        if before is not None:
            dropped_cols = [c for c in before.columns if c not in new_cols]
            if dropped_cols and after is None:
                continue  # removed together with its column(s)
            b.add(
                "drop_foreign_keys" if before.kind == FOREIGN_KEY else "drop_constraints",
                (t, cname), "drop_constraint", t, cname, SAFE,
                (_drop_constraint_sql(t, before),), (_add_constraint_sql(t, before),),
                "constraint removed" if after is None else "constraint definition changed",
                constraint_kind=before.kind,
            )
        if after is not None:
            b.add(
                "add_foreign_keys" if after.kind == FOREIGN_KEY else "add_constraints",
                (t, cname), "add_constraint", t, cname, LOCK_WARNING,
                (_add_constraint_sql(t, after),), (_drop_constraint_sql(t, after),),
                "validating a new constraint scans and locks the table; existing rows may violate it",
                constraint_kind=after.kind,
            )


def _diff_column(b: _Builder, t: str, pos: int, before: Column, after: Column) -> None:
    c = _q(after.name)
    if before.data_type != after.data_type:
        widening = is_widening_type_change(before.data_type, after.data_type)
        b.add(
            "alter_columns", (t, pos, 0), "alter_column_type", t, after.name,
            LOCK_WARNING if widening else DESTRUCTIVE,
            (_alter(t, f"ALTER COLUMN {c} TYPE {after.data_type}"),),
            (_alter(t, f"ALTER COLUMN {c} TYPE {before.data_type}"),) if widening else None,
            "widening type change rewrites the table under an exclusive lock"
            if widening else "narrowing or incompatible type change can truncate or reject values",
            old_type=before.data_type, new_type=after.data_type,
        )
    if before.default != after.default:
        if after.default is None:
            b.add(
                "alter_columns", (t, pos, 1), "drop_default", t, after.name, SAFE,
                (_alter(t, f"ALTER COLUMN {c} DROP DEFAULT"),),
                (_alter(t, f"ALTER COLUMN {c} SET DEFAULT {before.default}"),),
                "default removed; existing rows unchanged", old_default=before.default,
            )
        else:
            rollback = (
                _alter(t, f"ALTER COLUMN {c} DROP DEFAULT")
                if before.default is None
                else _alter(t, f"ALTER COLUMN {c} SET DEFAULT {before.default}")
            )
            b.add(
                "alter_columns", (t, pos, 1), "set_default", t, after.name, SAFE,
                (_alter(t, f"ALTER COLUMN {c} SET DEFAULT {after.default}"),), (rollback,),
                "default changed; existing rows unchanged",
                old_default=before.default, new_default=after.default,
            )
    if before.nullable != after.nullable:
        if after.nullable:
            b.add(
                "alter_columns", (t, pos, 2), "drop_not_null", t, after.name, SAFE,
                (_alter(t, f"ALTER COLUMN {c} DROP NOT NULL"),), (_alter(t, f"ALTER COLUMN {c} SET NOT NULL"),),
                "relaxing NOT NULL is metadata-only",
            )
        else:
            b.add(
                "alter_columns", (t, pos, 2), "set_not_null", t, after.name, LOCK_WARNING,
                (_alter(t, f"ALTER COLUMN {c} SET NOT NULL"),), (_alter(t, f"ALTER COLUMN {c} DROP NOT NULL"),),
                "SET NOT NULL scans the table under an exclusive lock and fails on NULL rows",
            )


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` (both validated first)."""
    old = _coerce(base, "base")
    new = _coerce(target, "target")
    return MigrationPlan(old, new, diff_schemas(old, new))


def render_plan(plan: MigrationPlan) -> str:
    """Human-readable plan: one line per operation, then forward and rollback scripts."""
    lines = [f"Migration plan: {len(plan.operations)} operation(s), max risk {plan.max_risk}"]
    for i, op in enumerate(plan.operations, 1):
        flag = "" if op.reversible else " [irreversible]"
        lines.append(f"{i:>3}. [{op.risk}] {op.kind} {op.table}.{op.target}{flag} - {op.reason}"
                     if op.target != op.table else f"{i:>3}. [{op.risk}] {op.kind} {op.table}{flag} - {op.reason}")
    lines += ["", "-- forward", plan.forward_script().rstrip("\n"), "", "-- rollback", plan.rollback_script().rstrip("\n")]
    return "\n".join(lines).rstrip() + "\n"
