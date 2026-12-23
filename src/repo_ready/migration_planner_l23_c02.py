"""Deterministic schema diff engine and safe migration / rollback planner.

Pure standard library.  Schemas come from
:mod:`repo_ready.sql_schema_model_l23_c02` (either already-built
:class:`~repo_ready.sql_schema_model_l23_c02.Schema` objects or DDL text that
is parsed and validated first, so invalid input fails closed with
:class:`~repo_ready.sql_schema_model_l23_c02.SchemaValidationError`).

:func:`diff_schemas` compares a *base* and a *target* schema and returns a
:class:`SchemaDiff` listing, in sorted order, added/dropped tables, added/
dropped/changed columns, added/dropped/changed indexes and added/dropped/
changed constraints.  Column renames are not guessed: a renamed column shows
up as a drop plus an add.

:func:`plan_migration` turns that diff into a :class:`MigrationPlan` of
:class:`MigrationOperation` objects.  Every operation carries:

- ``risk`` — one of :data:`RISK_LEVELS`:

  ``safe``
      metadata-only or applied to an empty, newly created table;
  ``lock_warning``
      takes a heavy lock, rewrites or scans the table (index builds on
      existing tables, column type widening, ``SET NOT NULL``, new
      constraints on existing tables, ``NOT NULL`` columns without default);
  ``destructive``
      loses data (table drops, column drops, narrowing or incompatible type
      changes).

- ``forward_sql`` — the statements that apply the change;
- ``rollback_sql`` — the statements that undo it, or ``None`` when the
  operation cannot be undone without data loss.

Operations are emitted in a fixed phase order (:data:`PHASES`) so the
forward script is always executable: constraints and indexes that go away are
dropped first, then tables are created, columns added and altered, indexes
built, and only then are columns and tables dropped; new constraints are
added last.  Inside a phase operations are sorted by table and object name,
so the same inputs always produce byte-identical plans.  The rollback script
replays the reversible operations' ``rollback_sql`` in reverse order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

from repo_ready.sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
    quote_identifier,
    render_column,
    render_constraint,
    render_create_index,
    render_create_table,
    validate_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "SAFE",
    "RISK_LEVELS",
    "OPERATION_KINDS",
    "PHASES",
    "ColumnChange",
    "IndexChange",
    "ConstraintChange",
    "MigrationBlockedError",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaDiff",
    "SchemaValidationError",
    "classify_type_change",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

DROP_CONSTRAINT = "drop_constraint"
DROP_INDEX = "drop_index"
CREATE_TABLE = "create_table"
ADD_COLUMN = "add_column"
ALTER_COLUMN_TYPE = "alter_column_type"
ALTER_COLUMN_NULLABILITY = "alter_column_nullability"
ALTER_COLUMN_DEFAULT = "alter_column_default"
REBUILD_INDEX = "rebuild_index"
CREATE_INDEX = "create_index"
DROP_COLUMN = "drop_column"
DROP_TABLE = "drop_table"
ADD_CONSTRAINT = "add_constraint"

#: Operation kinds in execution order.
PHASES = (
    DROP_CONSTRAINT,
    DROP_INDEX,
    CREATE_TABLE,
    ADD_COLUMN,
    ALTER_COLUMN_TYPE,
    ALTER_COLUMN_NULLABILITY,
    ALTER_COLUMN_DEFAULT,
    REBUILD_INDEX,
    CREATE_INDEX,
    DROP_COLUMN,
    DROP_TABLE,
    ADD_CONSTRAINT,
)
OPERATION_KINDS = PHASES


class MigrationBlockedError(RuntimeError):
    """Raised by :func:`plan_migration` when destructive operations are refused."""

    def __init__(self, operations: tuple["MigrationOperation", ...]) -> None:
        names = ", ".join(f"{op.kind} {op.subject}" for op in operations)
        super().__init__(f"destructive operations are not allowed: {names}")
        self.operations = operations


# ---------------------------------------------------------------------------
# Diff
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnChange:
    table: str
    name: str
    old: Column
    new: Column

    @property
    def type_changed(self) -> bool:
        return self.old.type != self.new.type

    @property
    def nullability_changed(self) -> bool:
        return self.old.nullable != self.new.nullable

    @property
    def default_changed(self) -> bool:
        return self.old.default != self.new.default


@dataclass(frozen=True)
class IndexChange:
    name: str
    old: Index
    new: Index


@dataclass(frozen=True)
class ConstraintChange:
    table: str
    name: str
    old: Constraint
    new: Constraint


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
    changed_constraints: tuple[ConstraintChange, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.added_tables,
                self.dropped_tables,
                self.added_columns,
                self.dropped_columns,
                self.changed_columns,
                self.added_indexes,
                self.dropped_indexes,
                self.changed_indexes,
                self.added_constraints,
                self.dropped_constraints,
                self.changed_constraints,
            )
        )


def _coerce(schema: Schema | str, label: str) -> Schema:
    if isinstance(schema, str):
        return parse_ddl(schema)
    if isinstance(schema, Schema):
        return validate_schema(schema)
    raise TypeError(f"{label} must be a Schema or DDL text, not {type(schema).__name__}")


def diff_schemas(base: Schema | str, target: Schema | str) -> SchemaDiff:
    """Return the deterministic difference between ``base`` and ``target``."""
    base = _coerce(base, "base")
    target = _coerce(target, "target")
    base_names = set(base.table_names)
    target_names = set(target.table_names)
    added_tables = tuple(target.table(n) for n in sorted(target_names - base_names))
    dropped_tables = tuple(base.table(n) for n in sorted(base_names - target_names))

    added_cols: list[tuple[str, Column]] = []
    dropped_cols: list[tuple[str, Column]] = []
    changed_cols: list[ColumnChange] = []
    added_cons: list[tuple[str, Constraint]] = []
    dropped_cons: list[tuple[str, Constraint]] = []
    changed_cons: list[ConstraintChange] = []
    for name in sorted(base_names & target_names):
        old_t = base.table(name)
        new_t = target.table(name)
        assert old_t is not None and new_t is not None
        old_cols = {c.name: c for c in old_t.columns}
        new_cols = {c.name: c for c in new_t.columns}
        for col in new_t.columns:  # keep declaration order for additions
            if col.name not in old_cols:
                added_cols.append((name, col))
        for col_name in sorted(old_cols):
            if col_name not in new_cols:
                dropped_cols.append((name, old_cols[col_name]))
            elif old_cols[col_name] != new_cols[col_name]:
                changed_cols.append(
                    ColumnChange(name, col_name, old_cols[col_name], new_cols[col_name])
                )
        old_cons = {c.name: c for c in old_t.constraints}
        new_cons = {c.name: c for c in new_t.constraints}
        for con_name in sorted(set(old_cons) | set(new_cons)):
            if con_name not in old_cons:
                added_cons.append((name, new_cons[con_name]))
            elif con_name not in new_cons:
                dropped_cons.append((name, old_cons[con_name]))
            elif old_cons[con_name] != new_cons[con_name]:
                changed_cons.append(
                    ConstraintChange(name, con_name, old_cons[con_name], new_cons[con_name])
                )

    old_idx = {i.name: i for i in base.indexes}
    new_idx = {i.name: i for i in target.indexes}
    added_idx: list[Index] = []
    dropped_idx: list[Index] = []
    changed_idx: list[IndexChange] = []
    for idx_name in sorted(set(old_idx) | set(new_idx)):
        old = old_idx.get(idx_name)
        new = new_idx.get(idx_name)
        if old is None:
            added_idx.append(new)  # type: ignore[arg-type]
        elif new is None:
            dropped_idx.append(old)
        elif old != new:
            changed_idx.append(IndexChange(idx_name, old, new))

    return SchemaDiff(
        added_tables=added_tables,  # type: ignore[arg-type]
        dropped_tables=dropped_tables,  # type: ignore[arg-type]
        added_columns=tuple(added_cols),
        dropped_columns=tuple(dropped_cols),
        changed_columns=tuple(changed_cols),
        added_indexes=tuple(sorted(added_idx, key=lambda i: (i.table, i.name))),
        dropped_indexes=tuple(sorted(dropped_idx, key=lambda i: (i.table, i.name))),
        changed_indexes=tuple(changed_idx),
        added_constraints=tuple(added_cons),
        dropped_constraints=tuple(dropped_cons),
        changed_constraints=tuple(changed_cons),
    )


# ---------------------------------------------------------------------------
# Type change classification
# ---------------------------------------------------------------------------

_INT_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}
_TYPE_PARTS = re.compile(r"^(?P<base>[A-Z][A-Z ]*?)(?:\((?P<args>[0-9, ]+)\))?$")


def _split_type(type_: str) -> tuple[str, tuple[int, ...] | None]:
    m = _TYPE_PARTS.match(type_)
    if not m:
        return type_, None
    args = m.group("args")
    if args is None:
        return m.group("base"), None
    return m.group("base"), tuple(int(a) for a in args.split(","))


def classify_type_change(old_type: str, new_type: str) -> str:
    """Return ``"widening"`` when ``new_type`` holds every ``old_type`` value.

    Anything else (narrowing, cross-family, unknown types) is ``"lossy"``;
    identical types are ``"same"``.
    """
    if old_type == new_type:
        return "same"
    old_base, old_args = _split_type(old_type)
    new_base, new_args = _split_type(new_type)
    if old_base in _INT_RANK and new_base in _INT_RANK:
        return "widening" if _INT_RANK[new_base] >= _INT_RANK[old_base] else "lossy"
    if old_base in _INT_RANK and new_base == "NUMERIC":
        if new_args is None:
            return "widening"
        digits = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}[old_base]
        precision = new_args[0]
        scale = new_args[1] if len(new_args) > 1 else 0
        return "widening" if precision - scale >= digits else "lossy"
    if old_base in _FLOAT_RANK and new_base in _FLOAT_RANK:
        return "widening" if _FLOAT_RANK[new_base] >= _FLOAT_RANK[old_base] else "lossy"
    if old_base == "NUMERIC" and new_base == "NUMERIC":
        if new_args is None:
            return "widening"
        if old_args is None:
            return "lossy"
        op, os_ = old_args[0], (old_args[1] if len(old_args) > 1 else 0)
        np_, ns = new_args[0], (new_args[1] if len(new_args) > 1 else 0)
        return "widening" if ns >= os_ and (np_ - ns) >= (op - os_) else "lossy"
    if old_base in ("VARCHAR", "CHAR") and new_base in ("VARCHAR", "TEXT"):
        if new_base == "TEXT" or new_args is None:
            return "widening"
        if old_args is None:
            return "lossy" if old_base == "VARCHAR" else ("widening" if new_args[0] >= 1 else "lossy")
        return "widening" if new_args[0] >= old_args[0] else "lossy"
    if old_base == "CHAR" and new_base == "CHAR" and old_args and new_args:
        # CHAR pads values, so a longer CHAR changes stored values: treat as lossy.
        return "lossy"
    if old_base == "TIMESTAMP" and new_base == "TIMESTAMPTZ":
        return "lossy"
    return "lossy"


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    name: str
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    @property
    def subject(self) -> str:
        return self.table if self.name == self.table else f"{self.table}.{self.name}"

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "reversible": self.reversible,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]
    diff: SchemaDiff = field(compare=False, repr=False, default_factory=SchemaDiff)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(stmt for op in self.operations for stmt in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Undo statements for every reversible operation, newest first."""
        out: list[str] = []
        for op in reversed(self.operations):
            if op.rollback_sql is not None:
                out.extend(op.rollback_sql)
        return tuple(out)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if op.rollback_sql is None)

    @property
    def is_fully_reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def risk(self) -> str:
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index)

    def operations_by_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        if risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level {risk!r}")
        return tuple(op for op in self.operations if op.risk == risk)

    def forward_script(self) -> str:
        return "\n".join(self.forward_sql) + ("\n" if self.operations else "")

    def rollback_script(self) -> str:
        stmts = self.rollback_sql
        return "\n".join(stmts) + ("\n" if stmts else "")

    def to_dict(self) -> dict:
        return {
            "risk": self.risk,
            "fully_reversible": self.is_fully_reversible,
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
        }


def _q(name: str) -> str:
    return quote_identifier(name)


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {_q(table)} {clause};"


def _drop_index_sql(idx: Index) -> str:
    return f"DROP INDEX {_q(idx.name)};"


def _add_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"ADD {render_constraint(con)}")


def _drop_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {_q(con.name)}")


def _set_default_sql(table: str, col: Column) -> str:
    if col.default is None:
        return _alter(table, f"ALTER COLUMN {_q(col.name)} DROP DEFAULT")
    return _alter(table, f"ALTER COLUMN {_q(col.name)} SET DEFAULT {col.default}")


def _set_null_sql(table: str, col: Column) -> str:
    action = "DROP NOT NULL" if col.nullable else "SET NOT NULL"
    return _alter(table, f"ALTER COLUMN {_q(col.name)} {action}")


def _set_type_sql(table: str, col: str, type_: str) -> str:
    return _alter(table, f"ALTER COLUMN {_q(col)} TYPE {type_}")


def _topo_order(tables: Iterable[Table], refs: dict[str, set[str]]) -> list[str]:
    """Order table names so referenced tables come first; ties alphabetical."""
    names = sorted(t.name for t in tables)
    pending = {n: {r for r in refs.get(n, set()) if r in names and r != n} for n in names}
    order: list[str] = []
    while pending:
        ready = sorted(n for n, deps in pending.items() if not deps)
        if not ready:  # cycle: break it deterministically
            ready = [min(pending)]
        nxt = ready[0]
        order.append(nxt)
        del pending[nxt]
        for deps in pending.values():
            deps.discard(nxt)
    return order


def _fk_refs(table: Table) -> set[str]:
    return {c.ref_table for c in table.constraints if c.kind == FOREIGN_KEY and c.ref_table}


def plan_migration(
    base: Schema | str,
    target: Schema | str,
    *,
    allow_destructive: bool = True,
) -> MigrationPlan:
    """Plan the ordered, risk-classified migration from ``base`` to ``target``.

    Raises :class:`SchemaValidationError` if either schema is invalid and,
    when ``allow_destructive`` is false, :class:`MigrationBlockedError` if the
    plan would lose data.
    """
    base = _coerce(base, "base")
    target = _coerce(target, "target")
    diff = diff_schemas(base, target)
    ops: list[MigrationOperation] = []
    new_table_names = {t.name for t in diff.added_tables}

    # Constraints that go away or change on surviving tables.
    for table, con in diff.dropped_constraints:
        ops.append(
            MigrationOperation(
                DROP_CONSTRAINT,
                table,
                con.name,
                LOCK_WARNING if con.kind == PRIMARY_KEY else SAFE,
                (_drop_constraint_sql(table, con),),
                (_add_constraint_sql(table, con),),
                f"{con.kind.replace('_', ' ')} constraint removed",
            )
        )
    for change in diff.changed_constraints:
        ops.append(
            MigrationOperation(
                DROP_CONSTRAINT,
                change.table,
                change.name,
                LOCK_WARNING if change.old.kind == PRIMARY_KEY else SAFE,
                (_drop_constraint_sql(change.table, change.old),),
                (_add_constraint_sql(change.table, change.old),),
                "constraint definition changed; dropping old definition",
            )
        )
        ops.append(_add_constraint_op(change.table, change.new, new_table_names, changed=True))

    # Indexes that go away.  Indexes of dropped tables vanish with the table.
    dropped_table_names = {t.name for t in diff.dropped_tables}
    for idx in diff.dropped_indexes:
        if idx.table in dropped_table_names:
            continue
        ops.append(
            MigrationOperation(
                DROP_INDEX,
                idx.table,
                idx.name,
                SAFE,
                (_drop_index_sql(idx),),
                (render_create_index(idx),),
                "index removed",
            )
        )

    # New tables: referenced tables first, foreign keys to anything that does
    # not exist yet are deferred to ADD_CONSTRAINT.
    created: set[str] = set()
    added_by_name = {t.name: t for t in diff.added_tables}
    for name in _topo_order(diff.added_tables, {t.name: _fk_refs(t) for t in diff.added_tables}):
        table = added_by_name[name]
        inline: list[Constraint] = []
        for con in table.constraints:
            if con.kind != FOREIGN_KEY or con.ref_table == name or con.ref_table in created:
                inline.append(con)
            else:
                ops.append(_add_constraint_op(name, con, new_table_names))
        created.add(name)
        ops.append(
            MigrationOperation(
                CREATE_TABLE,
                name,
                name,
                SAFE,
                (render_create_table(Table(name, table.columns, tuple(inline))),),
                (f"DROP TABLE {_q(name)};",),
                "new table",
            )
        )

    for table, col in diff.added_columns:
        risky = not col.nullable and col.default is None
        ops.append(
            MigrationOperation(
                ADD_COLUMN,
                table,
                col.name,
                LOCK_WARNING if risky else SAFE,
                (_alter(table, f"ADD COLUMN {render_column(col)}"),),
                (_alter(table, f"DROP COLUMN {_q(col.name)}"),),
                "NOT NULL column without default fails on non-empty tables and may rewrite them"
                if risky
                else "new nullable or defaulted column",
            )
        )

    for change in diff.changed_columns:
        ops.extend(_column_change_ops(change))

    for change in diff.changed_indexes:
        ops.append(
            MigrationOperation(
                REBUILD_INDEX,
                change.new.table,
                change.name,
                SAFE if change.new.table in new_table_names else LOCK_WARNING,
                (_drop_index_sql(change.old), render_create_index(change.new)),
                (_drop_index_sql(change.new), render_create_index(change.old)),
                _index_change_reason(change.old, change.new),
            )
        )

    for idx in diff.added_indexes:
        on_new = idx.table in new_table_names
        ops.append(
            MigrationOperation(
                CREATE_INDEX,
                idx.table,
                idx.name,
                SAFE if on_new else LOCK_WARNING,
                (render_create_index(idx),),
                (_drop_index_sql(idx),),
                "index on a new table" if on_new else "index build locks writes on an existing table",
            )
        )

    for table, col in diff.dropped_columns:
        ops.append(
            MigrationOperation(
                DROP_COLUMN,
                table,
                col.name,
                DESTRUCTIVE,
                (_alter(table, f"DROP COLUMN {_q(col.name)}"),),
                None,
                "dropping a column discards its data",
            )
        )

    dropped_by_name = {t.name: t for t in diff.dropped_tables}
    # Referencing tables first: reverse of "referenced first" order.
    drop_order = list(
        reversed(_topo_order(diff.dropped_tables, {t.name: _fk_refs(t) for t in diff.dropped_tables}))
    )
    remaining = set(drop_order)
    for name in drop_order:
        stmts: list[str] = []
        # Break any foreign key from a still-present dropped table (cycles).
        for other in sorted(remaining - {name}):
            for con in dropped_by_name[other].constraints:
                if con.kind == FOREIGN_KEY and con.ref_table == name:
                    stmts.append(_drop_constraint_sql(other, con))
        stmts.append(f"DROP TABLE {_q(name)};")
        remaining.discard(name)
        ops.append(
            MigrationOperation(
                DROP_TABLE,
                name,
                name,
                DESTRUCTIVE,
                tuple(stmts),
                None,
                "dropping a table discards its data",
            )
        )

    for table, con in diff.added_constraints:
        ops.append(_add_constraint_op(table, con, new_table_names))

    ordered = tuple(sorted(ops, key=_op_key))
    plan = MigrationPlan(operations=ordered, diff=diff)
    if not allow_destructive:
        blocked = plan.operations_by_risk(DESTRUCTIVE)
        if blocked:
            raise MigrationBlockedError(blocked)
    return plan


def _op_key(op: MigrationOperation) -> tuple:
    phase = PHASES.index(op.kind)
    if op.kind in (CREATE_TABLE, DROP_TABLE):
        return (phase,)  # already emitted in dependency order; sort is stable
    if op.kind == ADD_COLUMN:
        return (phase, op.table)  # keep declaration order within a table
    return (phase, op.table, op.name)


def _add_constraint_op(
    table: str, con: Constraint, new_tables: set[str], *, changed: bool = False
) -> MigrationOperation:
    on_new = table in new_tables
    if changed:
        reason = "constraint definition changed; adding new definition"
    elif on_new:
        reason = "constraint on a new table"
    else:
        reason = "new constraint validates every existing row under lock"
    return MigrationOperation(
        ADD_CONSTRAINT,
        table,
        con.name,
        SAFE if on_new else LOCK_WARNING,
        (_add_constraint_sql(table, con),),
        (_drop_constraint_sql(table, con),),
        reason,
    )


def _index_change_reason(old: Index, new: Index) -> str:
    parts = []
    if old.table != new.table:
        parts.append(f"table {old.table} -> {new.table}")
    if old.columns != new.columns:
        parts.append(f"columns ({', '.join(old.columns)}) -> ({', '.join(new.columns)})")
    if old.unique != new.unique:
        parts.append("unique" if new.unique else "no longer unique")
    return "index definition changed: " + "; ".join(parts)


def _column_change_ops(change: ColumnChange) -> list[MigrationOperation]:
    ops: list[MigrationOperation] = []
    table, name, old, new = change.table, change.name, change.old, change.new
    if change.type_changed:
        kind = classify_type_change(old.type, new.type)
        widening = kind == "widening"
        ops.append(
            MigrationOperation(
                ALTER_COLUMN_TYPE,
                table,
                name,
                LOCK_WARNING if widening else DESTRUCTIVE,
                (_set_type_sql(table, name, new.type),),
                (_set_type_sql(table, name, old.type),) if widening else None,
                f"widening {old.type} -> {new.type} may rewrite the table"
                if widening
                else f"{old.type} -> {new.type} can truncate or fail to convert data",
            )
        )
    if change.nullability_changed:
        tightening = not new.nullable
        ops.append(
            MigrationOperation(
                ALTER_COLUMN_NULLABILITY,
                table,
                name,
                LOCK_WARNING if tightening else SAFE,
                (_set_null_sql(table, new),),
                (_set_null_sql(table, old),),
                "SET NOT NULL scans the table under lock"
                if tightening
                else "dropping NOT NULL is metadata-only",
            )
        )
    if change.default_changed:
        ops.append(
            MigrationOperation(
                ALTER_COLUMN_DEFAULT,
                table,
                name,
                SAFE,
                (_set_default_sql(table, new),),
                (_set_default_sql(table, old),),
                "default changed (metadata-only)",
            )
        )
    return ops
