"""Diff two SQL schemas and plan a risk-classified migration with rollback.

``diff_schemas`` compares a base and a target :class:`Schema` (or DDL text,
parsed with :func:`repo_ready.sql_schema_model_l23_c02.parse_schema`) and
reports, in sorted order, added/dropped tables, added/dropped columns,
column type/nullability/default changes, added/dropped/changed indexes and
added/dropped constraints.  Indexes and constraints of dropped tables are
not reported separately: they go with their table.

``plan_migration`` turns the diff into ordered :class:`MigrationOperation`
steps.  Every operation carries a risk level:

- ``safe``: metadata-only or on a brand-new table;
- ``lock_warning``: takes locks, rewrites or validates existing rows
  (index builds, type widening, ``SET NOT NULL``, new constraints, ...);
- ``destructive``: loses data (dropped tables/columns, narrowing types).

Each operation has forward SQL and, when the change is lossless, rollback
SQL; destructive operations have ``rollback_sql = None``.  Forward steps run
in dependency-safe phases (drop constraints, drop indexes, create tables,
add columns, alter columns, add constraints, create indexes, add foreign
keys, drop columns, drop tables); the plan's rollback runs the reversible
operations' rollback SQL in reverse order.  Output depends only on the two
schemas, never on input ordering.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

from .sql_schema_model_l23_c02 import (
    CHECK,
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

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_RANK = {risk: rank for rank, risk in enumerate(RISK_LEVELS)}

# Operation kinds.
CREATE_TABLE = "create_table"
DROP_TABLE = "drop_table"
ADD_COLUMN = "add_column"
DROP_COLUMN = "drop_column"
ALTER_COLUMN_TYPE = "alter_column_type"
SET_NOT_NULL = "set_not_null"
DROP_NOT_NULL = "drop_not_null"
SET_DEFAULT = "set_default"
DROP_DEFAULT = "drop_default"
CREATE_INDEX = "create_index"
DROP_INDEX = "drop_index"
REBUILD_INDEX = "rebuild_index"
ADD_CONSTRAINT = "add_constraint"
DROP_CONSTRAINT = "drop_constraint"

# Column attributes reported in ``ColumnChange``.
TYPE = "type"
NULLABLE = "nullable"
DEFAULT = "default"


@dataclass(frozen=True)
class ColumnChange:
    """One attribute of a column that differs between base and target."""

    table: str
    column: str
    attribute: str
    old: object
    new: object


@dataclass(frozen=True)
class SchemaDiff:
    """Sorted, deterministic differences between two schemas."""

    added_tables: tuple[Table, ...] = ()
    dropped_tables: tuple[Table, ...] = ()
    added_columns: tuple[tuple[str, Column], ...] = ()
    dropped_columns: tuple[tuple[str, Column], ...] = ()
    column_changes: tuple[ColumnChange, ...] = ()
    added_indexes: tuple[Index, ...] = ()
    dropped_indexes: tuple[Index, ...] = ()
    changed_indexes: tuple[tuple[Index, Index], ...] = ()
    added_constraints: tuple[tuple[str, Constraint], ...] = ()
    dropped_constraints: tuple[tuple[str, Constraint], ...] = ()

    @property
    def is_empty(self) -> bool:
        return not any(
            (
                self.added_tables, self.dropped_tables, self.added_columns,
                self.dropped_columns, self.column_changes, self.added_indexes,
                self.dropped_indexes, self.changed_indexes, self.added_constraints,
                self.dropped_constraints,
            )
        )

    @property
    def type_changes(self) -> tuple[ColumnChange, ...]:
        return tuple(c for c in self.column_changes if c.attribute == TYPE)


@dataclass(frozen=True)
class MigrationOperation:
    """One migration step: forward SQL, rollback SQL (``None`` if lossy) and risk."""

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


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered migration operations plus the diff they were planned from."""

    operations: tuple[MigrationOperation, ...]
    diff: SchemaDiff

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of reversible operations, last operation first."""
        return tuple(
            sql
            for op in reversed(self.operations)
            if op.rollback_sql is not None
            for sql in op.rollback_sql
        )

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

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

    def operations_with_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        if risk not in _RISK_RANK:
            raise ValueError(f"unknown risk level {risk!r}")
        return tuple(op for op in self.operations if op.risk == risk)

    def render_forward(self) -> str:
        return "\n".join(self.forward_sql)

    def render_rollback(self) -> str:
        return "\n".join(self.rollback_sql)


# --------------------------------------------------------------------------
# Diff


def _as_schema(value: Schema | str, label: str) -> Schema:
    if isinstance(value, Schema):
        return validate_schema(value)
    if isinstance(value, str):
        return parse_schema(value)
    raise TypeError(f"{label} must be a Schema or DDL string, got {type(value).__name__}")


def diff_schemas(base: Schema | str, target: Schema | str) -> SchemaDiff:
    """Return the :class:`SchemaDiff` turning ``base`` into ``target``.

    Both inputs are validated first, so an invalid schema raises
    :class:`repo_ready.sql_schema_model_l23_c02.SchemaValidationError`.
    """
    old = _as_schema(base, "base")
    new = _as_schema(target, "target")
    old_tables = {t.name: t for t in old.tables}
    new_tables = {t.name: t for t in new.tables}

    added_tables = tuple(new_tables[n] for n in sorted(new_tables.keys() - old_tables.keys()))
    dropped_tables = tuple(old_tables[n] for n in sorted(old_tables.keys() - new_tables.keys()))
    added_columns: list[tuple[str, Column]] = []
    dropped_columns: list[tuple[str, Column]] = []
    changes: list[ColumnChange] = []
    added_cons: list[tuple[str, Constraint]] = []
    dropped_cons: list[tuple[str, Constraint]] = []

    for name in sorted(old_tables.keys() & new_tables.keys()):
        before, after = old_tables[name], new_tables[name]
        before_cols = {c.name: c for c in before.columns}
        after_cols = {c.name: c for c in after.columns}
        added_columns.extend((name, c) for c in after.columns if c.name not in before_cols)
        dropped_columns.extend(
            (name, before_cols[c]) for c in sorted(before_cols.keys() - after_cols.keys())
        )
        for col_name in sorted(before_cols.keys() & after_cols.keys()):
            a, b = before_cols[col_name], after_cols[col_name]
            if a.data_type != b.data_type:
                changes.append(ColumnChange(name, col_name, TYPE, a.data_type, b.data_type))
            if a.default != b.default:
                changes.append(ColumnChange(name, col_name, DEFAULT, a.default, b.default))
            if a.nullable != b.nullable:
                changes.append(ColumnChange(name, col_name, NULLABLE, a.nullable, b.nullable))

        before_cons = {c.name: c for c in before.constraints}
        after_cons = {c.name: c for c in after.constraints}
        for cname in sorted(before_cons.keys() | after_cons.keys()):
            a_con, b_con = before_cons.get(cname), after_cons.get(cname)
            if a_con == b_con:
                continue
            if a_con is not None:
                dropped_cons.append((name, a_con))
            if b_con is not None:
                added_cons.append((name, b_con))

    old_idx = {i.name: i for i in old.indexes if i.table in new_tables}
    new_idx = {i.name: i for i in new.indexes}
    added_indexes = tuple(new_idx[n] for n in sorted(new_idx.keys() - old_idx.keys()))
    dropped_indexes = tuple(old_idx[n] for n in sorted(old_idx.keys() - new_idx.keys()))
    changed_indexes = tuple(
        (old_idx[n], new_idx[n])
        for n in sorted(old_idx.keys() & new_idx.keys())
        if old_idx[n] != new_idx[n]
    )

    return SchemaDiff(
        added_tables=added_tables,
        dropped_tables=dropped_tables,
        added_columns=tuple(added_columns),
        dropped_columns=tuple(dropped_columns),
        column_changes=tuple(changes),
        added_indexes=added_indexes,
        dropped_indexes=dropped_indexes,
        changed_indexes=changed_indexes,
        added_constraints=tuple(added_cons),
        dropped_constraints=tuple(dropped_cons),
    )


# --------------------------------------------------------------------------
# Type widening

_INT_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_SERIAL_RANK = {"SMALLSERIAL": 1, "SERIAL": 2, "BIGSERIAL": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}
_TEXTUAL = ("VARCHAR", "CHAR", "TEXT")
_TYPE_RE = re.compile(r"^([A-Z_ ]+?)(?:\((\d+)(?:,(\d+))?\))?$")


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.match(data_type)
    if not match:
        return None
    args = tuple(int(g) for g in match.groups()[1:] if g is not None)
    return match.group(1), args


def is_lossless_type_change(old: str, new: str) -> bool:
    """True when every value of type ``old`` is representable in ``new``."""
    if old == new:
        return True
    a, b = _split_type(old), _split_type(new)
    if a is None or b is None:
        return False
    (a_base, a_args), (b_base, b_args) = a, b
    for ladder in (_INT_RANK, _SERIAL_RANK, _FLOAT_RANK):
        if a_base in ladder and b_base in ladder:
            return ladder[b_base] > ladder[a_base] and not a_args and not b_args
    if a_base in _INT_RANK and b_base == "NUMERIC" and not b_args:
        return True
    if a_base in _TEXTUAL and b_base == "TEXT":
        return True
    if a_base == "VARCHAR" and b_base == "VARCHAR":
        if not b_args:
            return True
        return bool(a_args) and b_args[0] >= a_args[0]
    if a_base == "CHAR" and b_base == "VARCHAR":
        a_len = a_args[0] if a_args else 1
        return not b_args or b_args[0] >= a_len
    if a_base == "NUMERIC" and b_base == "NUMERIC":
        if not b_args:
            return True
        if not a_args:
            return False
        a_scale = a_args[1] if len(a_args) > 1 else 0
        b_scale = b_args[1] if len(b_args) > 1 else 0
        return b_scale >= a_scale and (b_args[0] - b_scale) >= (a_args[0] - a_scale)
    if a_base == "TIMESTAMP" and b_base == "TIMESTAMPTZ":
        return False
    return False


# --------------------------------------------------------------------------
# Planning

_PHASES = (
    "drop_foreign_key",
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column",
    "add_constraint",
    "create_index",
    "add_foreign_key",
    "drop_column",
    "drop_table",
)
_PHASE_RANK = {phase: rank for rank, phase in enumerate(_PHASES)}
_ATTRIBUTE_RANK = {TYPE: 0, DEFAULT: 1, NULLABLE: 2}


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _add_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"ADD {con.to_sql()}")


def _drop_constraint_sql(table: str, con: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_ident(con.name)}")


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_ident(index.name)};"


def _drop_table_order(tables: tuple[Table, ...]) -> tuple[list[str], set[str]]:
    """Order dropped tables so referencing tables go before referenced ones.

    Returns the order and the set of tables caught in reference cycles.
    """
    names = {t.name for t in tables}
    # Edge referencing -> referenced: referencing must be dropped first.
    referenced_by: dict[str, set[str]] = {n: set() for n in names}
    indegree = {n: 0 for n in names}
    for tbl in tables:
        targets = {fk.ref_table for fk in tbl.foreign_keys if fk.ref_table in names and fk.ref_table != tbl.name}
        for target in targets:
            referenced_by[tbl.name].add(target)  # tbl before target
            indegree[target] += 1
    heap = [n for n in names if indegree[n] == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        current = heapq.heappop(heap)
        order.append(current)
        for target in sorted(referenced_by[current]):
            indegree[target] -= 1
            if indegree[target] == 0:
                heapq.heappush(heap, target)
    cyclic = names - set(order)
    order.extend(sorted(cyclic))
    return order, cyclic


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the ordered, risk-classified migration from ``base`` to ``target``."""
    diff = diff_schemas(base, target)
    new_table_names = {t.name for t in diff.added_tables}
    staged: list[tuple[tuple, MigrationOperation]] = []

    def stage(phase: str, sub: object, op: MigrationOperation) -> None:
        staged.append(((_PHASE_RANK[phase], sub, op.table, op.name, op.kind), op))

    # Constraint drops on surviving tables (foreign keys first).
    for table, con in diff.dropped_constraints:
        phase = "drop_foreign_key" if con.kind == FOREIGN_KEY else "drop_constraint"
        stage(phase, 0, MigrationOperation(
            DROP_CONSTRAINT, table, con.name, SAFE,
            (_drop_constraint_sql(table, con),),
            (_add_constraint_sql(table, con),),
            f"drops {con.kind} constraint; definition is kept for rollback",
        ))

    # Index drops and rebuilds.
    for index in diff.dropped_indexes:
        stage("drop_index", 0, MigrationOperation(
            DROP_INDEX, index.table, index.name, LOCK_WARNING,
            (_drop_index_sql(index),),
            (index.to_sql(),),
            "DROP INDEX takes an exclusive lock on the table; queries may lose the index",
        ))
    for old_index, new_index in diff.changed_indexes:
        risk = SAFE if new_index.table in new_table_names else LOCK_WARNING
        stage("create_index", 0, MigrationOperation(
            REBUILD_INDEX, new_index.table, new_index.name, risk,
            (_drop_index_sql(old_index), new_index.to_sql()),
            (_drop_index_sql(new_index), old_index.to_sql()),
            "index definition changed: drop and rebuild blocks writes while it builds"
            + ("; a new unique index fails on duplicate rows" if new_index.unique and not old_index.unique else ""),
        ))

    # New tables (foreign keys deferred so creation order never matters).
    for tbl in diff.added_tables:
        stage("create_table", 0, MigrationOperation(
            CREATE_TABLE, tbl.name, tbl.name, SAFE,
            (tbl.to_sql(include_foreign_keys=False),),
            (f"DROP TABLE {quote_ident(tbl.name)};",),
            "new table",
        ))
        for con in tbl.foreign_keys:
            stage("add_foreign_key", 0, MigrationOperation(
                ADD_CONSTRAINT, tbl.name, con.name, SAFE,
                (_add_constraint_sql(tbl.name, con),),
                (_drop_constraint_sql(tbl.name, con),),
                "foreign key on a new, empty table",
            ))

    # New columns, in declared order within each table.
    for position, (table, col) in enumerate(diff.added_columns):
        if col.nullable or col.default is not None:
            risk, reason = SAFE, "nullable or defaulted column is a metadata-only change"
        else:
            risk, reason = LOCK_WARNING, "NOT NULL column without DEFAULT fails on non-empty tables"
        stage("add_column", position, MigrationOperation(
            ADD_COLUMN, table, col.name, risk,
            (_alter(table, f"ADD COLUMN {col.to_sql()}"),),
            (_alter(table, f"DROP COLUMN {quote_ident(col.name)}"),),
            reason,
        ))

    # Column alterations.
    for change in diff.column_changes:
        stage("alter_column", (change.table, change.column, _ATTRIBUTE_RANK[change.attribute]), _column_change_op(change))

    # Constraint additions on surviving tables.
    for table, con in diff.added_constraints:
        phase = "add_foreign_key" if con.kind == FOREIGN_KEY else "add_constraint"
        reason = (
            "CHECK validates every existing row under lock"
            if con.kind == CHECK
            else f"adding a {con.kind} constraint scans existing rows under lock and fails on violations"
        )
        stage(phase, 0, MigrationOperation(
            ADD_CONSTRAINT, table, con.name, LOCK_WARNING,
            (_add_constraint_sql(table, con),),
            (_drop_constraint_sql(table, con),),
            reason,
        ))

    # New indexes.
    for index in diff.added_indexes:
        if index.table in new_table_names:
            risk, reason = SAFE, "index on a new, empty table"
        else:
            risk, reason = LOCK_WARNING, "CREATE INDEX blocks writes while it builds; consider CONCURRENTLY"
        stage("create_index", 0, MigrationOperation(
            CREATE_INDEX, index.table, index.name, risk,
            (index.to_sql(),),
            (_drop_index_sql(index),),
            reason,
        ))

    # Destructive drops last.
    for table, col in diff.dropped_columns:
        stage("drop_column", 0, MigrationOperation(
            DROP_COLUMN, table, col.name, DESTRUCTIVE,
            (_alter(table, f"DROP COLUMN {quote_ident(col.name)}"),),
            None,
            "column data is permanently lost; no lossless rollback",
        ))

    order, cyclic = _drop_table_order(diff.dropped_tables)
    dropped = {t.name: t for t in diff.dropped_tables}
    for tbl in diff.dropped_tables:
        if tbl.name not in cyclic:
            continue
        for con in tbl.foreign_keys:
            if con.ref_table in cyclic and con.ref_table != tbl.name:
                stage("drop_foreign_key", 1, MigrationOperation(
                    DROP_CONSTRAINT, tbl.name, con.name, SAFE,
                    (_drop_constraint_sql(tbl.name, con),),
                    (_add_constraint_sql(tbl.name, con),),
                    "breaks a foreign-key cycle between dropped tables",
                ))
    for position, name in enumerate(order):
        tbl = dropped[name]
        stage("drop_table", position, MigrationOperation(
            DROP_TABLE, name, name, DESTRUCTIVE,
            (f"DROP TABLE {quote_ident(name)};",),
            None,
            "table data is permanently lost; no lossless rollback",
        ))

    staged.sort(key=lambda item: item[0])
    return MigrationPlan(tuple(op for _, op in staged), diff)


def _column_change_op(change: ColumnChange) -> MigrationOperation:
    table, column = change.table, quote_ident(change.column)
    if change.attribute == TYPE:
        old, new = str(change.old), str(change.new)
        forward = (_alter(table, f"ALTER COLUMN {column} TYPE {new}"),)
        if is_lossless_type_change(old, new):
            return MigrationOperation(
                ALTER_COLUMN_TYPE, table, change.column, LOCK_WARNING, forward,
                (_alter(table, f"ALTER COLUMN {column} TYPE {old}"),),
                f"widening {old} -> {new} may rewrite the table under an exclusive lock",
            )
        return MigrationOperation(
            ALTER_COLUMN_TYPE, table, change.column, DESTRUCTIVE, forward, None,
            f"{old} -> {new} can truncate or reject existing values; no lossless rollback",
        )
    if change.attribute == NULLABLE:
        set_nn = _alter(table, f"ALTER COLUMN {column} SET NOT NULL")
        drop_nn = _alter(table, f"ALTER COLUMN {column} DROP NOT NULL")
        if change.new is False:
            return MigrationOperation(
                SET_NOT_NULL, table, change.column, LOCK_WARNING, (set_nn,), (drop_nn,),
                "SET NOT NULL scans the table under lock and fails on NULL rows",
            )
        return MigrationOperation(
            DROP_NOT_NULL, table, change.column, SAFE, (drop_nn,), (set_nn,),
            "relaxing NOT NULL is metadata-only",
        )

    def default_sql(value: object) -> str:
        if value is None:
            return _alter(table, f"ALTER COLUMN {column} DROP DEFAULT")
        return _alter(table, f"ALTER COLUMN {column} SET DEFAULT {value}")

    kind = DROP_DEFAULT if change.new is None else SET_DEFAULT
    return MigrationOperation(
        kind, table, change.column, SAFE,
        (default_sql(change.new),), (default_sql(change.old),),
        "column default change is metadata-only",
    )
