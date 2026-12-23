"""Diff two schemas and plan an ordered, risk-classified migration with rollback.

:func:`plan_migration` compares a base and a target schema (DDL text or
:class:`~repo_ready.sql_schema_model_l23_d02.Schema`) and returns a
:class:`MigrationPlan` of :class:`MigrationOperation` items. Every operation
carries a risk level:

- ``safe``: no data loss and no long-held locks;
- ``lock_warning``: no data loss, but the statement rewrites or scans the
  table (or blocks writes) on a non-empty table;
- ``destructive``: data is lost or may be truncated.

Each operation has PostgreSQL-flavoured forward SQL and, when the change is
lossless, the SQL that undoes it; lossy operations have ``rollback_sql`` of
``None``. Operations are emitted in dependency-safe phases (drops of foreign
keys, indexes and constraints first; then table and column drops; then
creations, alterations, new constraints, indexes and finally foreign keys), and
within a phase by table and object name, so plans are fully deterministic.
The plan-level rollback script runs the per-operation rollbacks in reverse and
is only produced when every operation is reversible.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .sql_schema_model_l23_d02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_ident,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Phases in execution order; operations are grouped by phase.
_PHASES = (
    "drop_foreign_key",
    "drop_index",
    "drop_constraint",
    "drop_table",
    "drop_column",
    "create_table",
    "add_column",
    "alter_column",
    "add_constraint",
    "create_index",
    "add_foreign_key",
)


@dataclass(frozen=True)
class MigrationOperation:
    """One migration step on ``table``; ``subject`` names the changed object."""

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
    """An ordered list of operations with derived forward and rollback scripts."""

    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward_sql for op in self.operations)

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """The reverse script, or ``()`` when any operation is lossy."""
        if not self.is_reversible:
            return ()
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql is not None)

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def to_dict(self) -> dict[str, object]:
        return {
            "max_risk": self.max_risk,
            "reversible": self.is_reversible,
            "operations": [asdict(op) for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
        }


# --- type widening ---------------------------------------------------------

_TYPE_RE = re.compile(r"(?P<base>[A-Z ]+?)(?:\((?P<args>[0-9,]+)\))?")
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = _TYPE_RE.fullmatch(data_type)
    if match is None:
        return data_type, ()
    args = match.group("args")
    return match.group("base"), tuple(int(arg) for arg in args.split(",")) if args else ()


def _is_widening(old: str, new: str) -> bool:
    """Whether every value of type ``old`` fits losslessly in type ``new``."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_base in ranks and new_base in ranks:
            return ranks[new_base] > ranks[old_base]
    if old_base == "VARCHAR" and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return not new_args or (bool(old_args) and new_args[0] >= old_args[0])
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_precision, old_scale = old_args[0], old_args[1] if len(old_args) > 1 else 0
        new_precision, new_scale = new_args[0], new_args[1] if len(new_args) > 1 else 0
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


# --- SQL builders ----------------------------------------------------------


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _alter_column(table: str, column: str, clause: str) -> str:
    return _alter(table, f"ALTER COLUMN {quote_ident(column)} {clause}")


def _set_default(table: str, column: str, default: str | None) -> str:
    clause = f"SET DEFAULT {default}" if default is not None else "DROP DEFAULT"
    return _alter_column(table, column, clause)


def _set_nullable(table: str, column: str, nullable: bool) -> str:
    return _alter_column(table, column, "DROP NOT NULL" if nullable else "SET NOT NULL")


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_ident(index.name)};"


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_ident(constraint.name)}")


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {constraint.to_sql()}")


# --- diff ------------------------------------------------------------------


class _Planner:
    def __init__(self, base: Schema, target: Schema) -> None:
        self.base = base
        self.target = target
        self.phases: dict[str, list[MigrationOperation]] = {phase: [] for phase in _PHASES}
        base_names = {table.name for table in base.tables}
        target_names = {table.name for table in target.tables}
        self.dropped = sorted(base_names - target_names)
        self.created = sorted(target_names - base_names)
        self.kept = sorted(base_names & target_names)

    def emit(self, phase: str, kind: str, table: str, subject: str, risk: str, forward: str, rollback: str | None,
             reason: str) -> None:
        self.phases[phase].append(MigrationOperation(kind, table, subject, risk, forward, rollback, reason))

    def run(self) -> tuple[MigrationOperation, ...]:
        self._drop_tables()
        for name in self.created:
            self._create_table(self._target_table(name))
        for name in self.kept:
            self._diff_columns(self._base_table(name), self._target_table(name))
            self._diff_constraints(self._base_table(name), self._target_table(name))
        self._diff_indexes()
        return tuple(op for phase in _PHASES for op in self.phases[phase])

    def _base_table(self, name: str) -> Table:
        table = self.base.table(name)
        assert table is not None
        return table

    def _target_table(self, name: str) -> Table:
        table = self.target.table(name)
        assert table is not None
        return table

    def _drop_tables(self) -> None:
        """Drop removed tables, referencing tables before the tables they reference."""
        remaining = {name: self._base_table(name) for name in self.dropped}
        while remaining:
            referenced = {
                c.ref_table
                for table in remaining.values()
                for c in table.constraints
                if c.kind == FOREIGN_KEY and c.ref_table != table.name
            }
            ready = [name for name in sorted(remaining) if name not in referenced] or sorted(remaining)[:1]
            for name in ready:
                del remaining[name]
                self.emit("drop_table", "drop_table", name, name, DESTRUCTIVE, f"DROP TABLE {quote_ident(name)};",
                          None, "dropping a table deletes all of its rows")

    def _create_table(self, table: Table) -> None:
        # Foreign keys are added after every table exists, so creation order never matters.
        self.emit("create_table", "create_table", table.name, table.name, SAFE,
                  table.to_sql(include_foreign_keys=False), f"DROP TABLE {quote_ident(table.name)};",
                  "new table")
        for constraint in table.constraints:
            if constraint.kind == FOREIGN_KEY:
                self.emit("add_foreign_key", "add_constraint", table.name, constraint.name, SAFE,
                          _add_constraint_sql(table.name, constraint), _drop_constraint_sql(table.name, constraint),
                          "foreign key on a new, empty table")

    def _diff_columns(self, base: Table, target: Table) -> None:
        name = target.name
        for column in base.columns:
            if target.column(column.name) is None:
                self.emit("drop_column", "drop_column", name, column.name, DESTRUCTIVE,
                          _alter(name, f"DROP COLUMN {quote_ident(column.name)}"), None,
                          "dropping a column deletes its data")
        for column in target.columns:
            old = base.column(column.name)
            if old is None:
                self._add_column(name, column)
            else:
                self._alter_column(name, old, column)

    def _add_column(self, table: str, column: Column) -> None:
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "nullable or defaulted column"
        else:
            risk, reason = LOCK_WARNING, "NOT NULL column without a default fails or rewrites a non-empty table"
        self.emit("add_column", "add_column", table, column.name, risk, _alter(table, f"ADD COLUMN {column.to_sql()}"),
                  _alter(table, f"DROP COLUMN {quote_ident(column.name)}"), reason)

    def _alter_column(self, table: str, old: Column, new: Column) -> None:
        if old.data_type != new.data_type:
            forward = _alter_column(table, new.name, f"TYPE {new.data_type}")
            if _is_widening(old.data_type, new.data_type):
                self.emit("alter_column", "alter_column_type", table, new.name, LOCK_WARNING, forward,
                          _alter_column(table, new.name, f"TYPE {old.data_type}"),
                          f"widening {old.data_type} to {new.data_type} rewrites the table")
            else:
                self.emit("alter_column", "alter_column_type", table, new.name, DESTRUCTIVE, forward, None,
                          f"converting {old.data_type} to {new.data_type} may truncate or reject data")
        if old.default != new.default:
            self.emit("alter_column", "alter_column_default", table, new.name, SAFE,
                      _set_default(table, new.name, new.default), _set_default(table, new.name, old.default),
                      "default change affects only new rows")
        if old.nullable != new.nullable:
            if new.nullable:
                risk, reason = SAFE, "dropping NOT NULL needs no data check"
            else:
                risk, reason = LOCK_WARNING, "SET NOT NULL scans the table under an exclusive lock"
            self.emit("alter_column", "alter_column_nullability", table, new.name, risk,
                      _set_nullable(table, new.name, new.nullable), _set_nullable(table, new.name, old.nullable),
                      reason)

    def _diff_constraints(self, base: Table, target: Table) -> None:
        name = target.name
        for old in base.constraints:
            new = target.constraint(old.name)
            if new == old:
                continue
            phase = "drop_foreign_key" if old.kind == FOREIGN_KEY else "drop_constraint"
            reason = "constraint removed" if new is None else "constraint definition changed"
            self.emit(phase, "drop_constraint", name, old.name, SAFE, _drop_constraint_sql(name, old),
                      _add_constraint_sql(name, old), reason)
        for new in target.constraints:
            old = base.constraint(new.name)
            if new == old:
                continue
            phase = "add_foreign_key" if new.kind == FOREIGN_KEY else "add_constraint"
            self.emit(phase, "add_constraint", name, new.name, LOCK_WARNING, _add_constraint_sql(name, new),
                      _drop_constraint_sql(name, new), "adding a constraint validates existing rows under a lock")

    def _diff_indexes(self) -> None:
        base_indexes = {index.name: index for index in self.base.indexes}
        target_indexes = {index.name: index for index in self.target.indexes}
        for name in sorted(base_indexes):
            old = base_indexes[name]
            new = target_indexes.get(name)
            # Indexes of dropped tables disappear with the table.
            if new == old or old.table in self.dropped:
                continue
            reason = "index removed" if new is None else "index definition changed; rebuilding"
            self.emit("drop_index", "drop_index", old.table, name, SAFE, _drop_index_sql(old), old.to_sql(), reason)
        for name in sorted(target_indexes):
            new = target_indexes[name]
            if base_indexes.get(name) == new:
                continue
            if new.table in self.created:
                risk, reason = SAFE, "index on a new, empty table"
            else:
                risk = LOCK_WARNING
                reason = "CREATE INDEX blocks writes while building; consider CONCURRENTLY"
                if name in base_indexes:
                    reason = "index definition changed; rebuilding blocks writes"
            self.emit("create_index", "create_index", new.table, name, risk, new.to_sql(), _drop_index_sql(new),
                      reason)


def diff_schemas(base: Schema, target: Schema) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``."""
    return _Planner(base, target).run()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` (schemas or DDL text).

    Raises :class:`~repo_ready.sql_schema_model_l23_d02.SchemaValidationError`
    when either side is invalid.
    """
    base_schema = parse_schema(base) if isinstance(base, str) else base
    target_schema = parse_schema(target) if isinstance(target, str) else target
    return MigrationPlan(diff_schemas(base_schema, target_schema))
