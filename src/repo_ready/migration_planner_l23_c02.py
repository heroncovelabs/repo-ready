"""Deterministic schema diff engine and safe migration/rollback planner.

Pure standard library; SQL is generated, never executed.

:func:`diff_schemas` compares a *base* and a *target*
:class:`~repo_ready.sql_schema_model_l23_c02.Schema` (or DDL text, parsed with
:func:`~repo_ready.sql_schema_model_l23_c02.parse_schema`) and returns a
:class:`SchemaDiff` listing table adds/drops, column adds/drops/changes,
index adds/drops/rebuilds and constraint adds/drops/changes, every list sorted
by name.

:func:`plan_migration` turns that diff into an ordered
:class:`MigrationPlan`.  Every :class:`MigrationOperation` carries one forward
SQL statement, a risk level from :data:`RISK_LEVELS` and, when the step is
lossless, the SQL that undoes it.  Risk levels:

``safe``
    Metadata-only or additive and quick: creating a table, adding a nullable
    column or one with a default, dropping an index or constraint, relaxing
    ``NOT NULL``, changing a default, anything on a table created by the same
    migration.
``lock_warning``
    Lossless but scans, rewrites or locks an existing table: creating or
    rebuilding an index, adding a constraint or foreign key, widening a column
    type, enforcing ``NOT NULL``, adding a ``NOT NULL`` column without a
    default.
``destructive``
    Loses data: dropping a table or column, or a column type change that is not
    a known widening.  Destructive operations have no rollback SQL.

Forward steps are ordered so every statement is valid when it runs:

1. drop foreign keys (changed/removed ones, and those between dropped tables)
2. drop other constraints that are changed or removed
3. drop indexes that are changed (rebuilt) or removed
4. create tables (without foreign keys)
5. add columns
6. alter column types, then nullability and defaults
7. add constraints (primary key, unique, check)
8. create indexes (new and rebuilt)
9. add foreign keys
10. drop columns
11. drop tables

The rollback script is the reversed list of available rollback statements;
:attr:`MigrationPlan.fully_reversible` is ``False`` as soon as one operation
has none.  ``plan_migration(..., allow_destructive=False)`` raises
:class:`DestructiveMigrationError` instead of returning such a plan.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Union

from .sql_schema_model_l23_c02 import (
    Column,
    Constraint,
    ForeignKey,
    Index,
    Schema,
    SchemaModelError,
    Table,
    parse_schema,
    quote_identifier,
    render_column_definition,
    render_constraint,
    render_create_index,
    render_create_table,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "ColumnChange",
    "DestructiveMigrationError",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaDiff",
    "diff_schemas",
    "is_widening_type_change",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_RANK = {level: rank for rank, level in enumerate(RISK_LEVELS)}

SchemaInput = Union[Schema, str]


class DestructiveMigrationError(SchemaModelError):
    """Raised by ``plan_migration(allow_destructive=False)`` for a lossy plan."""

    def __init__(self, operations: tuple[MigrationOperation, ...]) -> None:
        names = ", ".join(f"{op.kind} {op.table}.{op.target}" for op in operations)
        super().__init__("destructive_migration", f"plan contains destructive operations: {names}")
        self.operations = operations


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnChange:
    table: str
    before: Column
    after: Column

    @property
    def name(self) -> str:
        return self.after.name

    @property
    def type_changed(self) -> bool:
        return (self.before.data_type, self.before.collation) != (
            self.after.data_type,
            self.after.collation,
        )

    @property
    def nullability_changed(self) -> bool:
        return self.before.nullable != self.after.nullable

    @property
    def default_changed(self) -> bool:
        return self.before.default != self.after.default

    def to_dict(self) -> dict[str, Any]:
        return {"table": self.table, "before": self.before.to_dict(), "after": self.after.to_dict()}


@dataclass(frozen=True)
class SchemaDiff:
    """Name-sorted differences between two schemas."""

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
        return not any(
            (
                self.added_tables, self.dropped_tables, self.added_columns,
                self.dropped_columns, self.changed_columns, self.added_indexes,
                self.dropped_indexes, self.changed_indexes, self.added_constraints,
                self.dropped_constraints, self.changed_constraints,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_tables": [t.name for t in self.added_tables],
            "dropped_tables": [t.name for t in self.dropped_tables],
            "added_columns": [f"{t}.{c.name}" for t, c in self.added_columns],
            "dropped_columns": [f"{t}.{c.name}" for t, c in self.dropped_columns],
            "changed_columns": [change.to_dict() for change in self.changed_columns],
            "added_indexes": [i.name for i in self.added_indexes],
            "dropped_indexes": [i.name for i in self.dropped_indexes],
            "changed_indexes": [after.name for _, after in self.changed_indexes],
            "added_constraints": [f"{t}.{c.name}" for t, c in self.added_constraints],
            "dropped_constraints": [f"{t}.{c.name}" for t, c in self.dropped_constraints],
            "changed_constraints": [f"{t}.{a.name}" for t, _, a in self.changed_constraints],
        }


def _coerce(schema: SchemaInput, label: str) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if isinstance(schema, str):
        return parse_schema(schema)
    raise TypeError(f"{label} must be a Schema or DDL string")


def diff_schemas(base: SchemaInput, target: SchemaInput) -> SchemaDiff:
    """Compute the deterministic differences from ``base`` to ``target``."""
    base_schema = _coerce(base, "base")
    target_schema = _coerce(target, "target")
    base_tables = {t.name: t for t in base_schema.tables}
    target_tables = {t.name: t for t in target_schema.tables}

    added_tables = tuple(target_tables[n] for n in sorted(target_tables.keys() - base_tables))
    dropped_tables = tuple(base_tables[n] for n in sorted(base_tables.keys() - target_tables))

    added_columns: list[tuple[str, Column]] = []
    dropped_columns: list[tuple[str, Column]] = []
    changed_columns: list[ColumnChange] = []
    added_constraints: list[tuple[str, Constraint]] = []
    dropped_constraints: list[tuple[str, Constraint]] = []
    changed_constraints: list[tuple[str, Constraint, Constraint]] = []
    for name in sorted(base_tables.keys() & target_tables.keys()):
        before, after = base_tables[name], target_tables[name]
        before_cols = {c.name: c for c in before.columns}
        after_cols = {c.name: c for c in after.columns}
        for column in after.columns:
            if column.name not in before_cols:
                added_columns.append((name, column))
            elif before_cols[column.name] != column:
                changed_columns.append(ColumnChange(name, before_cols[column.name], column))
        for column in before.columns:
            if column.name not in after_cols:
                dropped_columns.append((name, column))
        before_cons = {c.name: c for c in before.constraints}
        after_cons = {c.name: c for c in after.constraints}
        for cname in sorted(after_cons.keys() - before_cons.keys()):
            added_constraints.append((name, after_cons[cname]))
        for cname in sorted(before_cons.keys() - after_cons.keys()):
            dropped_constraints.append((name, before_cons[cname]))
        for cname in sorted(before_cons.keys() & after_cons.keys()):
            if before_cons[cname] != after_cons[cname]:
                changed_constraints.append((name, before_cons[cname], after_cons[cname]))

    base_indexes = {i.name: i for i in base_schema.indexes}
    target_indexes = {i.name: i for i in target_schema.indexes}
    added_indexes = tuple(target_indexes[n] for n in sorted(target_indexes.keys() - base_indexes))
    dropped_indexes = tuple(base_indexes[n] for n in sorted(base_indexes.keys() - target_indexes))
    changed_indexes = tuple(
        (base_indexes[n], target_indexes[n])
        for n in sorted(base_indexes.keys() & target_indexes.keys())
        if base_indexes[n] != target_indexes[n]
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
        added_constraints=tuple(added_constraints),
        dropped_constraints=tuple(dropped_constraints),
        changed_constraints=tuple(changed_constraints),
    )


# --------------------------------------------------------------------------
# Type widening
# --------------------------------------------------------------------------

_TYPE_PARTS_RE = re.compile(
    r"^(?P<base>[A-Z_][A-Z0-9_]*(?: [A-Z_][A-Z0-9_]*)*)"
    r"(?:\((?P<args>[^()]*)\))?(?: (?P<suffix>.+))?$"
)
_INT_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_LENGTH_TYPES = frozenset({"VARCHAR", "CHAR", "VARBINARY", "BIT VARYING"})


def _type_parts(data_type: str) -> tuple[str, tuple[int, ...] | None, str] | None:
    match = _TYPE_PARTS_RE.match(data_type)
    if not match:
        return None
    args_text = match.group("args")
    args: tuple[int, ...] | None = None
    if args_text is not None:
        try:
            args = tuple(int(part) for part in args_text.split(","))
        except ValueError:
            return None
    return match.group("base").strip(), args, match.group("suffix") or ""


def is_widening_type_change(before: str, after: str) -> bool:
    """Return ``True`` when every value of type ``before`` fits ``after`` unchanged."""
    if before == after:
        return True
    old, new = _type_parts(before), _type_parts(after)
    if old is None or new is None:
        return False
    old_base, old_args, old_suffix = old
    new_base, new_args, new_suffix = new
    if old_base in _INT_RANK and new_base in _INT_RANK and old_args is None and new_args is None:
        return _INT_RANK[new_base] >= _INT_RANK[old_base]
    if old_base in _FLOAT_RANK and new_base in _FLOAT_RANK and old_args is None and new_args is None:
        return _FLOAT_RANK[new_base] >= _FLOAT_RANK[old_base]
    if old_base in _INT_RANK and new_base == "NUMERIC" and new_args is None:
        return True
    if old_base == "VARCHAR" and new_base == "TEXT" and new_args is None:
        return True
    if old_base != new_base or old_suffix != new_suffix:
        return False
    if old_base in _LENGTH_TYPES:
        if new_args is None:
            return old_base == "VARCHAR"
        if old_args is None or len(old_args) != 1 or len(new_args) != 1:
            return False
        return new_args[0] >= old_args[0]
    if old_base == "NUMERIC":
        if new_args is None:
            return True
        if old_args is None:
            return False
        old_p, old_s = old_args[0], (old_args[1] if len(old_args) > 1 else 0)
        new_p, new_s = new_args[0], (new_args[1] if len(new_args) > 1 else 0)
        return new_s >= old_s and (new_p - new_s) >= (old_p - old_s)
    return False


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrationOperation:
    step: int
    kind: str
    risk: str
    table: str
    target: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "risk": self.risk,
            "table": self.table,
            "target": self.target,
            "forward_sql": self.forward_sql,
            "rollback_sql": self.rollback_sql,
            "reversible": self.reversible,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]
    diff: SchemaDiff = field(default_factory=SchemaDiff)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward_sql for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql)

    @property
    def fully_reversible(self) -> bool:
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
        counts = Counter(op.risk for op in self.operations)
        return {level: counts.get(level, 0) for level in RISK_LEVELS}

    @property
    def has_destructive(self) -> bool:
        return any(op.risk == DESTRUCTIVE for op in self.operations)

    def render_forward(self) -> str:
        return "\n".join(self.forward_sql) + ("\n" if self.operations else "")

    def render_rollback(self) -> str:
        statements = self.rollback_sql
        return "\n".join(statements) + ("\n" if statements else "")

    def to_dict(self) -> dict[str, Any]:
        return {
            "operations": [op.to_dict() for op in self.operations],
            "max_risk": self.max_risk,
            "risk_counts": self.risk_counts,
            "fully_reversible": self.fully_reversible,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "diff": self.diff.to_dict(),
        }


def _name(name: str) -> str:
    return ".".join(quote_identifier(part) for part in name.split("."))


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {_name(table)} {clause};"


def _type_clause(column: Column) -> str:
    text = column.data_type
    if column.collation:
        text += f" COLLATE {quote_identifier(column.collation)}"
    return text


def _drop_constraint(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}")


def _add_constraint(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {render_constraint(constraint)}")


def _drop_index(index: Index) -> str:
    return f"DROP INDEX {_name(index.name)};"


class _Builder:
    def __init__(self) -> None:
        self.ops: list[MigrationOperation] = []

    def add(
        self,
        kind: str,
        risk: str,
        table: str,
        target: str,
        forward: str,
        rollback: str | None,
        reason: str,
    ) -> None:
        self.ops.append(
            MigrationOperation(
                step=len(self.ops) + 1,
                kind=kind,
                risk=risk,
                table=table,
                target=target,
                forward_sql=forward,
                rollback_sql=rollback if risk != DESTRUCTIVE else None,
                reason=reason,
            )
        )


def plan_migration(
    base: SchemaInput, target: SchemaInput, *, allow_destructive: bool = True
) -> MigrationPlan:
    """Build the ordered, risk-classified migration from ``base`` to ``target``."""
    base_schema = _coerce(base, "base")
    target_schema = _coerce(target, "target")
    diff = diff_schemas(base_schema, target_schema)
    new_tables = {t.name for t in diff.added_tables}
    dropped_tables = {t.name for t in diff.dropped_tables}
    b = _Builder()

    def is_fk(constraint: Constraint) -> bool:
        return isinstance(constraint, ForeignKey)

    # 1. drop foreign keys
    for table in diff.dropped_tables:
        for fk in table.foreign_keys:
            if fk.ref_table in dropped_tables:
                b.add(
                    "drop_foreign_key", SAFE, table.name, fk.name,
                    _drop_constraint(table.name, fk), _add_constraint(table.name, fk),
                    f"table {fk.ref_table!r} is dropped by this migration",
                )
    for table, constraint in diff.dropped_constraints:
        if is_fk(constraint):
            b.add(
                "drop_foreign_key", SAFE, table, constraint.name,
                _drop_constraint(table, constraint), _add_constraint(table, constraint),
                "foreign key removed",
            )
    for table, before, _after in diff.changed_constraints:
        if is_fk(before):
            b.add(
                "drop_foreign_key", SAFE, table, before.name,
                _drop_constraint(table, before), _add_constraint(table, before),
                "foreign key definition changed; dropped before re-adding",
            )

    # 2. drop other constraints
    for table, constraint in diff.dropped_constraints:
        if not is_fk(constraint):
            b.add(
                "drop_constraint", SAFE, table, constraint.name,
                _drop_constraint(table, constraint), _add_constraint(table, constraint),
                f"{constraint.kind} constraint removed",
            )
    for table, before, _after in diff.changed_constraints:
        if not is_fk(before):
            b.add(
                "drop_constraint", SAFE, table, before.name,
                _drop_constraint(table, before), _add_constraint(table, before),
                f"{before.kind} constraint definition changed; dropped before re-adding",
            )

    # 3. drop indexes
    for index in diff.dropped_indexes:
        if index.table in dropped_tables:
            continue
        b.add(
            "drop_index", SAFE, index.table, index.name,
            _drop_index(index), render_create_index(index), "index removed",
        )
    for before, _after in diff.changed_indexes:
        b.add(
            "drop_index", SAFE, before.table, before.name,
            _drop_index(before), render_create_index(before),
            "index definition changed; rebuild (drop)",
        )

    # 4. create tables
    for table in diff.added_tables:
        b.add(
            "create_table", SAFE, table.name, table.name,
            render_create_table(table, include_foreign_keys=False),
            f"DROP TABLE {_name(table.name)};", "table added",
        )

    # 5. add columns
    for table, column in diff.added_columns:
        forward = _alter(table, f"ADD COLUMN {render_column_definition(column)}")
        rollback = _alter(table, f"DROP COLUMN {quote_identifier(column.name)}")
        if not column.nullable and column.default is None:
            b.add(
                "add_column", LOCK_WARNING, table, column.name, forward, rollback,
                "NOT NULL column without a default fails on non-empty tables; backfill first",
            )
        else:
            b.add("add_column", SAFE, table, column.name, forward, rollback, "column added")

    # 6. alter columns
    for change in diff.changed_columns:
        table, before, after = change.table, change.before, change.after
        col = quote_identifier(after.name)
        if change.type_changed:
            forward = _alter(table, f"ALTER COLUMN {col} TYPE {_type_clause(after)}")
            rollback = _alter(table, f"ALTER COLUMN {col} TYPE {_type_clause(before)}")
            if before.data_type == after.data_type:
                b.add(
                    "alter_column_type", LOCK_WARNING, table, after.name, forward, rollback,
                    "collation changed; dependent indexes are rebuilt",
                )
            elif is_widening_type_change(before.data_type, after.data_type):
                b.add(
                    "alter_column_type", LOCK_WARNING, table, after.name, forward, rollback,
                    f"widening {before.data_type} -> {after.data_type} may rewrite the table",
                )
            else:
                b.add(
                    "alter_column_type", DESTRUCTIVE, table, after.name, forward, None,
                    f"narrowing or incompatible {before.data_type} -> {after.data_type} "
                    "may truncate or reject data",
                )
    for change in diff.changed_columns:
        table, before, after = change.table, change.before, change.after
        col = quote_identifier(after.name)
        if change.nullability_changed:
            set_nn = _alter(table, f"ALTER COLUMN {col} SET NOT NULL")
            drop_nn = _alter(table, f"ALTER COLUMN {col} DROP NOT NULL")
            if after.nullable:
                b.add("drop_not_null", SAFE, table, after.name, drop_nn, set_nn, "NOT NULL relaxed")
            else:
                b.add(
                    "set_not_null", LOCK_WARNING, table, after.name, set_nn, drop_nn,
                    "NOT NULL enforced; scans the table and fails on existing NULLs",
                )
        if change.default_changed:
            set_new = (
                _alter(table, f"ALTER COLUMN {col} SET DEFAULT {after.default}")
                if after.default is not None
                else _alter(table, f"ALTER COLUMN {col} DROP DEFAULT")
            )
            restore = (
                _alter(table, f"ALTER COLUMN {col} SET DEFAULT {before.default}")
                if before.default is not None
                else _alter(table, f"ALTER COLUMN {col} DROP DEFAULT")
            )
            kind = "set_default" if after.default is not None else "drop_default"
            b.add(kind, SAFE, table, after.name, set_new, restore, "column default changed")

    # 7. add constraints (non-FK)
    for table, constraint in diff.added_constraints:
        if not is_fk(constraint):
            b.add(
                "add_constraint", LOCK_WARNING, table, constraint.name,
                _add_constraint(table, constraint), _drop_constraint(table, constraint),
                f"{constraint.kind} constraint added; validates existing rows under lock",
            )
    for table, _before, after in diff.changed_constraints:
        if not is_fk(after):
            b.add(
                "add_constraint", LOCK_WARNING, table, after.name,
                _add_constraint(table, after), _drop_constraint(table, after),
                f"{after.kind} constraint definition changed; re-added",
            )

    # 8. create indexes
    rebuilt = {after.name for _before, after in diff.changed_indexes}
    for index in sorted(
        list(diff.added_indexes) + [after for _b, after in diff.changed_indexes],
        key=lambda i: i.name,
    ):
        on_new = index.table in new_tables
        reason = (
            "index definition changed; rebuild (create)" if index.name in rebuilt
            else "index added on a new table" if on_new
            else "index added; building it locks writes on an existing table"
        )
        b.add(
            "create_index", SAFE if on_new else LOCK_WARNING, index.table, index.name,
            render_create_index(index), _drop_index(index), reason,
        )

    # 9. add foreign keys
    for table in diff.added_tables:
        for fk in table.foreign_keys:
            b.add(
                "add_foreign_key", SAFE, table.name, fk.name,
                _add_constraint(table.name, fk), _drop_constraint(table.name, fk),
                "foreign key on a new table",
            )
    fk_adds = [(t, c) for t, c in diff.added_constraints if is_fk(c)]
    fk_adds += [(t, a) for t, _b, a in diff.changed_constraints if is_fk(a)]
    for table, fk in sorted(fk_adds, key=lambda item: (item[0], item[1].name)):
        b.add(
            "add_foreign_key", LOCK_WARNING, table, fk.name,
            _add_constraint(table, fk), _drop_constraint(table, fk),
            "foreign key added; validates existing rows and locks both tables",
        )

    # 10. drop columns
    for table, column in diff.dropped_columns:
        b.add(
            "drop_column", DESTRUCTIVE, table, column.name,
            _alter(table, f"DROP COLUMN {quote_identifier(column.name)}"), None,
            "column dropped; its data is lost",
        )

    # 11. drop tables
    for table in diff.dropped_tables:
        b.add(
            "drop_table", DESTRUCTIVE, table.name, table.name,
            f"DROP TABLE {_name(table.name)};", None, "table dropped; its data is lost",
        )

    plan = MigrationPlan(operations=tuple(b.ops), diff=diff)
    if not allow_destructive and plan.has_destructive:
        raise DestructiveMigrationError(
            tuple(op for op in plan.operations if op.risk == DESTRUCTIVE)
        )
    return plan
