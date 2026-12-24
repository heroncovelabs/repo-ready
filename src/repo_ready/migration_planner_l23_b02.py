"""Deterministic SQL schema diff engine and safe migration/rollback planner.

Pure standard library.  Builds on :mod:`repo_ready.sql_schema_model_l23_b02`.

:func:`diffSchemas` compares a *base* and a *target* schema (each a
:class:`~repo_ready.sql_schema_model_l23_b02.Schema` or DDL text) and returns a
:class:`SchemaDiff` listing added/dropped tables, added/dropped/changed columns,
added/dropped/changed indexes and added/dropped/changed constraints.  Both
schemas are validated first, so duplicate names or invalid foreign-key targets
fail closed with :class:`~repo_ready.sql_schema_model_l23_b02.SchemaValidationError`.

:func:`planMigration` turns the diff into an ordered :class:`MigrationPlan` of
:class:`MigrationOperation` records.  Every operation carries a risk level:

``safe``
    Metadata-only or additive changes that cannot lose data and take no
    long-held lock: creating a table, adding a nullable column or a column
    with a default, dropping ``NOT NULL``, changing a default, creating an
    index or constraint on a table created in the same plan.
``lock_warning``
    Changes that keep data but scan/rewrite a table or hold a strong lock:
    widening a column type, adding ``NOT NULL``, adding a ``NOT NULL`` column
    without a default, creating/dropping/rebuilding an index on an existing
    table, adding/dropping/rebuilding a constraint on an existing table.
``destructive``
    Changes that lose data: dropping a table or column, narrowing or
    otherwise converting a column type in a lossy way.

Each operation has forward SQL and, when the change is lossless, rollback SQL
that reverses it.  Destructive operations have no rollback
(``reversible`` is ``False``).  :attr:`MigrationPlan.rollback_sql` replays the
rollback of every reversible operation in reverse order.

Forward steps are ordered so the script runs cleanly: foreign keys, indexes and
constraints that go away are dropped first; then tables are created, columns
added and altered, columns dropped; then new constraints, indexes and foreign
keys are created; finally tables are dropped (referencing tables before the
tables they reference).  Within a phase, operations are ordered by table and
object name.  Nothing depends on input order, the clock or the environment.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parseDdl,
    quoteIdentifier,
    renderColumnDefinition,
    renderConstraint,
    renderCreateIndex,
    renderCreateTable,
    splitType,
    validateSchema,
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
    "SchemaValidationError",
    "classifyTypeChange",
    "diffSchemas",
    "diff_schemas",
    "planMigration",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"

#: Risk levels, from least to most severe.
RISK_LEVELS: tuple[str, ...] = (SAFE, LOCK_WARNING, DESTRUCTIVE)

OPERATION_KINDS: tuple[str, ...] = (
    "drop_foreign_key",
    "drop_index",
    "drop_constraint",
    "create_table",
    "add_column",
    "alter_column_type",
    "set_not_null",
    "drop_not_null",
    "set_default",
    "drop_default",
    "drop_column",
    "add_constraint",
    "rebuild_constraint",
    "create_index",
    "rebuild_index",
    "add_foreign_key",
    "rebuild_foreign_key",
    "drop_table",
)


# --------------------------------------------------------------------------- diff model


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
        return self.before.data_type != self.after.data_type

    @property
    def nullability_changed(self) -> bool:
        return self.before.nullable != self.after.nullable

    @property
    def default_changed(self) -> bool:
        return self.before.default != self.after.default


@dataclass(frozen=True)
class SchemaDiff:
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
        return not any(getattr(self, name) for name in self.__dataclass_fields__)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added_tables": [t.name for t in self.added_tables],
            "dropped_tables": [t.name for t in self.dropped_tables],
            "added_columns": [f"{t}.{c.name}" for t, c in self.added_columns],
            "dropped_columns": [f"{t}.{c.name}" for t, c in self.dropped_columns],
            "changed_columns": [
                {"column": f"{c.table}.{c.name}", "before": c.before.to_dict(), "after": c.after.to_dict()}
                for c in self.changed_columns
            ],
            "added_indexes": [i.name for i in self.added_indexes],
            "dropped_indexes": [i.name for i in self.dropped_indexes],
            "changed_indexes": [before.name for before, _after in self.changed_indexes],
            "added_constraints": [f"{t}.{c.name}" for t, c in self.added_constraints],
            "dropped_constraints": [f"{t}.{c.name}" for t, c in self.dropped_constraints],
            "changed_constraints": [f"{t}.{before.name}" for t, before, _after in self.changed_constraints],
        }


def _coerce(schema: Schema | str, label: str) -> Schema:
    if isinstance(schema, str):
        return parseDdl(schema)
    if isinstance(schema, Schema):
        return validateSchema(schema)
    raise TypeError(f"{label} must be a Schema or DDL text, not {type(schema).__name__}")


def diffSchemas(base: Schema | str, target: Schema | str) -> SchemaDiff:
    """Compute the deterministic structural difference from ``base`` to ``target``."""
    return _diff(_coerce(base, "base"), _coerce(target, "target"))


def _diff(base_schema: Schema, target_schema: Schema) -> SchemaDiff:
    base_tables = {t.name: t for t in base_schema.tables}
    target_tables = {t.name: t for t in target_schema.tables}

    added_tables = tuple(target_tables[n] for n in sorted(target_tables.keys() - base_tables.keys()))
    dropped_tables = tuple(base_tables[n] for n in sorted(base_tables.keys() - target_tables.keys()))

    added_columns: list[tuple[str, Column]] = []
    dropped_columns: list[tuple[str, Column]] = []
    changed_columns: list[ColumnChange] = []
    added_constraints: list[tuple[str, Constraint]] = []
    dropped_constraints: list[tuple[str, Constraint]] = []
    changed_constraints: list[tuple[str, Constraint, Constraint]] = []
    for name in sorted(base_tables.keys() & target_tables.keys()):
        before, after = base_tables[name], target_tables[name]
        before_columns = {c.name: c for c in before.columns}
        after_columns = {c.name: c for c in after.columns}
        for column in after.columns:  # keep definition order for added columns
            if column.name not in before_columns:
                added_columns.append((name, column))
        for column_name in sorted(before_columns.keys() - after_columns.keys()):
            dropped_columns.append((name, before_columns[column_name]))
        for column_name in sorted(before_columns.keys() & after_columns.keys()):
            if before_columns[column_name] != after_columns[column_name]:
                changed_columns.append(ColumnChange(name, before_columns[column_name], after_columns[column_name]))
        before_constraints = {c.name: c for c in before.constraints}
        after_constraints = {c.name: c for c in after.constraints}
        for cname in sorted(after_constraints.keys() - before_constraints.keys()):
            added_constraints.append((name, after_constraints[cname]))
        for cname in sorted(before_constraints.keys() - after_constraints.keys()):
            dropped_constraints.append((name, before_constraints[cname]))
        for cname in sorted(before_constraints.keys() & after_constraints.keys()):
            if before_constraints[cname] != after_constraints[cname]:
                changed_constraints.append((name, before_constraints[cname], after_constraints[cname]))

    base_indexes = {i.name: i for i in base_schema.indexes}
    target_indexes = {i.name: i for i in target_schema.indexes}
    added_indexes = []
    dropped_indexes = []
    changed_indexes = []
    for index_name in sorted(base_indexes.keys() | target_indexes.keys()):
        before_index = base_indexes.get(index_name)
        after_index = target_indexes.get(index_name)
        if before_index is None:
            added_indexes.append(after_index)
        elif after_index is None:
            if before_index.table in target_tables:  # indexes of dropped tables go with the table
                dropped_indexes.append(before_index)
        elif before_index != after_index:
            if before_index.table not in target_tables:
                added_indexes.append(after_index)
            elif after_index.table not in base_tables:
                dropped_indexes.append(before_index)
                added_indexes.append(after_index)
            else:
                changed_indexes.append((before_index, after_index))

    return SchemaDiff(
        added_tables=added_tables,
        dropped_tables=dropped_tables,
        added_columns=tuple(added_columns),
        dropped_columns=tuple(dropped_columns),
        changed_columns=tuple(changed_columns),
        added_indexes=tuple(added_indexes),  # type: ignore[arg-type]
        dropped_indexes=tuple(dropped_indexes),
        changed_indexes=tuple(changed_indexes),
        added_constraints=tuple(added_constraints),
        dropped_constraints=tuple(dropped_constraints),
        changed_constraints=tuple(changed_constraints),
    )


diff_schemas = diffSchemas


# --------------------------------------------------------------------------- type changes

_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_INTEGER_DIGITS = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}
_TEXTUAL = {"CHAR", "VARCHAR", "TEXT"}


def classifyTypeChange(before: str, after: str) -> str:
    """Return ``"widening"`` when every ``before`` value fits ``after`` losslessly, else ``"lossy"``."""
    if before == after:
        return "widening"
    b_base, b_params = splitType(before)
    a_base, a_params = splitType(after)
    if b_base in _INTEGER_RANK and a_base in _INTEGER_RANK:
        return "widening" if _INTEGER_RANK[a_base] >= _INTEGER_RANK[b_base] else "lossy"
    if b_base in _FLOAT_RANK and a_base in _FLOAT_RANK:
        return "widening" if _FLOAT_RANK[a_base] >= _FLOAT_RANK[b_base] else "lossy"
    if b_base in _TEXTUAL and a_base in _TEXTUAL:
        if a_base == "TEXT" or (a_base == "VARCHAR" and a_params is None):
            return "widening"
        if b_base == "TEXT" or b_params is None:
            return "lossy"
        if a_base == "CHAR" and b_base == "VARCHAR":
            return "lossy"  # CHAR pads values, so it is not a faithful superset
        return "widening" if a_params and b_params and a_params[0] >= b_params[0] else "lossy"
    if a_base == "NUMERIC":
        if a_params is None:
            return "widening" if b_base in _INTEGER_RANK or b_base == "NUMERIC" else "lossy"
        a_precision = a_params[0]
        a_scale = a_params[1] if len(a_params) > 1 else 0
        if b_base in _INTEGER_RANK:
            return "widening" if a_precision - a_scale >= _INTEGER_DIGITS[b_base] else "lossy"
        if b_base == "NUMERIC" and b_params is not None:
            b_precision = b_params[0]
            b_scale = b_params[1] if len(b_params) > 1 else 0
            if a_scale >= b_scale and a_precision - a_scale >= b_precision - b_scale:
                return "widening"
        return "lossy"
    if b_base == "TIMESTAMP" and a_base == "TIMESTAMP" or b_base == "TIMESTAMPTZ" and a_base == "TIMESTAMPTZ":
        b_p = b_params[0] if b_params else 6
        a_p = a_params[0] if a_params else 6
        return "widening" if a_p >= b_p else "lossy"
    return "lossy"


# --------------------------------------------------------------------------- operations


@dataclass(frozen=True)
class MigrationOperation:
    order: int
    kind: str
    risk: str
    table: str
    subject: str | None
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    reason: str

    @property
    def reversible(self) -> bool:
        return bool(self.rollback_sql)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": self.order,
            "kind": self.kind,
            "risk": self.risk,
            "table": self.table,
            "subject": self.subject,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "reversible": self.reversible,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    diff: SchemaDiff
    operations: tuple[MigrationOperation, ...] = field(default_factory=tuple)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements of every reversible operation, last operation first."""
        return tuple(sql for op in reversed(self.operations) for sql in op.rollback_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def fully_reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def max_risk(self) -> str:
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index)

    @property
    def risk_counts(self) -> dict[str, int]:
        counts = {level: 0 for level in RISK_LEVELS}
        for op in self.operations:
            counts[op.risk] += 1
        return counts

    def operations_with_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        if risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level {risk!r}")
        return tuple(op for op in self.operations if op.risk == risk)

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_risk": self.max_risk,
            "risk_counts": self.risk_counts,
            "fully_reversible": self.fully_reversible,
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "diff": self.diff.to_dict(),
        }


@dataclass
class _Draft:
    phase: int
    sort_key: tuple
    kind: str
    risk: str
    table: str
    subject: str | None
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    reason: str


_PHASE = {kind: position for position, kind in enumerate(OPERATION_KINDS)}
# Column alterations on one column share a phase so they stay grouped per column.
for _kind in ("alter_column_type", "set_not_null", "drop_not_null", "set_default", "drop_default"):
    _PHASE[_kind] = _PHASE["alter_column_type"]
_ALTER_ORDER = {"drop_default": 0, "alter_column_type": 1, "drop_not_null": 2, "set_not_null": 3, "set_default": 4}


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quoteIdentifier(table)} {clause};"


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quoteIdentifier(constraint.name)}")


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {renderConstraint(constraint)}")


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quoteIdentifier(index.name)};"


def _drop_table_order(tables: Iterable[Table]) -> tuple[list[Table], list[tuple[str, Constraint]]]:
    """Order dropped tables so referencing tables go first; break cycles by dropping FKs."""
    remaining = {t.name: t for t in tables}
    ordered: list[Table] = []
    broken: list[tuple[str, Constraint]] = []
    removed_fks: set[tuple[str, str]] = set()

    def referenced_by_others(name: str) -> bool:
        for other in remaining.values():
            if other.name == name:
                continue
            for fk in other.foreign_keys:
                if fk.ref_table == name and (other.name, fk.name) not in removed_fks:
                    return True
        return False

    while remaining:
        free = sorted(n for n in remaining if not referenced_by_others(n))
        if free:
            for name in free:
                ordered.append(remaining.pop(name))
            continue
        # cycle: drop the outgoing in-set foreign keys of the alphabetically first table
        victim = remaining[sorted(remaining)[0]]
        for fk in victim.foreign_keys:
            if fk.ref_table in remaining and fk.ref_table != victim.name and (victim.name, fk.name) not in removed_fks:
                removed_fks.add((victim.name, fk.name))
                broken.append((victim.name, fk))
    return ordered, broken


def _column_drafts(change: ColumnChange) -> list[_Draft]:
    drafts: list[_Draft] = []
    table, before, after = change.table, change.before, change.after
    col = quoteIdentifier(after.name)
    key = (table, after.name)

    def add(kind: str, risk: str, forward: str, rollback: str | None, reason: str) -> None:
        drafts.append(
            _Draft(
                _PHASE[kind], key + (_ALTER_ORDER[kind],), kind, risk, table, after.name,
                (forward,), (rollback,) if rollback else (), reason,
            )
        )

    if change.default_changed and after.default is None:
        add("drop_default", SAFE, _alter(table, f"ALTER COLUMN {col} DROP DEFAULT"),
            _alter(table, f"ALTER COLUMN {col} SET DEFAULT {before.default}"), "removes a column default")
    if change.type_changed:
        if classifyTypeChange(before.data_type, after.data_type) == "widening":
            add("alter_column_type", LOCK_WARNING,
                _alter(table, f"ALTER COLUMN {col} TYPE {after.data_type}"),
                _alter(table, f"ALTER COLUMN {col} TYPE {before.data_type}"),
                f"widens {before.data_type} to {after.data_type}; may rewrite the table under an exclusive lock")
        else:
            add("alter_column_type", DESTRUCTIVE,
                _alter(table, f"ALTER COLUMN {col} TYPE {after.data_type} USING {col}::{after.data_type}"),
                None,
                f"converts {before.data_type} to {after.data_type}, which can truncate or reject existing values")
    if change.nullability_changed:
        if after.nullable:
            add("drop_not_null", SAFE, _alter(table, f"ALTER COLUMN {col} DROP NOT NULL"),
                _alter(table, f"ALTER COLUMN {col} SET NOT NULL"), "relaxes NOT NULL (metadata only)")
        else:
            add("set_not_null", LOCK_WARNING, _alter(table, f"ALTER COLUMN {col} SET NOT NULL"),
                _alter(table, f"ALTER COLUMN {col} DROP NOT NULL"),
                "adds NOT NULL; scans the whole table under an exclusive lock and fails if NULLs exist")
    if change.default_changed and after.default is not None:
        rollback = (
            _alter(table, f"ALTER COLUMN {col} SET DEFAULT {before.default}")
            if before.default is not None
            else _alter(table, f"ALTER COLUMN {col} DROP DEFAULT")
        )
        add("set_default", SAFE, _alter(table, f"ALTER COLUMN {col} SET DEFAULT {after.default}"), rollback,
            "changes a column default (metadata only)")
    return drafts


def planMigration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan ordered, risk-classified forward and rollback SQL from ``base`` to ``target``."""
    base_schema = _coerce(base, "base")
    target_schema = _coerce(target, "target")
    diff = _diff(base_schema, target_schema)
    new_tables = {t.name for t in diff.added_tables}
    drafts: list[_Draft] = []

    def draft(kind: str, risk: str, table: str, subject: str | None, forward: Iterable[str],
              rollback: Iterable[str], reason: str, key: tuple = ()) -> None:
        drafts.append(
            _Draft(_PHASE[kind], key or (table, subject or ""), kind, risk, table, subject,
                   tuple(forward), tuple(rollback), reason)
        )

    # ---- tables
    for table in diff.added_tables:
        draft("create_table", SAFE, table.name, None, [renderCreateTable(table, include_foreign_keys=False)],
              [f"DROP TABLE {quoteIdentifier(table.name)};"], "creates a new table")
        for fk in table.foreign_keys:
            draft("add_foreign_key", SAFE, table.name, fk.name, [_add_constraint_sql(table.name, fk)],
                  [_drop_constraint_sql(table.name, fk)], "adds a foreign key on a new, empty table")
        for index in target_schema.indexes_for(table.name):
            draft("create_index", SAFE, table.name, index.name, [renderCreateIndex(index)],
                  [_drop_index_sql(index)], "creates an index on a new, empty table")

    ordered_drops, broken_fks = _drop_table_order(diff.dropped_tables)
    for table_name, fk in broken_fks:
        draft("drop_foreign_key", LOCK_WARNING, table_name, fk.name, [_drop_constraint_sql(table_name, fk)], [],
              "drops a foreign key to break a reference cycle between dropped tables")
    for position, table in enumerate(ordered_drops):
        draft("drop_table", DESTRUCTIVE, table.name, None, [f"DROP TABLE {quoteIdentifier(table.name)};"], [],
              "drops a table and all of its rows; not reversible without a data restore", key=(position,))

    # ---- columns
    for position, (table, column) in enumerate(diff.added_columns):
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "adds a nullable or defaulted column (metadata only)"
        else:
            risk, reason = LOCK_WARNING, "adds a NOT NULL column without a default; fails on a non-empty table"
        draft("add_column", risk, table, column.name, [_alter(table, f"ADD COLUMN {renderColumnDefinition(column)}")],
              [_alter(table, f"DROP COLUMN {quoteIdentifier(column.name)}")], reason, key=(table, position))
    for table, column in diff.dropped_columns:
        draft("drop_column", DESTRUCTIVE, table, column.name,
              [_alter(table, f"DROP COLUMN {quoteIdentifier(column.name)}")], [],
              "drops a column and its data; not reversible without a data restore")
    for change in diff.changed_columns:
        drafts.extend(_column_drafts(change))

    # ---- constraints on surviving tables
    dropped_column_keys = {(t, c.name) for t, c in diff.dropped_columns}
    dropped_table_names = {t.name for t in diff.dropped_tables}

    def restorable_constraint(table: str, constraint: Constraint) -> bool:
        if any((table, c) in dropped_column_keys for c in constraint.columns):
            return False
        if constraint.kind == FOREIGN_KEY:
            if constraint.ref_table in dropped_table_names:
                return False
            if any((constraint.ref_table, c) in dropped_column_keys for c in constraint.ref_columns):
                return False
        return True

    for table, constraint in diff.dropped_constraints:
        kind = "drop_foreign_key" if constraint.kind == FOREIGN_KEY else "drop_constraint"
        reason = f"drops {constraint.kind.replace('_', ' ')} constraint; takes an exclusive lock"
        rollback: list[str] = [_add_constraint_sql(table, constraint)]
        if not restorable_constraint(table, constraint):
            rollback = []
            reason += "; a constrained column or referenced table is dropped so it cannot be restored"
        draft(kind, LOCK_WARNING, table, constraint.name, [_drop_constraint_sql(table, constraint)], rollback, reason)
    for table, constraint in diff.added_constraints:
        kind = "add_foreign_key" if constraint.kind == FOREIGN_KEY else "add_constraint"
        draft(kind, LOCK_WARNING, table, constraint.name, [_add_constraint_sql(table, constraint)],
              [_drop_constraint_sql(table, constraint)],
              f"adds {constraint.kind.replace('_', ' ')} constraint; validates existing rows under lock")
    for table, before, after in diff.changed_constraints:
        kind = "rebuild_foreign_key" if after.kind == FOREIGN_KEY else "rebuild_constraint"
        # drop happens early, re-add late: split into two drafts in the right phases
        drop_kind = "drop_foreign_key" if before.kind == FOREIGN_KEY else "drop_constraint"
        draft(drop_kind, LOCK_WARNING, table, before.name, [_drop_constraint_sql(table, before)],
              [_add_constraint_sql(table, before)] if restorable_constraint(table, before) else [],
              "drops a changed constraint before re-creating it")
        draft(kind, LOCK_WARNING, table, after.name, [_add_constraint_sql(table, after)],
              [_drop_constraint_sql(table, after)],
              "re-creates a changed constraint; validates existing rows under lock")

    # ---- indexes on surviving tables
    for index in diff.dropped_indexes:
        restorable = not any((index.table, c) in dropped_column_keys for c in index.columns)
        draft("drop_index", LOCK_WARNING, index.table, index.name, [_drop_index_sql(index)],
              [renderCreateIndex(index)] if restorable else [],
              "drops an index; takes an exclusive lock and may slow queries"
              + ("" if restorable else "; an indexed column is dropped so it cannot be restored"))
    for index in diff.added_indexes:
        if index.table in new_tables:
            continue  # already planned with its table
        draft("create_index", LOCK_WARNING, index.table, index.name, [renderCreateIndex(index)],
              [_drop_index_sql(index)], "builds an index on an existing table; blocks writes while it builds")
    for before, after in diff.changed_indexes:
        restorable = not any((before.table, c) in dropped_column_keys for c in before.columns)
        draft("drop_index", LOCK_WARNING, before.table, before.name, [_drop_index_sql(before)],
              [renderCreateIndex(before)] if restorable else [],
              "drops a changed index before rebuilding it")
        draft("rebuild_index", LOCK_WARNING, after.table, after.name, [renderCreateIndex(after)],
              [_drop_index_sql(after)], "rebuilds an index with a new definition; blocks writes while it builds")

    drafts.sort(key=lambda d: (d.phase, d.sort_key, d.kind, d.subject or ""))
    operations = tuple(
        MigrationOperation(
            order=position + 1, kind=d.kind, risk=d.risk, table=d.table, subject=d.subject,
            forward_sql=d.forward_sql, rollback_sql=d.rollback_sql, reason=d.reason,
        )
        for position, d in enumerate(drafts)
    )
    return MigrationPlan(diff=diff, operations=operations)


plan_migration = planMigration
