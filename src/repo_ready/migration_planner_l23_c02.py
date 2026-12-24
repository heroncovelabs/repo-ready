"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares a base and a target :class:`Schema` (see
:mod:`repo_ready.sql_schema_model_l23_c02`) and returns the
:class:`SchemaChange` records needed to turn one into the other: table
adds/drops, column adds/drops, column type/nullability/default changes,
index adds/drops/rebuilds and constraint adds/drops.  A renamed object shows
up as a drop plus an add, so it is never silently treated as safe.

:func:`plan_migration` turns those changes into an ordered
:class:`MigrationPlan`.  Every :class:`MigrationStep` carries a risk level:

``safe``
    No data loss and no long blocking lock (nullable/defaulted column adds,
    index or constraint drops, default changes, ``DROP NOT NULL``).
``lock_warning``
    No data loss, but the statement rewrites or scans the table, or can fail
    on existing rows (index builds, constraint adds, type widening,
    ``SET NOT NULL``, ``NOT NULL`` column adds without a default).
``destructive``
    Data is lost (table drops, column drops, narrowing or incompatible type
    changes).

Each step carries forward SQL and, when the step is lossless, rollback SQL;
destructive steps have ``rollback_sql=None``.  Steps are ordered so every
statement's dependencies already exist: foreign keys and other constraints
are dropped first, additive changes follow, foreign keys are added after all
tables, indexes and keys exist, and destructive drops come last.  Within a
phase steps are sorted by table and object name, so equal inputs always give
identical plans.  SQL is PostgreSQL-flavoured.

Both schemas are validated first; an invalid schema raises
:class:`~repo_ready.sql_schema_model_l23_c02.SchemaValidationError` and no
plan is produced.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
    quote_ident,
    render_column,
    render_constraint,
    render_create_index,
    render_create_table,
    validate_schema,
)

__all__ = [
    "CHANGE_KINDS",
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationPlan",
    "MigrationStep",
    "SchemaChange",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Change kinds in execution order; this tuple defines the plan's phases.
CHANGE_KINDS = (
    "drop_constraint",
    "drop_index",
    "add_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "rebuild_index",
    "add_index",
    "add_constraint",
    "drop_column",
    "drop_table",
)
_PHASE = {kind: position for position, kind in enumerate(CHANGE_KINDS)}
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_TYPE_RE = re.compile(r"(?P<base>[^(]+)(?:\((?P<args>[^)]*)\))?")

SchemaObject = Table | Column | Index | Constraint


@dataclass(frozen=True)
class SchemaChange:
    """One structural difference; ``before``/``after`` are None for adds/drops."""

    kind: str
    table: str
    name: str
    before: SchemaObject | None = None
    after: SchemaObject | None = None

    def _sort_key(self) -> tuple[int, int, str, str]:
        constraint = self.after if self.kind == "add_constraint" else self.before
        # Drop foreign keys before the keys they reference; add them after.
        is_fk = isinstance(constraint, Constraint) and constraint.kind == FOREIGN_KEY
        sub_phase = int(is_fk) if self.kind == "add_constraint" else int(not is_fk)
        return (_PHASE[self.kind], sub_phase, self.table, self.name)


@dataclass(frozen=True)
class MigrationStep:
    order: int
    kind: str
    table: str
    name: str
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    steps: tuple[MigrationStep, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for step in self.steps for sql in step.forward_sql)

    @property
    def is_reversible(self) -> bool:
        return all(step.reversible for step in self.steps)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Rollback statements in reverse step order, or None if any step is lossy."""
        if not self.is_reversible:
            return None
        return tuple(sql for step in reversed(self.steps) for sql in step.rollback_sql or ())

    @property
    def max_risk(self) -> str:
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    validate_schema(schema)
    return schema


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[SchemaChange, ...]:
    """Return the changes turning ``base`` into ``target`` in execution order."""
    base, target = _coerce(base), _coerce(target)
    old_tables = {t.name: t for t in base.tables}
    new_tables = {t.name: t for t in target.tables}
    changes: list[SchemaChange] = []

    for name, table in new_tables.items():
        if name not in old_tables:
            changes.append(SchemaChange("add_table", name, name, after=table))
            changes += [
                SchemaChange("add_constraint", name, c.name, after=c)
                for c in table.constraints
                if c.kind == FOREIGN_KEY
            ]
    for name, table in old_tables.items():
        if name not in new_tables:
            changes.append(SchemaChange("drop_table", name, name, before=table))
            # Foreign keys between dropped tables would block DROP TABLE ordering.
            changes += [
                SchemaChange("drop_constraint", name, c.name, before=c)
                for c in table.constraints
                if c.kind == FOREIGN_KEY and c.ref_table not in new_tables and c.ref_table != name
            ]
    for name in old_tables.keys() & new_tables.keys():
        changes += _diff_table(old_tables[name], new_tables[name])
    changes += _diff_indexes(base, target, old_tables.keys() & new_tables.keys())
    return tuple(sorted(changes, key=SchemaChange._sort_key))


def _diff_table(old: Table, new: Table) -> list[SchemaChange]:
    changes: list[SchemaChange] = []
    for column in new.columns:
        previous = old.column(column.name)
        if previous is None:
            changes.append(SchemaChange("add_column", new.name, column.name, after=column))
            continue
        for kind, attribute in (
            ("alter_column_type", "data_type"),
            ("alter_column_nullability", "nullable"),
            ("alter_column_default", "default"),
        ):
            if getattr(previous, attribute) != getattr(column, attribute):
                changes.append(SchemaChange(kind, new.name, column.name, previous, column))
    changes += [
        SchemaChange("drop_column", old.name, column.name, before=column)
        for column in old.columns
        if new.column(column.name) is None
    ]
    old_constraints = {c.name: c for c in old.constraints}
    new_constraints = {c.name: c for c in new.constraints}
    for name, constraint in old_constraints.items():
        if new_constraints.get(name) != constraint:
            changes.append(SchemaChange("drop_constraint", old.name, name, before=constraint))
    for name, constraint in new_constraints.items():
        if old_constraints.get(name) != constraint:
            changes.append(SchemaChange("add_constraint", new.name, name, after=constraint))
    return changes


def _diff_indexes(base: Schema, target: Schema, kept_tables: set[str]) -> list[SchemaChange]:
    """Diff indexes; indexes of dropped tables go with the table."""
    old_indexes = {i.name: i for i in base.indexes}
    new_indexes = {i.name: i for i in target.indexes}
    changes: list[SchemaChange] = []
    for name, index in old_indexes.items():
        replacement = new_indexes.get(name)
        if replacement is None:
            if index.table in kept_tables:
                changes.append(SchemaChange("drop_index", index.table, name, before=index))
        elif replacement != index:
            if replacement.table == index.table:
                changes.append(
                    SchemaChange("rebuild_index", index.table, name, index, replacement)
                )
            else:
                if index.table in kept_tables:
                    changes.append(SchemaChange("drop_index", index.table, name, before=index))
                changes.append(
                    SchemaChange("add_index", replacement.table, name, after=replacement)
                )
    changes += [
        SchemaChange("add_index", index.table, name, after=index)
        for name, index in new_indexes.items()
        if name not in old_indexes
    ]
    return changes


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Build the ordered, risk-classified migration plan from ``base`` to ``target``."""
    steps = [
        _plan_step(order, change)
        for order, change in enumerate(diff_schemas(base, target), start=1)
    ]
    return MigrationPlan(steps=tuple(steps))


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _plan_step(order: int, change: SchemaChange) -> MigrationStep:
    risk, reason, forward, rollback = _STEP_BUILDERS[change.kind](change)
    return MigrationStep(
        order=order,
        kind=change.kind,
        table=change.table,
        name=change.name,
        risk=risk,
        reason=reason,
        forward_sql=forward,
        rollback_sql=rollback,
    )


_StepSpec = tuple[str, str, tuple[str, ...], tuple[str, ...] | None]


def _add_table(change: SchemaChange) -> _StepSpec:
    assert isinstance(change.after, Table)
    return (
        SAFE,
        "creates a new empty table",
        (render_create_table(change.after, include_foreign_keys=False),),
        (f"DROP TABLE {quote_ident(change.table)};",),
    )


def _drop_table(change: SchemaChange) -> _StepSpec:
    return (
        DESTRUCTIVE,
        "drops the table and every row in it",
        (f"DROP TABLE {quote_ident(change.table)};",),
        None,
    )


def _add_column(change: SchemaChange) -> _StepSpec:
    column = change.after
    assert isinstance(column, Column)
    if column.nullable or column.default is not None:
        risk, reason = SAFE, "adds a nullable or defaulted column"
    else:
        risk, reason = LOCK_WARNING, "adds a NOT NULL column without a default; fails on non-empty tables"
    return (
        risk,
        reason,
        (_alter(change.table, f"ADD COLUMN {render_column(column)}"),),
        (_alter(change.table, f"DROP COLUMN {quote_ident(column.name)}"),),
    )


def _drop_column(change: SchemaChange) -> _StepSpec:
    return (
        DESTRUCTIVE,
        "drops the column and its data",
        (_alter(change.table, f"DROP COLUMN {quote_ident(change.name)}"),),
        None,
    )


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = _TYPE_RE.fullmatch(data_type)
    assert match is not None
    args = match.group("args")
    return match.group("base"), tuple(int(arg) for arg in args.split(",")) if args else ()


def _is_widening(old_type: str, new_type: str) -> bool:
    """True when every value of ``old_type`` converts losslessly to ``new_type``."""
    old_base, old_args = _split_type(old_type)
    new_base, new_args = _split_type(new_type)
    if old_base in _INTEGER_RANK and new_base in _INTEGER_RANK:
        return _INTEGER_RANK[new_base] > _INTEGER_RANK[old_base]
    if old_base == "REAL":
        return new_base == "DOUBLE PRECISION"
    if old_base == "VARCHAR":
        if new_base == "TEXT" or (new_base == "VARCHAR" and not new_args):
            return True
        return new_base == "VARCHAR" and bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC" and len(old_args) == len(new_args) == 2:
        (old_precision, old_scale), (new_precision, new_scale) = old_args, new_args
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


def _alter_column_type(change: SchemaChange) -> _StepSpec:
    old, new = change.before, change.after
    assert isinstance(old, Column) and isinstance(new, Column)
    forward = (_alter(change.table, f"ALTER COLUMN {quote_ident(new.name)} TYPE {new.data_type}"),)
    if _is_widening(old.data_type, new.data_type):
        return (
            LOCK_WARNING,
            f"widens {old.data_type} to {new.data_type}; may rewrite the table",
            forward,
            (_alter(change.table, f"ALTER COLUMN {quote_ident(old.name)} TYPE {old.data_type}"),),
        )
    return (
        DESTRUCTIVE,
        f"converts {old.data_type} to {new.data_type}; values may be truncated or rejected",
        forward,
        None,
    )


def _alter_column_nullability(change: SchemaChange) -> _StepSpec:
    column = change.after
    assert isinstance(column, Column)
    prefix = f"ALTER COLUMN {quote_ident(column.name)}"
    set_not_null = _alter(change.table, f"{prefix} SET NOT NULL")
    drop_not_null = _alter(change.table, f"{prefix} DROP NOT NULL")
    if column.nullable:
        return SAFE, "relaxes NOT NULL", (drop_not_null,), (set_not_null,)
    return (
        LOCK_WARNING,
        "adds NOT NULL; scans the table and fails if NULLs exist",
        (set_not_null,),
        (drop_not_null,),
    )


def _set_default(table: str, column: Column) -> str:
    prefix = f"ALTER COLUMN {quote_ident(column.name)}"
    if column.default is None:
        return _alter(table, f"{prefix} DROP DEFAULT")
    return _alter(table, f"{prefix} SET DEFAULT {column.default}")


def _alter_column_default(change: SchemaChange) -> _StepSpec:
    old, new = change.before, change.after
    assert isinstance(old, Column) and isinstance(new, Column)
    return (
        SAFE,
        "changes the column default; existing rows are untouched",
        (_set_default(change.table, new),),
        (_set_default(change.table, old),),
    )


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_ident(index.name)};"


def _add_index(change: SchemaChange) -> _StepSpec:
    assert isinstance(change.after, Index)
    return (
        LOCK_WARNING,
        "builds an index; blocks writes to the table while it builds",
        (render_create_index(change.after),),
        (_drop_index_sql(change.after),),
    )


def _drop_index(change: SchemaChange) -> _StepSpec:
    assert isinstance(change.before, Index)
    return (
        SAFE,
        "drops an index; no data is lost",
        (_drop_index_sql(change.before),),
        (render_create_index(change.before),),
    )


def _rebuild_index(change: SchemaChange) -> _StepSpec:
    old, new = change.before, change.after
    assert isinstance(old, Index) and isinstance(new, Index)
    return (
        LOCK_WARNING,
        "rebuilds an index with a new definition; blocks writes while it builds",
        (_drop_index_sql(old), render_create_index(new)),
        (_drop_index_sql(new), render_create_index(old)),
    )


def _add_constraint(change: SchemaChange) -> _StepSpec:
    assert isinstance(change.after, Constraint)
    return (
        LOCK_WARNING,
        f"adds {change.after.kind} constraint; validates existing rows under lock",
        (_alter(change.table, f"ADD {render_constraint(change.after)}"),),
        (_alter(change.table, f"DROP CONSTRAINT {quote_ident(change.name)}"),),
    )


def _drop_constraint(change: SchemaChange) -> _StepSpec:
    assert isinstance(change.before, Constraint)
    return (
        SAFE,
        f"drops {change.before.kind} constraint; no data is lost",
        (_alter(change.table, f"DROP CONSTRAINT {quote_ident(change.name)}"),),
        (_alter(change.table, f"ADD {render_constraint(change.before)}"),),
    )


_STEP_BUILDERS = {
    "add_table": _add_table,
    "drop_table": _drop_table,
    "add_column": _add_column,
    "drop_column": _drop_column,
    "alter_column_type": _alter_column_type,
    "alter_column_nullability": _alter_column_nullability,
    "alter_column_default": _alter_column_default,
    "add_index": _add_index,
    "drop_index": _drop_index,
    "rebuild_index": _rebuild_index,
    "add_constraint": _add_constraint,
    "drop_constraint": _drop_constraint,
}
