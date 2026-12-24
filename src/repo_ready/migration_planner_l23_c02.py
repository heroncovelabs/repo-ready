"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares two validated
:class:`~repo_ready.sql_schema_model_l23_c02.Schema` objects and returns
:class:`SchemaChange` records for added/dropped tables, added/dropped columns,
column type/default/nullability changes, and added/dropped/rebuilt indexes and
constraints.  Foreign keys of added or dropped tables are reported as separate
constraint changes so that tables can be created and dropped in any order.

:func:`plan_migration` turns those changes into :class:`MigrationOperation`
steps.  Each step carries one forward SQL statement, a risk level and, when
the step loses no data, the SQL that undoes it:

- ``safe``: metadata-only or touches empty, freshly created tables;
- ``lock_warning``: no data loss, but scans, rewrites or locks an existing
  table (index builds, ``SET NOT NULL``, type widening, validating
  constraints, ``NOT NULL`` column additions);
- ``destructive``: drops or may truncate data (table/column drops, narrowing
  or incompatible type changes); these steps have no rollback.

Steps are emitted in a fixed phase order — drop foreign keys, drop other
constraints, drop indexes, drop columns, drop tables, create tables, add
columns, alter columns, add constraints, add indexes, add foreign keys — and
by table and object name within a phase, so equal inputs always yield the
same plan.  The plan's rollback is the reversed per-step rollback and is only
offered when every step is reversible.  Only the Python standard library is
used.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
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
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaChange",
    "diff_schemas",
    "is_widening_type_change",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_PHASES = (
    "drop_foreign_key",
    "drop_constraint",
    "drop_index",
    "drop_column",
    "drop_table",
    "add_table",
    "add_column",
    "alter_column_type",
    "alter_column_default",
    "alter_column_nullability",
    "add_constraint",
    "add_index",
    "add_foreign_key",
)
_TYPE_RE = re.compile(r"(?P<base>[A-Z][A-Z ]*?)(?:\((?P<args>\d+(?:,\d+)*)\))?")
_NUMERIC_LADDERS = (("SMALLINT", "INTEGER", "BIGINT"), ("REAL", "DOUBLE PRECISION"))

SchemaObject = Table | Column | Index | Constraint


@dataclass(frozen=True)
class SchemaChange:
    """One structural difference; ``name`` is the table, column, index or constraint."""

    kind: str
    table: str
    name: str
    before: SchemaObject | None = None
    after: SchemaObject | None = None


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    name: str
    risk: str
    reason: str
    forward_sql: str
    rollback_sql: str | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(operation.forward_sql for operation in self.operations)

    @property
    def reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Statements undoing the whole plan, or ``None`` if any step loses data."""
        if not self.reversible:
            return None
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql)

    @property
    def risk(self) -> str:
        """The highest risk level of any step (``safe`` for an empty plan)."""
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)


# --- diff -------------------------------------------------------------------


def _diff_named(
    noun: str,
    before: Iterable[Index | Constraint],
    after: Iterable[Index | Constraint],
    table_of: Callable[[Index | Constraint], str],
) -> list[SchemaChange]:
    old = {item.name: item for item in before}
    new = {item.name: item for item in after}
    changes = []
    for name in sorted(old.keys() | new.keys()):
        previous, current = old.get(name), new.get(name)
        if current is None:
            changes.append(SchemaChange(f"drop_{noun}", table_of(previous), name, before=previous))
        elif previous is None:
            changes.append(SchemaChange(f"add_{noun}", table_of(current), name, after=current))
        elif previous != current:
            changes.append(
                SchemaChange(f"rebuild_{noun}", table_of(current), name, previous, current)
            )
    return changes


def _diff_columns(old: Table, new: Table) -> list[SchemaChange]:
    changes = [
        SchemaChange("drop_column", old.name, column.name, before=column)
        for column in old.columns
        if new.column(column.name) is None
    ]
    for column in new.columns:
        previous = old.column(column.name)
        if previous is None:
            changes.append(SchemaChange("add_column", new.name, column.name, after=column))
            continue
        for kind, field in (
            ("alter_column_type", "data_type"),
            ("alter_column_default", "default"),
            ("alter_column_nullability", "nullable"),
        ):
            if getattr(previous, field) != getattr(column, field):
                changes.append(SchemaChange(kind, new.name, column.name, previous, column))
    return changes


def _foreign_keys(table: Table) -> list[Constraint]:
    return [constraint for constraint in table.constraints if constraint.kind == FOREIGN_KEY]


def diff_schemas(base: Schema, target: Schema) -> tuple[SchemaChange, ...]:
    """Return every structural change turning ``base`` into ``target``, in stable order."""
    changes: list[SchemaChange] = []
    for name in sorted({t.name for t in base.tables} | {t.name for t in target.tables}):
        old, new = base.table(name), target.table(name)
        if old is None:
            changes.append(SchemaChange("add_table", name, name, after=new))
            changes.extend(
                SchemaChange("add_constraint", name, fk.name, after=fk) for fk in _foreign_keys(new)
            )
        elif new is None:
            changes.extend(
                SchemaChange("drop_constraint", name, fk.name, before=fk)
                for fk in _foreign_keys(old)
            )
            changes.append(SchemaChange("drop_table", name, name, before=old))
        else:
            changes.extend(_diff_columns(old, new))
            changes.extend(
                _diff_named("constraint", old.constraints, new.constraints, lambda _: name)
            )
    changes.extend(_diff_named("index", base.indexes, target.indexes, lambda index: index.table))
    return tuple(changes)


# --- risk and SQL -----------------------------------------------------------


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = _TYPE_RE.fullmatch(data_type)
    if match is None:
        return data_type, ()
    args = match.group("args")
    return match.group("base"), tuple(int(arg) for arg in args.split(",")) if args else ()


def is_widening_type_change(old: str, new: str) -> bool:
    """True when every value of normalized type ``old`` fits losslessly in ``new``."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    for ladder in _NUMERIC_LADDERS:
        if old_base in ladder and new_base in ladder:
            return ladder.index(new_base) > ladder.index(old_base)
    if old_base == "VARCHAR" and new_base == "TEXT":
        return True
    if old_base != new_base or not old_args:
        return False
    if old_base == "VARCHAR":
        return not new_args or new_args[0] > old_args[0]
    if old_base == "CHAR":
        return bool(new_args) and new_args[0] > old_args[0]
    if old_base == "NUMERIC":
        if not new_args:
            return True
        old_precision, old_scale = (*old_args, 0)[:2]
        new_precision, new_scale = (*new_args, 0)[:2]
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


Step = tuple[str, MigrationOperation]


def _step(phase: str, change: SchemaChange, risk: str, reason: str, forward: str,
          rollback: str | None) -> list[Step]:
    operation = MigrationOperation(
        change.kind, change.table, change.name, risk, reason, forward, rollback
    )
    return [(phase, operation)]


def _alter_table(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_ident(table)} {clause};"


def _alter_column(change: SchemaChange, clause: str) -> str:
    return _alter_table(change.table, f"ALTER COLUMN {quote_ident(change.name)} {clause}")


def _plan_add_table(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    forward = render_create_table(change.after, include_foreign_keys=False) + ";"
    return _step("add_table", change, SAFE, "creates a new empty table", forward,
                 f"DROP TABLE {quote_ident(change.table)};")


def _plan_drop_table(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    return _step("drop_table", change, DESTRUCTIVE, "drops the table and all of its rows",
                 f"DROP TABLE {quote_ident(change.table)};", None)


def _plan_add_column(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    column = change.after
    if column.nullable:
        risk, reason = SAFE, "adds a nullable column"
    else:
        risk, reason = LOCK_WARNING, "adds a NOT NULL column, which must fill every existing row"
    return _step("add_column", change, risk, reason,
                 _alter_table(change.table, f"ADD COLUMN {render_column(column)}"),
                 _alter_table(change.table, f"DROP COLUMN {quote_ident(change.name)}"))


def _plan_drop_column(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    return _step("drop_column", change, DESTRUCTIVE, "drops the column and its data",
                 _alter_table(change.table, f"DROP COLUMN {quote_ident(change.name)}"), None)


def _plan_alter_column_type(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    old, new = change.before.data_type, change.after.data_type
    forward = _alter_column(change, f"TYPE {new}")
    if is_widening_type_change(old, new):
        return _step("alter_column_type", change, LOCK_WARNING,
                     f"widens {old} to {new}; may rewrite the table under lock",
                     forward, _alter_column(change, f"TYPE {old}"))
    return _step("alter_column_type", change, DESTRUCTIVE,
                 f"changes {old} to {new}, which can truncate or reject existing values",
                 forward, None)


def _set_default(change: SchemaChange, default: str | None) -> str:
    return _alter_column(change, f"SET DEFAULT {default}" if default is not None else "DROP DEFAULT")


def _plan_alter_column_default(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    return _step("alter_column_default", change, SAFE, "changes the column default",
                 _set_default(change, change.after.default),
                 _set_default(change, change.before.default))


def _plan_alter_column_nullability(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    if change.after.nullable:
        return _step("alter_column_nullability", change, SAFE, "allows NULL values",
                     _alter_column(change, "DROP NOT NULL"), _alter_column(change, "SET NOT NULL"))
    return _step("alter_column_nullability", change, LOCK_WARNING,
                 "SET NOT NULL scans the table under lock and fails if NULLs exist",
                 _alter_column(change, "SET NOT NULL"), _alter_column(change, "DROP NOT NULL"))


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"ADD {render_constraint(constraint)}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter_table(table, f"DROP CONSTRAINT {quote_ident(constraint.name)}")


def _plan_add_constraint(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    constraint = change.after
    phase = "add_foreign_key" if constraint.kind == FOREIGN_KEY else "add_constraint"
    if change.table in new_tables:
        risk, reason = SAFE, "adds a constraint to a new empty table"
    else:
        risk, reason = LOCK_WARNING, "adds a constraint, validating existing rows under lock"
    return _step(phase, change, risk, reason, _add_constraint_sql(change.table, constraint),
                 _drop_constraint_sql(change.table, constraint))


def _plan_drop_constraint(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    constraint = change.before
    phase = "drop_foreign_key" if constraint.kind == FOREIGN_KEY else "drop_constraint"
    return _step(phase, change, SAFE, "drops a constraint; no data is removed",
                 _drop_constraint_sql(change.table, constraint),
                 _add_constraint_sql(change.table, constraint))


def _plan_add_index(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    if change.table in new_tables:
        risk, reason = SAFE, "builds an index on a new empty table"
    else:
        risk, reason = LOCK_WARNING, "builds an index, blocking writes to the table"
    return _step("add_index", change, risk, reason, render_create_index(change.after) + ";",
                 f"DROP INDEX {quote_ident(change.name)};")


def _plan_drop_index(change: SchemaChange, new_tables: set[str]) -> list[Step]:
    return _step("drop_index", change, LOCK_WARNING,
                 "drops an index; restoring it requires a full rebuild",
                 f"DROP INDEX {quote_ident(change.name)};",
                 render_create_index(change.before) + ";")


def _plan_rebuild(drop_kind: str, add_kind: str) -> Callable[[SchemaChange, set[str]], list[Step]]:
    """Split a changed index/constraint into a drop step and a re-create step."""

    def plan(change: SchemaChange, new_tables: set[str]) -> list[Step]:
        old_table = getattr(change.before, "table", change.table)
        drop = SchemaChange(drop_kind, old_table, change.name, before=change.before)
        add = SchemaChange(add_kind, change.table, change.name, after=change.after)
        return _PLANNERS[drop_kind](drop, new_tables) + _PLANNERS[add_kind](add, new_tables)

    return plan


_PLANNERS: dict[str, Callable[[SchemaChange, set[str]], list[Step]]] = {
    "add_table": _plan_add_table,
    "drop_table": _plan_drop_table,
    "add_column": _plan_add_column,
    "drop_column": _plan_drop_column,
    "alter_column_type": _plan_alter_column_type,
    "alter_column_default": _plan_alter_column_default,
    "alter_column_nullability": _plan_alter_column_nullability,
    "add_constraint": _plan_add_constraint,
    "drop_constraint": _plan_drop_constraint,
    "rebuild_constraint": _plan_rebuild("drop_constraint", "add_constraint"),
    "add_index": _plan_add_index,
    "drop_index": _plan_drop_index,
    "rebuild_index": _plan_rebuild("drop_index", "add_index"),
}


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan ordered forward/rollback SQL from ``base`` to ``target`` (schemas or DDL)."""
    base = parse_schema(base) if isinstance(base, str) else base
    target = parse_schema(target) if isinstance(target, str) else target
    new_tables = {t.name for t in target.tables} - {t.name for t in base.tables}
    steps = [
        step
        for change in diff_schemas(base, target)
        for step in _PLANNERS[change.kind](change, new_tables)
    ]
    steps.sort(key=lambda step: (_PHASES.index(step[0]), step[1].table, step[1].name))
    return MigrationPlan(tuple(operation for _, operation in steps))
