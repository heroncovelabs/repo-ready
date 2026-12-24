"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares a base and a target schema (DDL text or
:class:`~repo_ready.sql_schema_model_l23_a02.Schema`; both are validated and
fail closed with ``SchemaValidationError``) and returns ordered
:class:`MigrationOperation` records.  :func:`plan_migration` wraps them in a
:class:`MigrationPlan` exposing the forward SQL script and, when every step is
lossless, the rollback script.

Every operation carries a risk level:

- ``safe``: no data loss and no long-held lock (new tables, nullable or
  defaulted columns, default changes, relaxing ``NOT NULL``, indexes on new
  tables);
- ``lock_warning``: no data loss, but the statement scans or rewrites an
  existing table or index under a heavy lock (index builds, widening type
  changes, ``SET NOT NULL``, constraint changes, ``NOT NULL`` columns without
  a default, which also fail on non-empty tables);
- ``destructive``: data is lost (dropped tables/columns, narrowing or
  incompatible type changes).

Destructive operations have no rollback SQL.  A plan's ``rollback_sql`` is
empty unless every operation is reversible, so a partial rollback is never
offered.  Widening type changes (``SMALLINT`` -> ``INTEGER`` -> ``BIGINT``,
``REAL`` -> ``DOUBLE PRECISION``, longer or unbounded ``VARCHAR``/``TEXT``,
wider ``NUMERIC``) are reversible because every pre-migration value fits the
original type again.

Forward steps run in dependency-safe phases: drop constraints, drop indexes,
create tables (referenced tables first), add columns, alter columns, rebuild
indexes, add indexes, drop columns, drop tables (referencing tables first),
add constraints.  New tables are created with their constraints inline, so
foreign-key cycles among newly created tables are not supported.  Within a
phase, tables are visited by name and columns in declaration order, so the
same inputs always produce the same plan.  Renames
are not detected; they appear as a drop plus an add.  SQL is emitted in a
PostgreSQL-compatible dialect.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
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
    "OPERATION_KINDS",
    "RISK_LEVELS",
    "SAFE",
    "MigrationOperation",
    "MigrationPlan",
    "diff_schemas",
    "is_widening_type_change",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Operation kinds in forward execution order.
OPERATION_KINDS = (
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column_type",
    "alter_column_default",
    "alter_column_nullability",
    "rebuild_index",
    "add_index",
    "drop_column",
    "drop_table",
    "add_constraint",
)


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    target: str
    risk: str
    reason: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback script (reverse order), or ``()`` if any step is lossy."""
        if not self.reversible:
            return ()
        return tuple(
            sql for op in reversed(self.operations) for sql in op.rollback_sql or ()
        )

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)


# --------------------------------------------------------------------------
# Type widening
# --------------------------------------------------------------------------

_TYPE_RE = re.compile(r"([A-Z ]+?)(?:\((\d+)(?:,(\d+))?\))?")
_RANKED_FAMILIES = (
    {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3},
    {"REAL": 1, "DOUBLE PRECISION": 2},
)


def is_widening_type_change(old: str, new: str) -> bool:
    """Return True if every value of normalized type ``old`` fits in ``new``."""
    old_match = _TYPE_RE.fullmatch(old)
    new_match = _TYPE_RE.fullmatch(new)
    if old_match is None or new_match is None or old == new:
        return False
    old_base, old_p, old_s = old_match.groups()
    new_base, new_p, new_s = new_match.groups()
    for ranks in _RANKED_FAMILIES:
        if old_base in ranks and new_base in ranks and old_p is None and new_p is None:
            return ranks[new_base] > ranks[old_base]
    if old_base in ("VARCHAR", "TEXT") and new_base in ("VARCHAR", "TEXT"):
        # A missing length means unbounded.
        old_limit = int(old_p) if old_base == "VARCHAR" and old_p else None
        new_limit = int(new_p) if new_base == "VARCHAR" and new_p else None
        return old_limit is not None and (new_limit is None or new_limit > old_limit)
    if old_base == new_base == "NUMERIC" and old_p is not None:
        if new_p is None:
            return True
        old_scale, new_scale = int(old_s or 0), int(new_s or 0)
        return new_scale >= old_scale and int(new_p) - new_scale >= int(old_p) - old_scale
    return False


# --------------------------------------------------------------------------
# Operation builders
# --------------------------------------------------------------------------


def _op(
    kind: str,
    table: str,
    target: str,
    risk: str,
    reason: str,
    forward: tuple[str, ...],
    rollback: tuple[str, ...] | None,
) -> MigrationOperation:
    return MigrationOperation(kind, table, target, risk, reason, forward, rollback)


def _alter_table(table: str, action: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {action};"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_identifier(index.name)};"


def _create_table(table: Table) -> MigrationOperation:
    return _op(
        "create_table", table.name, table.name, SAFE, "creates a new, empty table",
        (render_create_table(table) + ";",),
        (f"DROP TABLE {quote_identifier(table.name)};",),
    )


def _drop_table(table: Table) -> MigrationOperation:
    return _op(
        "drop_table", table.name, table.name, DESTRUCTIVE, "drops the table and all of its rows",
        (f"DROP TABLE {quote_identifier(table.name)};",),
        None,
    )


def _add_column(table: str, column: Column) -> MigrationOperation:
    if column.nullable or column.default is not None:
        risk, reason = SAFE, "adds a nullable or defaulted column"
    else:
        risk = LOCK_WARNING
        reason = "adds a NOT NULL column without a default; fails on non-empty tables"
    return _op(
        "add_column", table, column.name, risk, reason,
        (_alter_table(table, f"ADD COLUMN {render_column(column)}"),),
        (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
    )


def _drop_column(table: str, column: Column) -> MigrationOperation:
    return _op(
        "drop_column", table, column.name, DESTRUCTIVE, "drops the column and its data",
        (_alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
        None,
    )


def _alter_column(table: str, old: Column, new: Column) -> list[MigrationOperation]:
    name = quote_identifier(new.name)
    ops: list[MigrationOperation] = []
    if old.type != new.type:
        forward = (_alter_table(table, f"ALTER COLUMN {name} TYPE {new.type}"),)
        if is_widening_type_change(old.type, new.type):
            ops.append(_op(
                "alter_column_type", table, new.name, LOCK_WARNING,
                f"widens {old.type} to {new.type}; may rewrite the table",
                forward, (_alter_table(table, f"ALTER COLUMN {name} TYPE {old.type}"),),
            ))
        else:
            ops.append(_op(
                "alter_column_type", table, new.name, DESTRUCTIVE,
                f"changes {old.type} to {new.type}; values may be truncated or lost",
                forward, None,
            ))
    if old.default != new.default:
        def set_default(default: str | None) -> str:
            action = "DROP DEFAULT" if default is None else f"SET DEFAULT {default}"
            return _alter_table(table, f"ALTER COLUMN {name} {action}")

        ops.append(_op(
            "alter_column_default", table, new.name, SAFE, "changes the column default",
            (set_default(new.default),), (set_default(old.default),),
        ))
    if old.nullable != new.nullable:
        set_not_null = _alter_table(table, f"ALTER COLUMN {name} SET NOT NULL")
        drop_not_null = _alter_table(table, f"ALTER COLUMN {name} DROP NOT NULL")
        if new.nullable:
            ops.append(_op(
                "alter_column_nullability", table, new.name, SAFE, "relaxes NOT NULL",
                (drop_not_null,), (set_not_null,),
            ))
        else:
            ops.append(_op(
                "alter_column_nullability", table, new.name, LOCK_WARNING,
                "SET NOT NULL scans the whole table under an exclusive lock",
                (set_not_null,), (drop_not_null,),
            ))
    return ops


def _add_constraint(table: str, constraint: Constraint) -> MigrationOperation:
    return _op(
        "add_constraint", table, constraint.name, LOCK_WARNING,
        "validating the constraint scans the table under lock",
        (_alter_table(table, f"ADD {render_constraint(constraint)}"),),
        (_alter_table(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),),
    )


def _drop_constraint(table: str, constraint: Constraint) -> MigrationOperation:
    return _op(
        "drop_constraint", table, constraint.name, LOCK_WARNING,
        "dropping a constraint takes an exclusive table lock",
        (_alter_table(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),),
        (_alter_table(table, f"ADD {render_constraint(constraint)}"),),
    )


def _add_index(index: Index, *, new_table: bool) -> MigrationOperation:
    risk, reason = (
        (SAFE, "indexes a new, empty table")
        if new_table
        else (LOCK_WARNING, "building the index blocks writes to the table")
    )
    return _op(
        "add_index", index.table, index.name, risk, reason,
        (render_create_index(index) + ";",), (_drop_index_sql(index),),
    )


def _drop_index(index: Index) -> MigrationOperation:
    return _op(
        "drop_index", index.table, index.name, LOCK_WARNING,
        "dropping the index takes an exclusive lock; restoring it requires a rebuild",
        (_drop_index_sql(index),), (render_create_index(index) + ";",),
    )


def _rebuild_index(old: Index, new: Index) -> MigrationOperation:
    return _op(
        "rebuild_index", new.table, new.name, LOCK_WARNING,
        "rebuilding the index blocks writes to the table",
        (_drop_index_sql(old), render_create_index(new) + ";"),
        (_drop_index_sql(new), render_create_index(old) + ";"),
    )


# --------------------------------------------------------------------------
# Diffing
# --------------------------------------------------------------------------


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    validate_schema(schema)
    return schema


def _dependency_order(names: set[str], tables: dict[str, Table]) -> list[str]:
    """Order ``names`` so referenced tables precede the tables that reference them.

    Cycles are broken by taking the alphabetically first remaining table.
    """
    pending = set(names)
    ordered: list[str] = []
    while pending:
        ready = [
            name
            for name in pending
            if not any(
                fk.ref_table in pending and fk.ref_table != name
                for fk in tables[name].foreign_keys
            )
        ]
        chosen = min(ready or pending)
        ordered.append(chosen)
        pending.remove(chosen)
    return ordered


def _diff_table(old: Table, new: Table) -> list[MigrationOperation]:
    ops: list[MigrationOperation] = []
    for column in new.columns:
        before = old.column(column.name)
        if before is None:
            ops.append(_add_column(new.name, column))
        else:
            ops.extend(_alter_column(new.name, before, column))
    ops.extend(
        _drop_column(old.name, column) for column in old.columns if new.column(column.name) is None
    )
    old_constraints = {c.name: c for c in old.constraints}
    new_constraints = {c.name: c for c in new.constraints}
    for name in sorted(old_constraints):
        if old_constraints[name] != new_constraints.get(name):
            ops.append(_drop_constraint(old.name, old_constraints[name]))
    for name in sorted(new_constraints):
        if new_constraints[name] != old_constraints.get(name):
            ops.append(_add_constraint(new.name, new_constraints[name]))
    return ops


def _diff_indexes(
    base: Schema, target: Schema, dropped_tables: set[str], created_tables: set[str]
) -> list[MigrationOperation]:
    # Indexes on dropped tables disappear with DROP TABLE.
    old_indexes = {i.name: i for i in base.indexes if i.table not in dropped_tables}
    new_indexes = {i.name: i for i in target.indexes}
    ops: list[MigrationOperation] = []
    for name in sorted(old_indexes.keys() | new_indexes.keys()):
        before, after = old_indexes.get(name), new_indexes.get(name)
        if after is None:
            ops.append(_drop_index(before))
        elif before is None:
            ops.append(_add_index(after, new_table=after.table in created_tables))
        elif before != after:
            ops.append(_rebuild_index(before, after))
    return ops


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that migrate ``base`` to ``target``."""
    base_schema, target_schema = _coerce(base), _coerce(target)
    base_tables = {t.name: t for t in base_schema.tables}
    target_tables = {t.name: t for t in target_schema.tables}
    created = target_tables.keys() - base_tables.keys()
    dropped = base_tables.keys() - target_tables.keys()

    ops = [_create_table(target_tables[name]) for name in _dependency_order(created, target_tables)]
    ops.extend(
        _drop_table(base_tables[name])
        for name in reversed(_dependency_order(dropped, base_tables))
    )
    for name in sorted(base_tables.keys() & target_tables.keys()):
        ops.extend(_diff_table(base_tables[name], target_tables[name]))
    ops.extend(_diff_indexes(base_schema, target_schema, dropped, created))
    # Stable sort: phase order first, generation order within a phase.
    return tuple(sorted(ops, key=lambda op: OPERATION_KINDS.index(op.kind)))


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Diff ``base`` against ``target`` and wrap the result in a plan."""
    return MigrationPlan(diff_schemas(base, target))
