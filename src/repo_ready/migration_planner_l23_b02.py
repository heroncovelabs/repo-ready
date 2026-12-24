"""Diff two SQL schemas and plan a risk-classified migration with rollback.

:func:`plan_migration` takes a base and a target schema (DDL text or a parsed
:class:`~repo_ready.sql_schema_model_l23_b02.Schema`) and returns a
:class:`MigrationPlan` whose operations are ordered so that each forward
statement only depends on objects created by earlier ones:

1. ``drop_constraint`` and ``drop_index`` (removed or changed definitions);
2. ``create_table`` (referenced tables first);
3. ``add_column`` then ``alter_column_type``/``_nullability``/``_default``;
4. ``add_constraint``;
5. ``drop_column`` then ``drop_table`` (referencing tables first);
6. ``create_index`` (new or changed definitions).

A changed index or constraint is rebuilt as a drop followed by a create.
Within each phase operations are sorted by table and object name, so the plan
is fully deterministic.

Every operation carries one risk level:

- ``safe``: no data loss and no long blocking lock (new tables, nullable
  columns, dropping indexes or constraints, default changes);
- ``lock_warning``: lossless, but the engine validates or rewrites existing
  rows while holding a lock (index builds, new constraints, ``NOT NULL``
  columns, widening type changes);
- ``destructive``: data is lost (dropped tables or columns, narrowing or
  incompatible type changes).

Each operation also carries rollback SQL when undoing it is lossless; for
destructive operations ``rollback_sql`` is ``None`` and the plan reports
itself as not fully reversible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
    validate_schema,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationPlan",
    "Operation",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)


@dataclass(frozen=True)
class Operation:
    kind: str
    table: str
    name: str
    risk: str
    forward_sql: str
    rollback_sql: str | None

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(op.forward_sql for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements for the reversible operations, newest first."""
        return tuple(op.rollback_sql for op in reversed(self.operations) if op.rollback_sql)

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[Operation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def max_risk(self) -> str:
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)


# --- type widening ---------------------------------------------------------

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TYPE_RE = re.compile(r"^(?P<base>[A-Z ]+?)(?:\((?P<args>[0-9,]+)\))?$")


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = _TYPE_RE.match(data_type)
    if match is None:
        return data_type, ()
    args = tuple(int(a) for a in match["args"].split(",")) if match["args"] else ()
    return match["base"], args


def _is_widening(old: str, new: str) -> bool:
    """True when every value of type ``old`` fits losslessly in ``new``."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_base in ranks and new_base in ranks:
            return ranks[old_base] <= ranks[new_base]
    if old_base in ("VARCHAR", "CHAR") and new_base in ("VARCHAR", "TEXT"):
        if new_base == "TEXT" or not new_args:
            return True
        return bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC" and len(old_args) == len(new_args) == 2:
        (old_p, old_s), (new_p, new_s) = old_args, new_args
        return new_s >= old_s and new_p - new_s >= old_p - old_s
    return False


# --- operation builders ----------------------------------------------------


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {table} {clause};"


def _drop_index(index: Index) -> Operation:
    return Operation("drop_index", index.table, index.name, SAFE, f"DROP INDEX {index.name};", index.to_sql())


def _create_index(index: Index) -> Operation:
    return Operation(
        "create_index", index.table, index.name, LOCK_WARNING, index.to_sql(), f"DROP INDEX {index.name};"
    )


def _drop_constraint(table: str, constraint: Constraint) -> Operation:
    return Operation(
        "drop_constraint",
        table,
        constraint.name,
        SAFE,
        _alter(table, f"DROP CONSTRAINT {constraint.name}"),
        _alter(table, f"ADD {constraint.to_sql()}"),
    )


def _add_constraint(table: str, constraint: Constraint) -> Operation:
    return Operation(
        "add_constraint",
        table,
        constraint.name,
        LOCK_WARNING,
        _alter(table, f"ADD {constraint.to_sql()}"),
        _alter(table, f"DROP CONSTRAINT {constraint.name}"),
    )


def _add_column(table: str, column: Column) -> Operation:
    risk = SAFE if column.nullable else LOCK_WARNING
    return Operation(
        "add_column",
        table,
        column.name,
        risk,
        _alter(table, f"ADD COLUMN {column.to_sql()}"),
        _alter(table, f"DROP COLUMN {column.name}"),
    )


def _drop_column(table: str, column: Column) -> Operation:
    forward = _alter(table, f"DROP COLUMN {column.name}")
    return Operation("drop_column", table, column.name, DESTRUCTIVE, forward, None)


def _column_changes(table: str, old: Column, new: Column) -> list[Operation]:
    ops: list[Operation] = []
    prefix = f"ALTER COLUMN {new.name}"
    if old.data_type != new.data_type:
        widening = _is_widening(old.data_type, new.data_type)
        ops.append(
            Operation(
                "alter_column_type",
                table,
                new.name,
                LOCK_WARNING if widening else DESTRUCTIVE,
                _alter(table, f"{prefix} TYPE {new.data_type}"),
                _alter(table, f"{prefix} TYPE {old.data_type}") if widening else None,
            )
        )
    if old.nullable != new.nullable:
        set_not_null, drop_not_null = f"{prefix} SET NOT NULL", f"{prefix} DROP NOT NULL"
        forward, backward = (drop_not_null, set_not_null) if new.nullable else (set_not_null, drop_not_null)
        risk = SAFE if new.nullable else LOCK_WARNING
        ops.append(
            Operation(
                "alter_column_nullability",
                table,
                new.name,
                risk,
                _alter(table, forward),
                _alter(table, backward),
            )
        )
    if old.default != new.default:

        def default_clause(default: str | None) -> str:
            return f"{prefix} DROP DEFAULT" if default is None else f"{prefix} SET DEFAULT {default}"

        ops.append(
            Operation(
                "alter_column_default",
                table,
                new.name,
                SAFE,
                _alter(table, default_clause(new.default)),
                _alter(table, default_clause(old.default)),
            )
        )
    return ops


def _dependency_order(tables: list[Table]) -> list[Table]:
    """Order ``tables`` so foreign-key targets precede the tables that use them."""
    names = {t.name for t in tables}
    deps = {
        t.name: {
            c.ref_table
            for c in t.constraints
            if c.kind == FOREIGN_KEY and c.ref_table in names and c.ref_table != t.name
        }
        for t in tables
    }
    by_name = {t.name: t for t in tables}
    ordered: list[Table] = []
    done: set[str] = set()
    while len(ordered) < len(tables):
        ready = sorted(n for n in names - done if deps[n] <= done)
        if not ready:
            cycle = ", ".join(sorted(names - done))
            raise SchemaValidationError(
                "invalid_foreign_key", f"foreign keys form a cycle between new or dropped tables: {cycle}"
            )
        done.add(ready[0])
        ordered.append(by_name[ready[0]])
    return ordered


# --- diff ------------------------------------------------------------------


def _index_key(index: Index) -> tuple[str, str]:
    return index.table, index.name


def diff_schemas(base: Schema, target: Schema) -> tuple[Operation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``."""
    validate_schema(base)
    validate_schema(target)
    base_tables = {t.name: t for t in base.tables}
    target_tables = {t.name: t for t in target.tables}
    kept = sorted(base_tables.keys() & target_tables.keys())
    added = [target_tables[n] for n in sorted(target_tables.keys() - base_tables.keys())]
    dropped = [base_tables[n] for n in sorted(base_tables.keys() - target_tables.keys())]

    drop_constraints, add_constraints = [], []
    add_columns, alter_columns, drop_columns = [], [], []
    for name in kept:
        old, new = base_tables[name], target_tables[name]
        for constraint in sorted(old.constraints, key=lambda c: c.name):
            if new.constraint(constraint.name) != constraint:
                drop_constraints.append(_drop_constraint(name, constraint))
        for constraint in sorted(new.constraints, key=lambda c: c.name):
            if old.constraint(constraint.name) != constraint:
                add_constraints.append(_add_constraint(name, constraint))
        for column in new.columns:
            previous = old.column(column.name)
            if previous is None:
                add_columns.append(_add_column(name, column))
            else:
                alter_columns.extend(_column_changes(name, previous, column))
        drop_columns.extend(_drop_column(name, c) for c in old.columns if new.column(c.name) is None)

    drop_indexes = [
        _drop_index(i)
        for i in sorted(base.indexes, key=_index_key)
        if i.table in target_tables and target.index(i.name) != i
    ]
    create_indexes = [
        _create_index(i) for i in sorted(target.indexes, key=_index_key) if base.index(i.name) != i
    ]
    create_tables = [
        Operation("create_table", t.name, t.name, SAFE, t.to_sql(), f"DROP TABLE {t.name};")
        for t in _dependency_order(added)
    ]
    drop_tables = [
        Operation("drop_table", t.name, t.name, DESTRUCTIVE, f"DROP TABLE {t.name};", None)
        for t in reversed(_dependency_order(dropped))
    ]
    return tuple(
        drop_constraints
        + drop_indexes
        + create_tables
        + add_columns
        + alter_columns
        + add_constraints
        + drop_columns
        + drop_tables
        + create_indexes
    )


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target`` (schemas or DDL text)."""
    base_schema = parse_ddl(base) if isinstance(base, str) else base
    target_schema = parse_ddl(target) if isinstance(target, str) else target
    return MigrationPlan(diff_schemas(base_schema, target_schema))
