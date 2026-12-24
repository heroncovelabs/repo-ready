"""Diff two SQL schemas and plan an ordered, risk-classified migration.

:func:`diff_schemas` compares a base and a target schema (DDL text or
:class:`~repo_ready.sql_schema_model_l23_c02.Schema`) and returns the
changes sorted by kind, table and name: table adds/drops, column
adds/drops/type/nullability/default changes, constraint changes and index
adds/drops/rebuilds. Renames are reported as a drop plus an add.

:func:`plan_migration` turns the changes into PostgreSQL-flavoured
:class:`MigrationStep` objects, each classified as:

- ``safe``: no data loss and no long blocking lock;
- ``lock_warning``: no data loss, but the statement rewrites or scans the
  table under a lock, or may fail on existing rows;
- ``destructive``: existing data is lost.

Steps are ordered so every statement runs against objects that exist:
constraints and indexes are dropped first, then tables and columns are
added, columns altered and dropped, constraints and indexes created, and
tables dropped last (new tables in foreign-key dependency order, dropped
tables in reverse). A step carries rollback SQL only when it is lossless;
:attr:`MigrationPlan.rollback_sql` is ``None`` unless every step is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_c02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
)

__all__ = [
    "CHANGE_KINDS",
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "STEP_KINDS",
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

CHANGE_KINDS = (
    "drop_table",
    "add_table",
    "drop_column",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "drop_constraint",
    "add_constraint",
    "replace_constraint",
    "drop_index",
    "add_index",
    "rebuild_index",
)
# Execution order of migration steps.
STEP_KINDS = (
    "drop_constraint",
    "drop_index",
    "add_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "drop_column",
    "add_constraint",
    "add_index",
    "drop_table",
)

_SIMPLE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")
_RESERVED_WORDS = frozenset(
    {"check", "column", "constraint", "default", "from", "group", "index", "key", "order", "primary",
     "references", "select", "table", "unique", "user", "where"}
)
_TYPE_PATTERN = re.compile(r"([A-Z ]+?)(?:\((\d+)(?:,(\d+))?\))?")
_INTEGER_RANKS = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}

SchemaObject = Table | Column | Constraint | Index


@dataclass(frozen=True)
class SchemaChange:
    """One difference; ``name`` is the changed table, column, constraint or index."""

    kind: str
    table: str
    name: str
    before: SchemaObject | None = None
    after: SchemaObject | None = None


@dataclass(frozen=True)
class MigrationStep:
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
    steps: tuple[MigrationStep, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for step in self.steps for sql in step.forward_sql)

    @property
    def reversible(self) -> bool:
        return all(step.reversible for step in self.steps)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Statements undoing the whole plan in reverse order, or ``None`` if any step is lossy."""
        if not self.reversible:
            return None
        return tuple(sql for step in reversed(self.steps) for sql in step.rollback_sql or ())

    @property
    def risk(self) -> str:
        return max((step.risk for step in self.steps), key=RISK_LEVELS.index, default=SAFE)


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[SchemaChange, ...]:
    """Return the deterministic, sorted list of changes from ``base`` to ``target``."""
    base, target = _coerce(base), _coerce(target)
    old = {table.name: table for table in base.tables}
    new = {table.name: table for table in target.tables}
    changes = [SchemaChange("drop_table", name, name, before=old[name]) for name in old.keys() - new.keys()]
    changes += [SchemaChange("add_table", name, name, after=new[name]) for name in new.keys() - old.keys()]
    for name in old.keys() & new.keys():
        changes += _diff_columns(old[name], new[name])
        changes += _diff_named(
            old[name].constraints, new[name].constraints, "constraint", "replace_constraint", lambda _: name
        )
    changes += _diff_named(base.indexes, target.indexes, "index", "rebuild_index", lambda index: index.table)
    return tuple(sorted(changes, key=lambda change: (CHANGE_KINDS.index(change.kind), change.table, change.name)))


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan ordered forward steps (with lossless rollbacks) from ``base`` to ``target``."""
    base, target = _coerce(base), _coerce(target)
    added_tables = {table.name for table in target.tables} - {table.name for table in base.tables}
    create_rank = {name: rank for rank, name in enumerate(_creation_order(target))}
    drop_rank = {name: rank for rank, name in enumerate(reversed(_creation_order(base)))}
    keyed: list[tuple[tuple[int, int, str, str], MigrationStep]] = []
    for change in diff_schemas(base, target):
        for step in _steps_for(change, added_tables):
            rank = {"add_table": create_rank, "drop_table": drop_rank}.get(step.kind, {}).get(step.table, 0)
            keyed.append(((STEP_KINDS.index(step.kind), rank, step.table, step.name), step))
    keyed.sort(key=lambda pair: pair[0])
    return MigrationPlan(tuple(step for _, step in keyed))


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if isinstance(schema, str):
        return parse_schema(schema)
    raise TypeError(f"expected Schema or DDL string, got {type(schema).__name__}")


def _diff_columns(before: Table, after: Table) -> list[SchemaChange]:
    old = {column.name: column for column in before.columns}
    new = {column.name: column for column in after.columns}
    table = after.name
    changes = [SchemaChange("drop_column", table, name, before=old[name]) for name in old.keys() - new.keys()]
    changes += [SchemaChange("add_column", table, name, after=new[name]) for name in new.keys() - old.keys()]
    for name in old.keys() & new.keys():
        old_column, new_column = old[name], new[name]
        for kind, field in (
            ("alter_column_type", "type"),
            ("alter_column_nullability", "nullable"),
            ("alter_column_default", "default"),
        ):
            if getattr(old_column, field) != getattr(new_column, field):
                changes.append(SchemaChange(kind, table, name, before=old_column, after=new_column))
    return changes


def _diff_named(
    before: Iterable[Constraint | Index],
    after: Iterable[Constraint | Index],
    noun: str,
    replace_kind: str,
    table_of: Callable[[Constraint | Index], str],
) -> list[SchemaChange]:
    old = {item.name: item for item in before}
    new = {item.name: item for item in after}
    changes = [SchemaChange(f"drop_{noun}", table_of(old[name]), name, before=old[name]) for name in old.keys() - new]
    changes += [SchemaChange(f"add_{noun}", table_of(new[name]), name, after=new[name]) for name in new.keys() - old]
    changes += [
        SchemaChange(replace_kind, table_of(new[name]), name, before=old[name], after=new[name])
        for name in old.keys() & new.keys()
        if old[name] != new[name]
    ]
    return changes


def _creation_order(schema: Schema) -> list[str]:
    """Table names ordered so referenced tables come first; cycles fall back to name order."""
    pending = {
        table.name: {c.ref_table for c in table.constraints if c.kind == FOREIGN_KEY and c.ref_table != table.name}
        for table in schema.tables
    }
    order: list[str] = []
    while pending:
        ready = sorted(name for name, deps in pending.items() if not deps & pending.keys())
        for name in ready or [min(pending)]:
            order.append(name)
            del pending[name]
    return order


def _quote(name: str) -> str:
    def quote_part(part: str) -> str:
        if _SIMPLE_IDENTIFIER.fullmatch(part) and part not in _RESERVED_WORDS:
            return part
        return '"' + part.replace('"', '""') + '"'

    return ".".join(quote_part(part) for part in name.split("."))


def _column_list(columns: tuple[str, ...]) -> str:
    return "(" + ", ".join(_quote(column) for column in columns) + ")"


def _render_column(column: Column) -> str:
    parts = [_quote(column.name), column.type]
    if not column.nullable:
        parts.append("NOT NULL")
    if column.default is not None:
        parts.append(f"DEFAULT {column.default}")
    return " ".join(parts)


def _render_constraint(constraint: Constraint) -> str:
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY {_column_list(constraint.columns)}"
    elif constraint.kind == UNIQUE:
        body = f"UNIQUE {_column_list(constraint.columns)}"
    elif constraint.kind == FOREIGN_KEY:
        body = (
            f"FOREIGN KEY {_column_list(constraint.columns)} "
            f"REFERENCES {_quote(constraint.ref_table or '')} {_column_list(constraint.ref_columns)}"
        )
        if constraint.actions:
            body += f" {constraint.actions}"
    elif constraint.kind == CHECK:
        body = f"CHECK ({constraint.expression})"
    else:
        raise ValueError(f"unknown constraint kind {constraint.kind!r}")
    return f"CONSTRAINT {_quote(constraint.name)} {body}"


def _create_table(table: Table) -> str:
    items = [_render_column(column) for column in table.columns]
    items += [_render_constraint(constraint) for constraint in table.constraints]
    return f"CREATE TABLE {_quote(table.name)} ({', '.join(items)});"


def _create_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_quote(index.name)} ON {_quote(index.table)} {_column_list(index.columns)};"


def _alter(table: str, action: str) -> str:
    return f"ALTER TABLE {_quote(table)} {action};"


def _alter_column(table: str, column: str, action: str) -> str:
    return _alter(table, f"ALTER COLUMN {_quote(column)} {action}")


def _set_default(table: str, column: str, default: str | None) -> str:
    return _alter_column(table, column, "DROP DEFAULT" if default is None else f"SET DEFAULT {default}")


def _is_widening(before: str, after: str) -> bool:
    """True when every value of type ``before`` fits in type ``after`` unchanged."""
    old, new = _TYPE_PATTERN.fullmatch(before), _TYPE_PATTERN.fullmatch(after)
    if old is None or new is None:
        return False
    old_base, new_base = old[1], new[1]
    if old_base in _INTEGER_RANKS and new_base in _INTEGER_RANKS:
        return _INTEGER_RANKS[new_base] > _INTEGER_RANKS[old_base]
    if (old_base, new_base) == ("REAL", "DOUBLE PRECISION"):
        return True
    if old_base in ("VARCHAR", "CHAR") and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return new[2] is None or (old[2] is not None and int(new[2]) >= int(old[2]))
    if old_base == new_base == "NUMERIC":
        if new[2] is None:
            return True
        if old[2] is None:
            return False
        old_precision, old_scale = int(old[2]), int(old[3] or 0)
        new_precision, new_scale = int(new[2]), int(new[3] or 0)
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


def _steps_for(change: SchemaChange, added_tables: set[str]) -> list[MigrationStep]:
    """Translate one change into steps; replacements become a drop step plus an add step."""
    kind, table, name, before, after = change.kind, change.table, change.name, change.before, change.after
    if kind in ("replace_constraint", "rebuild_index"):
        noun = "constraint" if kind == "replace_constraint" else "index"
        drop = SchemaChange(f"drop_{noun}", table, name, before=before)
        add = SchemaChange(f"add_{noun}", table, name, after=after)
        return _steps_for(drop, added_tables) + _steps_for(add, added_tables)

    rollback: str | None
    if kind == "add_table":
        risk, reason = SAFE, "new table holds no existing data"
        forward, rollback = _create_table(after), f"DROP TABLE {_quote(table)};"
    elif kind == "drop_table":
        risk, reason = DESTRUCTIVE, "dropping a table deletes its rows"
        forward, rollback = f"DROP TABLE {_quote(table)};", None
    elif kind == "add_column":
        if not after.nullable and after.default is None and table not in added_tables:
            risk, reason = LOCK_WARNING, "NOT NULL column without a default fails on non-empty tables"
        else:
            risk, reason = SAFE, "nullable or defaulted column"
        forward = _alter(table, f"ADD COLUMN {_render_column(after)}")
        rollback = _alter(table, f"DROP COLUMN {_quote(name)}")
    elif kind == "drop_column":
        risk, reason = DESTRUCTIVE, "dropping a column deletes its data"
        forward, rollback = _alter(table, f"DROP COLUMN {_quote(name)}"), None
    elif kind == "alter_column_type":
        forward = _alter_column(table, name, f"TYPE {after.type}")
        if _is_widening(before.type, after.type):
            risk, reason = LOCK_WARNING, f"widening {before.type} to {after.type} rewrites the table"
            rollback = _alter_column(table, name, f"TYPE {before.type}")
        else:
            risk, reason = DESTRUCTIVE, f"converting {before.type} to {after.type} may lose or reject data"
            rollback = None
    elif kind == "alter_column_nullability":
        if after.nullable:
            risk, reason = SAFE, "relaxing NOT NULL keeps all data"
            forward, rollback = _alter_column(table, name, "DROP NOT NULL"), _alter_column(table, name, "SET NOT NULL")
        else:
            risk, reason = LOCK_WARNING, "SET NOT NULL scans the table under an exclusive lock"
            forward, rollback = _alter_column(table, name, "SET NOT NULL"), _alter_column(table, name, "DROP NOT NULL")
    elif kind == "alter_column_default":
        risk, reason = SAFE, "a default only affects new rows"
        forward, rollback = _set_default(table, name, after.default), _set_default(table, name, before.default)
    elif kind == "drop_constraint":
        risk, reason = SAFE, "dropping a constraint keeps all data"
        forward = _alter(table, f"DROP CONSTRAINT {_quote(name)}")
        rollback = _alter(table, f"ADD {_render_constraint(before)}")
    elif kind == "add_constraint":
        risk, reason = LOCK_WARNING, "adding a constraint validates existing rows under a lock"
        forward = _alter(table, f"ADD {_render_constraint(after)}")
        rollback = _alter(table, f"DROP CONSTRAINT {_quote(name)}")
    elif kind == "drop_index":
        risk, reason = SAFE, "dropping an index keeps all data"
        forward, rollback = f"DROP INDEX {_quote(name)};", _create_index(before)
    elif kind == "add_index":
        if table in added_tables:
            risk, reason = SAFE, "index on a new, empty table"
        else:
            risk, reason = LOCK_WARNING, "CREATE INDEX blocks writes while it builds"
        forward, rollback = _create_index(after), f"DROP INDEX {_quote(name)};"
    else:
        raise ValueError(f"unknown change kind {kind!r}")
    return [MigrationStep(kind, table, name, risk, (forward,), None if rollback is None else (rollback,), reason)]
