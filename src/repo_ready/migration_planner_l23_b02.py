"""Deterministic schema diff engine and safe migration/rollback planner.

:func:`diff_schemas` compares a *base* and a *target* :class:`Schema` (or DDL
text, parsed with :func:`repo_ready.sql_schema_model_l23_b02.parse_ddl`) and
returns an ordered tuple of :class:`Operation` objects.  Every operation carries

* a ``risk`` level: ``safe``, ``lock_warning`` or ``destructive``;
* the forward SQL statements that apply it;
* the rollback SQL statements that undo it, or ``None`` when undoing it would
  not be lossless (dropped tables/columns, narrowing type changes).

Operations are emitted in dependency-safe phases (constraint drops, index
drops, table creates, column changes, constraint adds, index creates, foreign
key adds, table drops) and sorted deterministically inside each phase, so the
same inputs always produce byte-identical plans.  :func:`plan_migration`
wraps the operations in a :class:`MigrationPlan` that exposes the flattened
forward script and the reverse-ordered rollback script.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sql_schema_model_l23_b02 import (
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Schema,
    Table,
    UniqueConstraint,
    parse_ddl,
    quote_ident,
)

__all__ = [
    "DESTRUCTIVE",
    "LOCK_WARNING",
    "RISK_LEVELS",
    "SAFE",
    "MigrationPlan",
    "Operation",
    "classify_type_change",
    "diff_schemas",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_RANK = {level: rank for rank, level in enumerate(RISK_LEVELS)}

# Execution phases, in forward order.
_PHASES = (
    "drop_foreign_key",
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column",
    "drop_column",
    "add_constraint",
    "create_index",
    "add_foreign_key",
    "drop_table",
)
_PHASE = {name: number for number, name in enumerate(_PHASES)}


@dataclass(frozen=True)
class Operation:
    kind: str
    table: str
    target: str
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...] | None
    detail: str
    phase: int
    ordinal: int = 0

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "table": self.table,
            "target": self.target,
            "risk": self.risk,
            "detail": self.detail,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reversible": self.reversible,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for op in self.operations for sql in op.forward_sql)

    @property
    def fully_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def irreversible_operations(self) -> tuple[Operation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Reverse-ordered rollback script, or ``None`` if any step is lossy."""
        if not self.fully_reversible:
            return None
        return tuple(
            sql
            for op in reversed(self.operations)
            for sql in (op.rollback_sql or ())
        )

    @property
    def max_risk(self) -> str:
        if not self.operations:
            return SAFE
        return max((op.risk for op in self.operations), key=_RISK_RANK.__getitem__)

    @property
    def risk_counts(self) -> dict[str, int]:
        counts = {level: 0 for level in RISK_LEVELS}
        for op in self.operations:
            counts[op.risk] += 1
        return counts

    @property
    def is_empty(self) -> bool:
        return not self.operations

    def render_forward(self) -> str:
        return "".join(f"{sql};\n" for sql in self.forward_sql)

    def render_rollback(self) -> str | None:
        rollback = self.rollback_sql
        if rollback is None:
            return None
        return "".join(f"{sql};\n" for sql in rollback)

    def to_dict(self) -> dict[str, object]:
        rollback = self.rollback_sql
        return {
            "max_risk": self.max_risk,
            "risk_counts": self.risk_counts,
            "fully_reversible": self.fully_reversible,
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if rollback is None else list(rollback),
        }


# --------------------------------------------------------------------------
# SQL rendering
# --------------------------------------------------------------------------


def _q(name: str) -> str:
    return quote_ident(name)


def _cols(columns: tuple[str, ...]) -> str:
    return ", ".join(_q(c) for c in columns)


def _column_sql(column: Column) -> str:
    sql = f"{_q(column.name)} {column.data_type}"
    if not column.nullable:
        sql += " NOT NULL"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    return sql


def _unique_sql(unique: UniqueConstraint) -> str:
    return f"CONSTRAINT {_q(unique.name)} UNIQUE ({_cols(unique.columns)})"


def _check_sql(check: CheckConstraint) -> str:
    return f"CONSTRAINT {_q(check.name)} CHECK ({check.expression})"


def _pk_sql(table: Table) -> str:
    return f"CONSTRAINT {_q(table.pk_constraint_name)} PRIMARY KEY ({_cols(table.primary_key)})"


def _fk_sql(fk: ForeignKey) -> str:
    sql = (
        f"CONSTRAINT {_q(fk.name)} FOREIGN KEY ({_cols(fk.columns)}) "
        f"REFERENCES {_q(fk.ref_table)} ({_cols(fk.ref_columns)})"
    )
    if fk.on_delete:
        sql += f" ON DELETE {fk.on_delete}"
    if fk.on_update:
        sql += f" ON UPDATE {fk.on_update}"
    return sql


def _create_table_sql(table: Table) -> str:
    parts = [_column_sql(c) for c in table.columns]
    if table.primary_key:
        parts.append(_pk_sql(table))
    parts.extend(_unique_sql(u) for u in table.uniques)
    parts.extend(_check_sql(c) for c in table.checks)
    return f"CREATE TABLE {_q(table.name)} ({', '.join(parts)})"


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    using = f" USING {index.method}" if index.method else ""
    columns = ", ".join(
        _q(c.split(" ")[0]) + (" DESC" if c.endswith(" DESC") else "")
        for c in index.columns
    )
    sql = f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)}{using} ({columns})"
    if index.where:
        sql += f" WHERE {index.where}"
    return sql


def _drop_index_sql(index: Index, if_exists: bool = False) -> str:
    return f"DROP INDEX {'IF EXISTS ' if if_exists else ''}{_q(index.name)}"


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {_q(table)} {clause}"


def _drop_constraint(table: str, name: str) -> str:
    return _alter(table, f"DROP CONSTRAINT {_q(name)}")


# --------------------------------------------------------------------------
# Type change classification
# --------------------------------------------------------------------------

_INT_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TEXTUAL = ("VARCHAR", "CHAR", "TEXT")
_TYPE_RE = re.compile(r"^(?P<base>[A-Z][A-Z0-9_ ]*?)(?:\((?P<args>[0-9, ]*)\))?$")


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.match(data_type)
    if not match:
        return None
    args = match.group("args")
    numbers = tuple(int(a) for a in args.split(",") if a.strip()) if args else ()
    return match.group("base"), numbers


def classify_type_change(old: str, new: str) -> str:
    """Return ``"widening"`` when every old value fits the new type, else ``"narrowing"``."""
    if old == new:
        return "identical"
    a, b = _split_type(old), _split_type(new)
    if a is None or b is None:
        return "narrowing"
    (old_base, old_args), (new_base, new_args) = a, b
    if old_base in _INT_RANK and new_base in _INT_RANK:
        return "widening" if _INT_RANK[new_base] >= _INT_RANK[old_base] else "narrowing"
    if old_base in _INT_RANK and new_base == "NUMERIC":
        if not new_args:
            return "widening"
        digits = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}[old_base]
        precision = new_args[0]
        scale = new_args[1] if len(new_args) > 1 else 0
        return "widening" if precision - scale >= digits else "narrowing"
    if old_base in _FLOAT_RANK and new_base in _FLOAT_RANK:
        return "widening" if _FLOAT_RANK[new_base] >= _FLOAT_RANK[old_base] else "narrowing"
    if old_base == "NUMERIC" and new_base == "NUMERIC":
        if not new_args:
            return "widening"
        if not old_args:
            return "narrowing"
        old_p, old_s = old_args[0], old_args[1] if len(old_args) > 1 else 0
        new_p, new_s = new_args[0], new_args[1] if len(new_args) > 1 else 0
        if new_s >= old_s and new_p - new_s >= old_p - old_s:
            return "widening"
        return "narrowing"
    if old_base in ("VARCHAR", "CHAR") and new_base == "TEXT":
        return "widening"
    if old_base == "VARCHAR" and new_base == "VARCHAR":
        if not new_args:
            return "widening"
        if not old_args:
            return "narrowing"
        return "widening" if new_args[0] >= old_args[0] else "narrowing"
    if old_base == "CHAR" and new_base == "VARCHAR":
        old_len = old_args[0] if old_args else 1
        if not new_args or new_args[0] >= old_len:
            return "widening"
        return "narrowing"
    return "narrowing"


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, Schema):
        return schema
    if isinstance(schema, str):
        return parse_ddl(schema)
    raise TypeError("expected a Schema or DDL text")


class _Builder:
    def __init__(self) -> None:
        self.ops: list[Operation] = []

    def add(
        self,
        phase: str,
        kind: str,
        table: str,
        target: str,
        risk: str,
        forward: list[str] | tuple[str, ...],
        rollback: list[str] | tuple[str, ...] | None,
        detail: str,
        ordinal: int = 0,
    ) -> None:
        self.ops.append(
            Operation(
                kind=kind,
                table=table,
                target=target,
                risk=risk,
                forward_sql=tuple(forward),
                rollback_sql=None if rollback is None else tuple(rollback),
                detail=detail,
                phase=_PHASE[phase],
                ordinal=ordinal,
            )
        )

    def sorted(self) -> tuple[Operation, ...]:
        # Ties keep insertion order, which is itself deterministic (sorted
        # names, declaration order, then type -> nullability -> default).
        indexed = sorted(
            enumerate(self.ops),
            key=lambda pair: (pair[1].phase, pair[1].table, pair[1].ordinal, pair[0]),
        )
        return tuple(op for _, op in indexed)


def _by_name(items) -> dict:
    return {item.name: item for item in items}


def _diff_new_table(b: _Builder, table: Table, target: Schema) -> None:
    b.add(
        "create_table", "create_table", table.name, table.name, SAFE,
        [_create_table_sql(table)],
        [f"DROP TABLE {_q(table.name)}"],
        f"create table {table.name} with {len(table.columns)} column(s)",
    )
    for fk in table.foreign_keys:
        b.add(
            "add_foreign_key", "add_foreign_key", table.name, fk.name, SAFE,
            [_alter(table.name, f"ADD {_fk_sql(fk)}")],
            [_drop_constraint(table.name, fk.name)],
            f"add foreign key {fk.name} on new table {table.name}",
        )
    for index in target.indexes_for(table.name):
        b.add(
            "create_index", "create_index", table.name, index.name, SAFE,
            [_create_index_sql(index)],
            [_drop_index_sql(index)],
            f"create index {index.name} on new table {table.name}",
        )


def _diff_dropped_table(b: _Builder, table: Table, base: Schema, dropped: set[str]) -> None:
    b.add(
        "drop_table", "drop_table", table.name, table.name, DESTRUCTIVE,
        [f"DROP TABLE {_q(table.name)}"],
        None,
        f"drop table {table.name}: all rows are lost",
    )
    # Foreign keys between dropped tables are removed first so that table
    # drops never depend on one another.
    for fk in table.foreign_keys:
        if fk.ref_table in dropped and fk.ref_table != table.name:
            b.add(
                "drop_foreign_key", "drop_foreign_key", table.name, fk.name, SAFE,
                [_drop_constraint(table.name, fk.name)],
                [_alter(table.name, f"ADD {_fk_sql(fk)}")],
                f"drop foreign key {fk.name} before dropping table {table.name}",
            )


def _diff_columns(b: _Builder, old: Table, new: Table) -> None:
    name = new.name
    old_cols = _by_name(old.columns)
    for ordinal, column in enumerate(new.columns):
        if column.name in old_cols:
            continue
        if column.nullable:
            risk, note = SAFE, "nullable column"
        elif column.default is not None:
            risk, note = LOCK_WARNING, "NOT NULL with default may rewrite the table"
        else:
            risk, note = LOCK_WARNING, "NOT NULL without default fails on non-empty tables; backfill required"
        b.add(
            "add_column", "add_column", name, column.name, risk,
            [_alter(name, f"ADD COLUMN {_column_sql(column)}")],
            [_alter(name, f"DROP COLUMN {_q(column.name)}")],
            f"add column {name}.{column.name}: {note}",
            ordinal,
        )
    new_cols = _by_name(new.columns)
    for ordinal, column in enumerate(old.columns):
        if column.name in new_cols:
            continue
        b.add(
            "drop_column", "drop_column", name, column.name, DESTRUCTIVE,
            [_alter(name, f"DROP COLUMN {_q(column.name)}")],
            None,
            f"drop column {name}.{column.name}: column data is lost",
            ordinal,
        )
    for ordinal, column in enumerate(new.columns):
        before = old_cols.get(column.name)
        if before is None:
            continue
        cname = _q(column.name)
        if before.data_type != column.data_type:
            change = classify_type_change(before.data_type, column.data_type)
            if change == "widening":
                b.add(
                    "alter_column", "alter_column_type", name, column.name, LOCK_WARNING,
                    [_alter(name, f"ALTER COLUMN {cname} TYPE {column.data_type}")],
                    [_alter(name, f"ALTER COLUMN {cname} TYPE {before.data_type}")],
                    f"widen {name}.{column.name} from {before.data_type} to {column.data_type}: may rewrite the table",
                    ordinal,
                )
            else:
                b.add(
                    "alter_column", "alter_column_type", name, column.name, DESTRUCTIVE,
                    [_alter(name, f"ALTER COLUMN {cname} TYPE {column.data_type} USING {cname}::{column.data_type}")],
                    None,
                    f"change {name}.{column.name} from {before.data_type} to {column.data_type}: values may be truncated or fail to convert",
                    ordinal,
                )
        if before.nullable != column.nullable:
            if column.nullable:
                b.add(
                    "alter_column", "drop_not_null", name, column.name, SAFE,
                    [_alter(name, f"ALTER COLUMN {cname} DROP NOT NULL")],
                    [_alter(name, f"ALTER COLUMN {cname} SET NOT NULL")],
                    f"allow NULL in {name}.{column.name}",
                    ordinal,
                )
            else:
                b.add(
                    "alter_column", "set_not_null", name, column.name, LOCK_WARNING,
                    [_alter(name, f"ALTER COLUMN {cname} SET NOT NULL")],
                    [_alter(name, f"ALTER COLUMN {cname} DROP NOT NULL")],
                    f"require NOT NULL in {name}.{column.name}: full table scan under lock",
                    ordinal,
                )
        if before.default != column.default:
            def default_sql(value: str | None) -> str:
                if value is None:
                    return _alter(name, f"ALTER COLUMN {cname} DROP DEFAULT")
                return _alter(name, f"ALTER COLUMN {cname} SET DEFAULT {value}")

            b.add(
                "alter_column", "alter_column_default", name, column.name, SAFE,
                [default_sql(column.default)],
                [default_sql(before.default)],
                f"change default of {name}.{column.name}",
                ordinal,
            )


def _diff_constraints(b: _Builder, old: Table, new: Table, dropped_columns: set[str]) -> None:
    name = new.name
    if (old.primary_key, old.pk_constraint_name) != (new.primary_key, new.pk_constraint_name):
        if old.primary_key:
            add_back = [_alter(name, f"ADD {_pk_sql(old)}")]
            b.add(
                "drop_constraint", "drop_primary_key", name, old.pk_constraint_name, LOCK_WARNING,
                [_drop_constraint(name, old.pk_constraint_name)],
                None if set(old.primary_key) & dropped_columns else add_back,
                f"drop primary key {old.pk_constraint_name} on {name}",
            )
        if new.primary_key:
            b.add(
                "add_constraint", "add_primary_key", name, new.pk_constraint_name, LOCK_WARNING,
                [_alter(name, f"ADD {_pk_sql(new)}")],
                [_drop_constraint(name, new.pk_constraint_name)],
                f"add primary key {new.pk_constraint_name} on {name}: builds a unique index under lock",
            )
    for kind, render, label, old_items, new_items in (
        ("unique", _unique_sql, "unique constraint", old.uniques, new.uniques),
        ("check", _check_sql, "check constraint", old.checks, new.checks),
    ):
        old_map, new_map = _by_name(old_items), _by_name(new_items)
        for cname in sorted(set(old_map) | set(new_map)):
            before, after = old_map.get(cname), new_map.get(cname)
            if before == after:
                continue
            if before is not None:
                lossy = kind == "unique" and bool(set(before.columns) & dropped_columns)
                b.add(
                    "drop_constraint", f"drop_{kind}", name, cname, SAFE,
                    [_drop_constraint(name, cname)],
                    None if lossy else [_alter(name, f"ADD {render(before)}")],
                    f"drop {label} {cname} on {name}",
                )
            if after is not None:
                b.add(
                    "add_constraint", f"add_{kind}", name, cname, LOCK_WARNING,
                    [_alter(name, f"ADD {render(after)}")],
                    [_drop_constraint(name, cname)],
                    f"add {label} {cname} on {name}: validates existing rows under lock",
                )


def _diff_foreign_keys(
    b: _Builder, old: Table, new: Table, dropped_columns: set[str]
) -> None:
    name = new.name
    old_map, new_map = _by_name(old.foreign_keys), _by_name(new.foreign_keys)
    for fname in sorted(set(old_map) | set(new_map)):
        before, after = old_map.get(fname), new_map.get(fname)
        if before == after:
            continue
        if before is not None:
            lossy = bool(set(before.columns) & dropped_columns)
            b.add(
                "drop_foreign_key", "drop_foreign_key", name, fname, SAFE,
                [_drop_constraint(name, fname)],
                None if lossy else [_alter(name, f"ADD {_fk_sql(before)}")],
                f"drop foreign key {fname} on {name}",
            )
        if after is not None:
            b.add(
                "add_foreign_key", "add_foreign_key", name, fname, LOCK_WARNING,
                [_alter(name, f"ADD {_fk_sql(after)}")],
                [_drop_constraint(name, fname)],
                f"add foreign key {fname} on {name}: validates existing rows and locks {after.ref_table}",
            )


def _diff_indexes(b: _Builder, base: Schema, target: Schema, created: set[str], dropped: set[str], dropped_columns: dict[str, set[str]]) -> None:
    old_map, new_map = _by_name(base.indexes), _by_name(target.indexes)
    for iname in sorted(set(old_map) | set(new_map)):
        before, after = old_map.get(iname), new_map.get(iname)
        if before == after:
            continue
        if after is not None and after.table in created:
            if before is not None and before.table not in dropped:
                b.add(
                    "drop_index", "drop_index", before.table, iname, SAFE,
                    [_drop_index_sql(before)],
                    [_create_index_sql(before)],
                    f"drop index {iname} on {before.table}",
                )
            continue  # creation is emitted with the new table
        if before is not None and before.table in dropped:
            if after is not None:
                b.add(
                    "create_index", "create_index", after.table, iname, LOCK_WARNING,
                    [_create_index_sql(after)],
                    [_drop_index_sql(after)],
                    f"create index {iname} on {after.table}: blocks writes while building",
                )
            continue  # dropped implicitly with its table
        lossy = before is not None and bool(
            set(before.column_names) & dropped_columns.get(before.table, set())
        )
        if before is not None and after is not None:
            b.add(
                "create_index", "rebuild_index", after.table, iname, LOCK_WARNING,
                [_drop_index_sql(before, if_exists=True), _create_index_sql(after)],
                None if lossy else [_drop_index_sql(after, if_exists=True), _create_index_sql(before)],
                f"rebuild index {iname} on {after.table}: definition changed; blocks writes while building",
            )
        elif before is not None:
            b.add(
                "drop_index", "drop_index", before.table, iname, SAFE,
                [_drop_index_sql(before)],
                None if lossy else [_create_index_sql(before)],
                f"drop index {iname} on {before.table}",
            )
        else:
            assert after is not None
            b.add(
                "create_index", "create_index", after.table, iname, LOCK_WARNING,
                [_create_index_sql(after)],
                [_drop_index_sql(after)],
                f"create index {iname} on {after.table}: blocks writes while building",
            )


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[Operation, ...]:
    """Return the ordered operations that migrate ``base`` into ``target``."""
    base, target = _coerce(base), _coerce(target)
    b = _Builder()
    old_tables, new_tables = _by_name(base.tables), _by_name(target.tables)
    created = set(new_tables) - set(old_tables)
    dropped = set(old_tables) - set(new_tables)
    dropped_columns: dict[str, set[str]] = {}

    for name in sorted(created):
        _diff_new_table(b, new_tables[name], target)
    for name in sorted(dropped):
        _diff_dropped_table(b, old_tables[name], base, dropped)
    for name in sorted(set(old_tables) & set(new_tables)):
        old, new = old_tables[name], new_tables[name]
        gone = set(old.column_names) - set(new.column_names)
        dropped_columns[name] = gone
        _diff_columns(b, old, new)
        _diff_constraints(b, old, new, gone)
        _diff_foreign_keys(b, old, new, gone)
    _diff_indexes(b, base, target, created, dropped, dropped_columns)
    return b.sorted()


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Build a :class:`MigrationPlan` (forward + rollback) from two schemas."""
    return MigrationPlan(operations=diff_schemas(base, target))
