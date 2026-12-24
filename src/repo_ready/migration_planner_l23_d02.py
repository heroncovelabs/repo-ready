"""Deterministic schema diff engine and migration/rollback planner.

:func:`plan_migration` compares a *base* and a *target* schema (either
:class:`~repo_ready.sql_schema_model_l23_d02.Schema` objects or DDL text) and
returns a :class:`MigrationPlan` of :class:`MigrationOperation` records.  Both
schemas are validated first, so invalid input fails closed with
:class:`~repo_ready.sql_schema_model_l23_d02.SchemaValidationError`.

Detected changes: table creates/drops, column adds/drops, column type,
nullability and default changes, index creates/drops/rebuilds and constraint
creates/drops.  Objects are matched by name, so a rename shows up as a drop
plus an add.  A changed index or constraint is rebuilt as a drop followed by
a create.

Every operation carries a risk level:

- ``safe``: no data loss and no long blocking lock;
- ``lock_warning``: no data loss, but the statement may rewrite or scan the
  table under a lock, or fail on existing rows;
- ``destructive``: data is lost (dropped tables/columns, lossy type changes).

Each operation has forward SQL and, when the change is lossless, rollback SQL
(``None`` otherwise).  Operations are ordered so every statement is valid
when run in sequence: foreign keys are dropped first, then other constraints
and indexes, then tables are dropped and created, columns altered, and new
constraints, indexes and finally foreign keys are added.  Ties are broken by
table and object name, so the same input always yields the same plan.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_d02 import (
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
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)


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
        return tuple(step for op in self.operations for step in op.forward_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Steps undoing the whole plan, or ``None`` if any step loses data."""
        if self.irreversible_operations:
            return None
        return tuple(
            step for op in reversed(self.operations) for step in op.rollback_sql or ()
        )

    @property
    def highest_risk(self) -> str:
        return max(
            (op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE
        )


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration that turns ``base`` into ``target``."""
    return MigrationPlan(diff_schemas(base, target))


def diff_schemas(
    base: Schema | str, target: Schema | str
) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that turn ``base`` into ``target``."""
    old, new = _coerce(base), _coerce(target)
    old_tables = {table.name: table for table in old.tables}
    new_tables = {table.name: table for table in new.tables}
    dropped = sorted(old_tables.keys() - new_tables.keys())
    created = sorted(new_tables.keys() - old_tables.keys())
    kept = sorted(old_tables.keys() & new_tables.keys())

    fk_drops: list[MigrationOperation] = []
    constraint_drops: list[MigrationOperation] = []
    constraint_adds: list[MigrationOperation] = []
    fk_adds: list[MigrationOperation] = []
    for name in sorted(dropped + kept):
        old_cons = {con.name: con for con in old_tables[name].constraints}
        new_table = new_tables.get(name)
        new_cons = {con.name: con for con in new_table.constraints} if new_table else {}
        for con_name in sorted(old_cons):
            con = old_cons[con_name]
            if new_cons.get(con_name) == con:
                continue
            if con.kind == FOREIGN_KEY:
                fk_drops.append(_drop_constraint(name, con))
            elif new_table is not None:
                constraint_drops.append(_drop_constraint(name, con))
        for con_name in sorted(new_cons):
            con = new_cons[con_name]
            if old_cons.get(con_name) != con:
                target_list = fk_adds if con.kind == FOREIGN_KEY else constraint_adds
                target_list.append(_add_constraint(name, con, new_table=False))
    for name in created:
        for con in sorted(new_tables[name].constraints, key=lambda c: c.name):
            if con.kind == FOREIGN_KEY:
                fk_adds.append(_add_constraint(name, con, new_table=True))

    old_indexes = {index.name: index for index in old.indexes}
    new_indexes = {index.name: index for index in new.indexes}
    index_drops = [
        _drop_index(old_indexes[name])
        for name in sorted(old_indexes)
        if old_indexes[name] != new_indexes.get(name)
        and old_indexes[name].table not in dropped
    ]
    index_adds = [
        _create_index(new_indexes[name], new_table=new_indexes[name].table in created)
        for name in sorted(new_indexes)
        if new_indexes[name] != old_indexes.get(name)
    ]

    column_changes: list[MigrationOperation] = []
    for name in kept:
        column_changes.extend(_diff_columns(old_tables[name], new_tables[name]))

    return (
        *fk_drops,
        *constraint_drops,
        *sorted(index_drops, key=_object_key),
        *(_drop_table(old_tables[name]) for name in dropped),
        *(_create_table(new_tables[name]) for name in created),
        *column_changes,
        *constraint_adds,
        *sorted(index_adds, key=_object_key),
        *fk_adds,
    )


def _object_key(op: MigrationOperation) -> tuple[str, str]:
    return op.table, op.target


def _coerce(schema: Schema | str) -> Schema:
    if isinstance(schema, str):
        return parse_schema(schema)
    return validate_schema(schema)


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def _create_table(table: Table) -> MigrationOperation:
    elements = [col.to_sql() for col in table.columns]
    elements.extend(
        con.to_sql() for con in table.constraints if con.kind != FOREIGN_KEY
    )
    name = quote_ident(table.name)
    return MigrationOperation(
        kind="create_table",
        table=table.name,
        target=table.name,
        risk=SAFE,
        reason="new table",
        forward_sql=(f"CREATE TABLE {name} ({', '.join(elements)});",),
        rollback_sql=(f"DROP TABLE {name};",),
    )


def _drop_table(table: Table) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_table",
        table=table.name,
        target=table.name,
        risk=DESTRUCTIVE,
        reason="dropping a table deletes all of its rows",
        forward_sql=(f"DROP TABLE {quote_ident(table.name)};",),
        rollback_sql=None,
    )


# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------


def _diff_columns(old: Table, new: Table) -> list[MigrationOperation]:
    alter = f"ALTER TABLE {quote_ident(new.name)}"
    ops: list[MigrationOperation] = []
    for col in old.columns:
        if new.column(col.name) is None:
            ops.append(
                _column_op(
                    "drop_column", new.name, col, DESTRUCTIVE,
                    "dropping a column deletes its data",
                    f"{alter} DROP COLUMN {quote_ident(col.name)};", None,
                )
            )
    for col in new.columns:
        if old.column(col.name) is None:
            ops.append(_add_column(alter, new.name, col))
    for col in new.columns:
        before = old.column(col.name)
        if before is not None:
            ops.extend(_alter_column(alter, new.name, before, col))
    return ops


def _column_op(
    kind: str,
    table: str,
    col: Column,
    risk: str,
    reason: str,
    forward: str,
    rollback: str | None,
) -> MigrationOperation:
    return MigrationOperation(
        kind=kind,
        table=table,
        target=col.name,
        risk=risk,
        reason=reason,
        forward_sql=(forward,),
        rollback_sql=None if rollback is None else (rollback,),
    )


def _add_column(alter: str, table: str, col: Column) -> MigrationOperation:
    if col.nullable or col.default is not None:
        risk, reason = SAFE, "new nullable or defaulted column"
    else:
        risk = LOCK_WARNING
        reason = "NOT NULL column without a default fails on non-empty tables"
    return _column_op(
        "add_column", table, col, risk, reason,
        f"{alter} ADD COLUMN {col.to_sql()};",
        f"{alter} DROP COLUMN {quote_ident(col.name)};",
    )


def _alter_column(
    alter: str, table: str, old: Column, new: Column
) -> list[MigrationOperation]:
    column = f"{alter} ALTER COLUMN {quote_ident(new.name)}"
    ops: list[MigrationOperation] = []
    if old.data_type != new.data_type:
        forward = f"{column} TYPE {new.data_type};"
        if _is_widening(old.data_type, new.data_type):
            ops.append(
                _column_op(
                    "alter_column_type", table, new, LOCK_WARNING,
                    f"widening {old.data_type} to {new.data_type} may rewrite the table",
                    forward, f"{column} TYPE {old.data_type};",
                )
            )
        else:
            ops.append(
                _column_op(
                    "alter_column_type", table, new, DESTRUCTIVE,
                    f"converting {old.data_type} to {new.data_type} may lose data",
                    forward, None,
                )
            )
    if old.nullable and not new.nullable:
        ops.append(
            _column_op(
                "set_not_null", table, new, LOCK_WARNING,
                "adding NOT NULL scans the table under lock",
                f"{column} SET NOT NULL;", f"{column} DROP NOT NULL;",
            )
        )
    elif new.nullable and not old.nullable:
        ops.append(
            _column_op(
                "drop_not_null", table, new, SAFE, "relaxing NOT NULL",
                f"{column} DROP NOT NULL;", f"{column} SET NOT NULL;",
            )
        )
    if old.default != new.default:
        ops.append(
            _column_op(
                "alter_column_default", table, new, SAFE, "default value changed",
                _default_sql(column, new.default), _default_sql(column, old.default),
            )
        )
    return ops


def _default_sql(column: str, default: str | None) -> str:
    if default is None:
        return f"{column} DROP DEFAULT;"
    return f"{column} SET DEFAULT {default};"


_TYPE_RE = re.compile(r"(?P<base>[A-Z][A-Z ]*?)(?:\((?P<args>\d+(?:,\d+)*)\))?")
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}
_STRING_TYPES = frozenset({"VARCHAR", "TEXT"})


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.fullmatch(data_type)
    if match is None:
        return None
    args = match.group("args")
    return match.group("base"), tuple(int(a) for a in args.split(",")) if args else ()


def _is_widening(old: str, new: str) -> bool:
    """True when every ``old`` value converts to ``new`` without loss."""
    old_parts, new_parts = _split_type(old), _split_type(new)
    if old_parts is None or new_parts is None:
        return False
    (old_base, old_args), (new_base, new_args) = old_parts, new_parts
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_base in ranks and new_base in ranks:
            return ranks[old_base] < ranks[new_base]
    if old_base in _STRING_TYPES and new_base in _STRING_TYPES:
        if new_base == "TEXT" or not new_args:
            return True
        return old_base == "VARCHAR" and bool(old_args) and new_args[0] > old_args[0]
    if old_base == new_base == "NUMERIC" and len(old_args) == len(new_args) == 2:
        old_precision, old_scale = old_args
        new_precision, new_scale = new_args
        return (
            new_scale >= old_scale
            and new_precision - new_scale >= old_precision - old_scale
        )
    return False


# --------------------------------------------------------------------------
# Constraints and indexes
# --------------------------------------------------------------------------


def _add_constraint_sql(table: str, con: Constraint) -> str:
    return f"ALTER TABLE {quote_ident(table)} ADD {con.to_sql()};"


def _drop_constraint_sql(table: str, con: Constraint) -> str:
    return (
        f"ALTER TABLE {quote_ident(table)} DROP CONSTRAINT {quote_ident(con.name)};"
    )


def _add_constraint(table: str, con: Constraint, *, new_table: bool) -> MigrationOperation:
    if new_table:
        risk, reason = SAFE, "constraint on a new table"
    else:
        risk, reason = LOCK_WARNING, "validating existing rows locks the table"
    return MigrationOperation(
        kind="add_constraint",
        table=table,
        target=con.name,
        risk=risk,
        reason=reason,
        forward_sql=(_add_constraint_sql(table, con),),
        rollback_sql=(_drop_constraint_sql(table, con),),
    )


def _drop_constraint(table: str, con: Constraint) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_constraint",
        table=table,
        target=con.name,
        risk=SAFE,
        reason="removing a constraint keeps all data",
        forward_sql=(_drop_constraint_sql(table, con),),
        rollback_sql=(_add_constraint_sql(table, con),),
    )


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_ident(index.name)};"


def _create_index(index: Index, *, new_table: bool) -> MigrationOperation:
    if new_table:
        risk, reason = SAFE, "index on a new table"
    else:
        risk, reason = LOCK_WARNING, "building an index blocks writes to the table"
    return MigrationOperation(
        kind="create_index",
        table=index.table,
        target=index.name,
        risk=risk,
        reason=reason,
        forward_sql=(index.to_sql(),),
        rollback_sql=(_drop_index_sql(index),),
    )


def _drop_index(index: Index) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_index",
        table=index.table,
        target=index.name,
        risk=SAFE,
        reason="indexes hold no data and can be rebuilt",
        forward_sql=(_drop_index_sql(index),),
        rollback_sql=(index.to_sql(),),
    )
