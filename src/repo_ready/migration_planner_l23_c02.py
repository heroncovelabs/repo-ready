"""Deterministic schema diff engine and safe migration/rollback planner.

Pure standard library.  :func:`plan_migration` compares a *base* and a
*target* :class:`~repo_ready.sql_schema_model_l23_c02.Schema` (or DDL text,
parsed with :func:`~repo_ready.sql_schema_model_l23_c02.parse_ddl`) and returns
a :class:`MigrationPlan` of :class:`Operation` objects.

Every operation carries a risk level:

``safe``
    Metadata-only or additive change that cannot lose data.
``lock_warning``
    Lossless, but rewrites, scans or locks a populated table (type widening,
    ``SET NOT NULL``, index builds, constraint validation).
``destructive``
    Drops data: dropped tables or columns and narrowing type changes.

Each operation emits forward SQL and, when the change is lossless, rollback
SQL (``rollback_sql`` is ``None`` otherwise).  Operations are ordered so the
forward script applies cleanly:

1. drop constraints (foreign keys first), 2. drop indexes, 3. add columns,
4. alter columns, 5. add primary/unique/check constraints, 6. create tables
(foreign-key dependencies first), 7. rebuild indexes, 8. create indexes,
9. add foreign keys, 10. drop columns, 11. drop tables (dependents first).

Within a phase operations are sorted by table and object name, so the same
inputs always produce the same plan.  The plan's rollback script replays the
operations' rollback SQL in reverse order and is only produced when every
operation is reversible.
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
    quote_identifier,
)

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_TYPE_RE = re.compile(r"^(?P<base>[A-Z][A-Z ]*?)(?:\((?P<size>\d+)(?:, (?P<scale>\d+))?\))?$")


@dataclass(frozen=True)
class Operation:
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

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": None if self.rollback_sql is None else list(self.rollback_sql),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(sql for operation in self.operations for sql in operation.forward_sql)

    @property
    def reversible(self) -> bool:
        return all(operation.reversible for operation in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Full rollback script, or ``()`` when any operation is irreversible."""
        if not self.reversible:
            return ()
        return tuple(sql for operation in reversed(self.operations) for sql in operation.rollback_sql or ())

    @property
    def irreversible_operations(self) -> tuple[Operation, ...]:
        return tuple(operation for operation in self.operations if not operation.reversible)

    @property
    def max_risk(self) -> str:
        return max((operation.risk for operation in self.operations), key=RISK_LEVELS.index, default=SAFE)

    def to_dict(self) -> dict[str, object]:
        return {
            "max_risk": self.max_risk,
            "reversible": self.reversible,
            "operations": [operation.to_dict() for operation in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
        }


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the ordered migration that turns ``base`` into ``target``."""
    return MigrationPlan(operations=diff_schemas(base, target))


def diff_schemas(base: Schema | str, target: Schema | str) -> tuple[Operation, ...]:
    """Return the ordered, risk-classified operations from ``base`` to ``target``."""
    base_schema = parse_ddl(base) if isinstance(base, str) else base
    target_schema = parse_ddl(target) if isinstance(target, str) else target
    base_tables = {table.name: table for table in base_schema.tables}
    target_tables = {table.name: table for table in target_schema.tables}
    kept = sorted(base_tables.keys() & target_tables.keys())
    added = _creation_order([target_tables[name] for name in sorted(target_tables.keys() - base_tables.keys())])
    dropped = _creation_order([base_tables[name] for name in sorted(base_tables.keys() - target_tables.keys())])

    dropped_constraints: list[tuple[str, Constraint]] = []
    add_key_ops, add_fk_ops = [], []
    add_column_ops, alter_column_ops, drop_column_ops = [], [], []
    for name in kept:
        old, new = base_tables[name], target_tables[name]
        old_constraints = {constraint.name: constraint for constraint in old.constraints}
        new_constraints = {constraint.name: constraint for constraint in new.constraints}
        for constraint_name in sorted(old_constraints):
            if new_constraints.get(constraint_name) != old_constraints[constraint_name]:
                dropped_constraints.append((name, old_constraints[constraint_name]))
        for constraint_name in sorted(new_constraints):
            constraint = new_constraints[constraint_name]
            if old_constraints.get(constraint_name) != constraint:
                operation = _add_constraint(name, constraint)
                (add_fk_ops if constraint.kind == FOREIGN_KEY else add_key_ops).append(operation)
        for column in new.columns:
            previous = old.column(column.name)
            if previous is None:
                add_column_ops.append(_add_column(name, column))
            else:
                alter_column_ops.extend(_alter_column(name, previous, column))
        for column in old.columns:
            if new.column(column.name) is None:
                drop_column_ops.append(_drop_column(name, column))
    dropped_constraints.sort(key=lambda item: (item[1].kind != FOREIGN_KEY, item[0], item[1].name))
    drop_constraint_ops = [_drop_constraint(table, constraint) for table, constraint in dropped_constraints]
    for operation_list in (add_column_ops, drop_column_ops):
        operation_list.sort(key=lambda operation: (operation.table, operation.name))

    drop_index_ops, rebuild_index_ops, add_index_ops = _index_operations(
        base_schema, target_schema, {table.name for table in added}, {table.name for table in dropped}
    )

    operations = [
        *drop_constraint_ops,
        *drop_index_ops,
        *add_column_ops,
        *alter_column_ops,
        *add_key_ops,
        *(_add_table(table) for table in added),
        *rebuild_index_ops,
        *add_index_ops,
        *add_fk_ops,
        *drop_column_ops,
        *(_drop_table(table) for table in reversed(dropped)),
    ]
    return tuple(operations)


def _creation_order(tables: list[Table]) -> list[Table]:
    """Order tables so referenced tables come before the tables referencing them."""
    by_name = {table.name: table for table in tables}
    dependencies = {
        table.name: {
            constraint.ref_table
            for constraint in table.constraints
            if constraint.kind == FOREIGN_KEY and constraint.ref_table in by_name and constraint.ref_table != table.name
        }
        for table in tables
    }
    ready = [name for name, deps in dependencies.items() if not deps]
    heapq.heapify(ready)
    ordered: list[Table] = []
    while ready:
        name = heapq.heappop(ready)
        ordered.append(by_name[name])
        for other, deps in dependencies.items():
            if name in deps:
                deps.discard(name)
                if not deps:
                    heapq.heappush(ready, other)
    if len(ordered) != len(tables):
        cycle = sorted(name for name, deps in dependencies.items() if deps)
        raise SchemaValidationError("foreign_key_cycle", f"foreign keys form a cycle between tables {cycle}")
    return ordered


def _index_operations(
    base: Schema, target: Schema, added_tables: set[str], dropped_tables: set[str]
) -> tuple[list[Operation], list[Operation], list[Operation]]:
    drops, rebuilds, adds = [], [], []
    for index in base.indexes:
        if target.index(index.name) is None and index.table not in dropped_tables:
            drops.append(
                Operation(
                    kind="drop_index",
                    table=index.table,
                    name=index.name,
                    risk=LOCK_WARNING,
                    forward_sql=(_drop_index_sql(index),),
                    rollback_sql=(index.to_sql(),),
                    reason="dropping an index locks the table and rollback must rebuild it",
                )
            )
    for index in target.indexes:
        previous = base.index(index.name)
        if previous is None:
            on_new_table = index.table in added_tables
            adds.append(
                Operation(
                    kind="add_index",
                    table=index.table,
                    name=index.name,
                    risk=SAFE if on_new_table else LOCK_WARNING,
                    forward_sql=(index.to_sql(),),
                    rollback_sql=(_drop_index_sql(index),),
                    reason="index on a new, empty table" if on_new_table else "index build locks writes",
                )
            )
        elif previous != index:
            rebuilds.append(
                Operation(
                    kind="rebuild_index",
                    table=index.table,
                    name=index.name,
                    risk=LOCK_WARNING,
                    forward_sql=(_drop_index_sql(previous), index.to_sql()),
                    rollback_sql=(_drop_index_sql(index), previous.to_sql()),
                    reason="index definition changed; rebuild locks writes",
                )
            )
    return drops, rebuilds, adds


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {quote_identifier(index.name)};"


def _alter_table_sql(table: str, clause: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {clause};"


def _add_table(table: Table) -> Operation:
    return Operation(
        kind="add_table",
        table=table.name,
        name=table.name,
        risk=SAFE,
        forward_sql=(table.to_sql(),),
        rollback_sql=(f"DROP TABLE {quote_identifier(table.name)};",),
        reason="new table",
    )


def _drop_table(table: Table) -> Operation:
    return Operation(
        kind="drop_table",
        table=table.name,
        name=table.name,
        risk=DESTRUCTIVE,
        forward_sql=(f"DROP TABLE {quote_identifier(table.name)};",),
        rollback_sql=None,
        reason="dropping a table deletes its rows",
    )


def _add_column(table: str, column: Column) -> Operation:
    rewrites = not column.nullable and column.default is None
    return Operation(
        kind="add_column",
        table=table,
        name=column.name,
        risk=LOCK_WARNING if rewrites else SAFE,
        forward_sql=(_alter_table_sql(table, f"ADD COLUMN {column.to_sql()}"),),
        rollback_sql=(_alter_table_sql(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
        reason="NOT NULL column without default fails or rewrites populated tables" if rewrites else "new column",
    )


def _drop_column(table: str, column: Column) -> Operation:
    return Operation(
        kind="drop_column",
        table=table,
        name=column.name,
        risk=DESTRUCTIVE,
        forward_sql=(_alter_table_sql(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
        rollback_sql=None,
        reason="dropping a column deletes its values",
    )


def _alter_column(table: str, old: Column, new: Column) -> list[Operation]:
    column = quote_identifier(new.name)
    operations = []
    if old.data_type != new.data_type:
        widening = _is_widening(old.data_type, new.data_type)
        operations.append(
            Operation(
                kind="alter_column_type",
                table=table,
                name=new.name,
                risk=LOCK_WARNING if widening else DESTRUCTIVE,
                forward_sql=(_alter_table_sql(table, f"ALTER COLUMN {column} TYPE {new.data_type}"),),
                rollback_sql=(
                    (_alter_table_sql(table, f"ALTER COLUMN {column} TYPE {old.data_type}"),) if widening else None
                ),
                reason=(
                    f"widening {old.data_type} to {new.data_type} rewrites the table"
                    if widening
                    else f"converting {old.data_type} to {new.data_type} may truncate or reject values"
                ),
            )
        )
    if old.nullable != new.nullable:
        set_sql = _alter_table_sql(table, f"ALTER COLUMN {column} SET NOT NULL")
        drop_sql = _alter_table_sql(table, f"ALTER COLUMN {column} DROP NOT NULL")
        operations.append(
            Operation(
                kind="alter_column_nullability",
                table=table,
                name=new.name,
                risk=SAFE if new.nullable else LOCK_WARNING,
                forward_sql=(drop_sql,) if new.nullable else (set_sql,),
                rollback_sql=(set_sql,) if new.nullable else (drop_sql,),
                reason="relaxing NOT NULL" if new.nullable else "SET NOT NULL scans the table under lock",
            )
        )
    if old.default != new.default:
        operations.append(
            Operation(
                kind="alter_column_default",
                table=table,
                name=new.name,
                risk=SAFE,
                forward_sql=(_default_sql(table, column, new.default),),
                rollback_sql=(_default_sql(table, column, old.default),),
                reason="default changes affect only future inserts",
            )
        )
    return operations


def _default_sql(table: str, column: str, default: str | None) -> str:
    clause = "DROP DEFAULT" if default is None else f"SET DEFAULT {default}"
    return _alter_table_sql(table, f"ALTER COLUMN {column} {clause}")


def _add_constraint(table: str, constraint: Constraint) -> Operation:
    return Operation(
        kind="add_constraint",
        table=table,
        name=constraint.name,
        risk=LOCK_WARNING,
        forward_sql=(_alter_table_sql(table, f"ADD {constraint.to_sql()}"),),
        rollback_sql=(_alter_table_sql(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),),
        reason=f"adding a {constraint.kind} constraint validates existing rows under lock",
    )


def _drop_constraint(table: str, constraint: Constraint) -> Operation:
    return Operation(
        kind="drop_constraint",
        table=table,
        name=constraint.name,
        risk=SAFE,
        forward_sql=(_alter_table_sql(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),),
        rollback_sql=(_alter_table_sql(table, f"ADD {constraint.to_sql()}"),),
        reason=f"dropping a {constraint.kind} constraint is metadata-only",
    )


def _is_widening(old: str, new: str) -> bool:
    """Return True when every ``old`` value converts to ``new`` without loss."""
    if old in _INTEGER_RANK and new in _INTEGER_RANK:
        return _INTEGER_RANK[new] > _INTEGER_RANK[old]
    if old == "REAL" and new == "DOUBLE PRECISION":
        return True
    old_match, new_match = _TYPE_RE.match(old), _TYPE_RE.match(new)
    if old_match is None or new_match is None:
        return False
    old_base, new_base = old_match["base"], new_match["base"]
    if old_base in ("VARCHAR", "CHAR") and new_base == "TEXT":
        return True
    if old_base == new_base == "VARCHAR":
        return new_match["size"] is None or (
            old_match["size"] is not None and int(new_match["size"]) >= int(old_match["size"])
        )
    if old_base == new_base == "NUMERIC" and old_match["size"] and new_match["size"]:
        old_scale, new_scale = int(old_match["scale"] or 0), int(new_match["scale"] or 0)
        old_digits, new_digits = int(old_match["size"]) - old_scale, int(new_match["size"]) - new_scale
        return new_scale >= old_scale and new_digits >= old_digits
    return False
