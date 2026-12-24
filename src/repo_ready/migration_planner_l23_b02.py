"""Deterministic schema diffs and risk-classified migration plans.

:func:`plan_migration` compares a base and a target :class:`Schema` (or DDL
text, parsed with :func:`parse_schema`) and returns a :class:`MigrationPlan`.
It detects table adds/drops, column adds/drops, type/nullability/default
changes, index changes and constraint changes.  An index or constraint whose
definition changed under the same name is rebuilt: dropped early in the plan
and re-created late, once every column it needs exists.

Operations are emitted in dependency-safe phases, sorted by name within each
phase, so the same inputs always yield the same plan:

1. drop foreign keys of surviving tables;
2. drop tables (referencing tables before the tables they reference);
3. drop other constraints and indexes of surviving tables;
4. drop columns;
5. add columns;
6. alter columns;
7. add primary/unique keys and create indexes on surviving tables;
8. create tables (referenced tables first) and their indexes;
9. add foreign keys to surviving tables.

Every operation has a risk level:

* ``safe`` - metadata-only, no data at risk and no long locks;
* ``lock_warning`` - no data loss, but the table may be rewritten or scanned
  under a lock that blocks writes (index builds, type widening, new keys,
  ``SET NOT NULL``);
* ``destructive`` - data is or may be lost (dropped tables or columns,
  narrowing or incompatible type changes).

Rollback SQL is attached only where the forward step is lossless;
destructive operations have ``rollback_sql = None`` and make
:meth:`MigrationPlan.rollback_sql` raise :class:`IrreversibleMigrationError`.
Emitted SQL is PostgreSQL-flavoured.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
    quote_identifier,
)

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
_RISK_RANK = {SAFE: 0, LOCK_WARNING: 1, DESTRUCTIVE: 2}

_TYPE_RE = re.compile(r"(?P<base>[A-Z][A-Z0-9 ]*?)(?:\((?P<args>\d+(?:,\d+)*)\))?")
_INTEGER_RANK = {"SMALLINT": 1, "INTEGER": 2, "BIGINT": 3}
_FLOAT_RANK = {"REAL": 1, "DOUBLE PRECISION": 2}


class IrreversibleMigrationError(RuntimeError):
    """Raised when rollback SQL is requested for a plan with lossy steps."""

    def __init__(self, operations: tuple[Operation, ...]) -> None:
        names = ", ".join(f"{operation.kind} {operation.target}" for operation in operations)
        super().__init__(f"migration cannot be rolled back losslessly: {names}")
        self.operations = operations


@dataclass(frozen=True)
class Operation:
    """One migration step.

    ``target`` names the affected object (``table`` or ``table.column`` for
    table and column operations, the index or constraint name otherwise).
    """

    kind: str
    table: str
    target: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    detail: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[Operation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(operation.forward_sql for operation in self.operations)

    @property
    def max_risk(self) -> str:
        return max((operation.risk for operation in self.operations), key=_RISK_RANK.__getitem__, default=SAFE)

    @property
    def irreversible_operations(self) -> tuple[Operation, ...]:
        return tuple(operation for operation in self.operations if not operation.reversible)

    @property
    def is_reversible(self) -> bool:
        return not self.irreversible_operations

    def rollback_sql(self) -> tuple[str, ...]:
        """Return rollback statements in reverse order of the forward steps."""
        blockers = self.irreversible_operations
        if blockers:
            raise IrreversibleMigrationError(blockers)
        return tuple(operation.rollback_sql or "" for operation in reversed(self.operations))


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Diff ``base`` against ``target`` and return the ordered migration plan."""
    base_schema = parse_schema(base) if isinstance(base, str) else base
    target_schema = parse_schema(target) if isinstance(target, str) else target
    base_tables = {table.name: table for table in base_schema.tables}
    target_tables = {table.name: table for table in target_schema.tables}
    dropped = base_tables.keys() - target_tables.keys()
    added = target_tables.keys() - base_tables.keys()
    kept = sorted(base_tables.keys() & target_tables.keys())

    dropped_constraints: list[tuple[Table, Constraint, bool]] = []
    added_constraints: list[tuple[Table, Constraint, bool]] = []
    drop_columns: list[Operation] = []
    add_columns: list[Operation] = []
    alter_columns: list[Operation] = []
    for name in kept:
        old, new = base_tables[name], target_tables[name]
        old_constraints = {constraint.name: constraint for constraint in old.constraints}
        new_constraints = {constraint.name: constraint for constraint in new.constraints}
        for constraint_name in sorted(old_constraints):
            if new_constraints.get(constraint_name) != old_constraints[constraint_name]:
                rebuild = constraint_name in new_constraints
                dropped_constraints.append((old, old_constraints[constraint_name], rebuild))
        for constraint_name in sorted(new_constraints):
            if old_constraints.get(constraint_name) != new_constraints[constraint_name]:
                rebuild = constraint_name in old_constraints
                added_constraints.append((new, new_constraints[constraint_name], rebuild))

        new_column_names = {column.name for column in new.columns}
        for column in sorted(old.columns, key=lambda column: column.name):
            if column.name not in new_column_names:
                drop_columns.append(_drop_column(name, column))
        for column in new.columns:
            old_column = old.column(column.name)
            if old_column is None:
                add_columns.append(_add_column(name, column))
            else:
                alter_columns.extend(_alter_column(name, old_column, column))

    base_indexes = {index.name: index for index in base_schema.indexes}
    target_indexes = {index.name: index for index in target_schema.indexes}
    drop_indexes = [
        _drop_index(index, rebuild=name in target_indexes)
        for name, index in sorted(base_indexes.items())
        if index.table not in dropped and target_indexes.get(name) != index
    ]
    changed_indexes = [
        (index, name in base_indexes)
        for name, index in sorted(target_indexes.items())
        if base_indexes.get(name) != index
    ]

    def is_foreign_key(entry: tuple[Table, Constraint, bool]) -> bool:
        return entry[1].kind == FOREIGN_KEY

    operations = [
        *(_drop_constraint(*entry) for entry in dropped_constraints if is_foreign_key(entry)),
        *(_drop_table(base_tables[name]) for name in _drop_order(base_tables, dropped)),
        *(_drop_constraint(*entry) for entry in dropped_constraints if not is_foreign_key(entry)),
        *drop_indexes,
        *drop_columns,
        *add_columns,
        *alter_columns,
        *(_add_constraint(*entry) for entry in added_constraints if not is_foreign_key(entry)),
        *(_create_index(index, rebuild) for index, rebuild in changed_indexes if index.table not in added),
        *(_create_table(target_tables[name]) for name in _create_order(target_tables, added)),
        *(_create_index(index, rebuild, new_table=True) for index, rebuild in changed_indexes if index.table in added),
        *(_add_constraint(*entry) for entry in added_constraints if is_foreign_key(entry)),
    ]
    return MigrationPlan(tuple(operations))


def _references(table: Table, candidates: set[str]) -> set[str]:
    return {
        constraint.ref_table
        for constraint in table.constraints
        if constraint.kind == FOREIGN_KEY and constraint.ref_table in candidates and constraint.ref_table != table.name
    }


def _topological(names: set[str], dependencies: Callable[[str], set[str]]) -> list[str]:
    """Order ``names`` so each follows its dependencies; ties break by name."""
    ordered: list[str] = []
    remaining = sorted(names)
    while remaining:
        ready = next((name for name in remaining if dependencies(name) <= set(ordered)), None)
        if ready is None:
            raise SchemaValidationError(
                "foreign_key_cycle", f"foreign keys form a cycle between tables {', '.join(remaining)}"
            )
        ordered.append(ready)
        remaining.remove(ready)
    return ordered


def _create_order(tables: dict[str, Table], added: set[str]) -> list[str]:
    return _topological(added, lambda name: _references(tables[name], added))


def _drop_order(tables: dict[str, Table], dropped: set[str]) -> list[str]:
    def referenced_by(name: str) -> set[str]:
        return {other for other in dropped if name in _references(tables[other], dropped)}

    return _topological(dropped, referenced_by)


def _alter_table(table: str, action: str) -> str:
    return f"ALTER TABLE {quote_identifier(table)} {action};"


def _create_table(table: Table) -> Operation:
    return Operation(
        "create_table",
        table.name,
        table.name,
        SAFE,
        table.to_sql(),
        f"DROP TABLE {quote_identifier(table.name)};",
        "new table",
    )


def _drop_table(table: Table) -> Operation:
    return Operation(
        "drop_table",
        table.name,
        table.name,
        DESTRUCTIVE,
        f"DROP TABLE {quote_identifier(table.name)};",
        None,
        "drops the table and all of its rows",
    )


def _add_column(table: str, column: Column) -> Operation:
    if column.nullable and column.default is None:
        risk, detail = SAFE, "new nullable column"
    else:
        risk, detail = LOCK_WARNING, "new NOT NULL or defaulted column may rewrite or validate the table"
    return Operation(
        "add_column",
        table,
        f"{table}.{column.name}",
        risk,
        _alter_table(table, f"ADD COLUMN {column.to_sql()}"),
        _alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),
        detail,
    )


def _drop_column(table: str, column: Column) -> Operation:
    return Operation(
        "drop_column",
        table,
        f"{table}.{column.name}",
        DESTRUCTIVE,
        _alter_table(table, f"DROP COLUMN {quote_identifier(column.name)}"),
        None,
        "drops the column and its data",
    )


def _alter_column(table: str, old: Column, new: Column) -> list[Operation]:
    target = f"{table}.{new.name}"
    column = f"ALTER COLUMN {quote_identifier(new.name)}"
    operations: list[Operation] = []
    if old.data_type != new.data_type:
        forward = _alter_table(table, f"{column} TYPE {new.data_type}")
        if _is_widening(old.data_type, new.data_type):
            operation = Operation(
                "alter_column_type",
                table,
                target,
                LOCK_WARNING,
                forward,
                _alter_table(table, f"{column} TYPE {old.data_type}"),
                f"widens {old.data_type} to {new.data_type}; may rewrite the table",
            )
        else:
            operation = Operation(
                "alter_column_type",
                table,
                target,
                DESTRUCTIVE,
                forward,
                None,
                f"converting {old.data_type} to {new.data_type} may lose or reject data",
            )
        operations.append(operation)
    if old.nullable != new.nullable:
        if new.nullable:
            operation = Operation(
                "drop_not_null",
                table,
                target,
                SAFE,
                _alter_table(table, f"{column} DROP NOT NULL"),
                _alter_table(table, f"{column} SET NOT NULL"),
                "column becomes nullable",
            )
        else:
            operation = Operation(
                "set_not_null",
                table,
                target,
                LOCK_WARNING,
                _alter_table(table, f"{column} SET NOT NULL"),
                _alter_table(table, f"{column} DROP NOT NULL"),
                "scans the table under lock and fails if NULLs exist",
            )
        operations.append(operation)
    if old.default != new.default:
        operations.append(
            Operation(
                "alter_column_default",
                table,
                target,
                SAFE,
                _alter_table(table, _default_action(column, new.default)),
                _alter_table(table, _default_action(column, old.default)),
                f"default changes from {old.default} to {new.default}",
            )
        )
    return operations


def _default_action(column: str, default: str | None) -> str:
    return f"{column} DROP DEFAULT" if default is None else f"{column} SET DEFAULT {default}"


def _split_type(data_type: str) -> tuple[str, tuple[int, ...]]:
    match = _TYPE_RE.fullmatch(data_type)
    if match is None:
        return data_type, ()
    arguments = match.group("args")
    return match.group("base"), tuple(int(value) for value in arguments.split(",")) if arguments else ()


def _is_widening(old: str, new: str) -> bool:
    """Return whether every ``old`` value converts to ``new`` without loss."""
    old_base, old_args = _split_type(old)
    new_base, new_args = _split_type(new)
    for ranks in (_INTEGER_RANK, _FLOAT_RANK):
        if old_base in ranks and new_base in ranks:
            return ranks[new_base] > ranks[old_base]
    if old_base == "VARCHAR" and new_base in ("VARCHAR", "TEXT"):
        if not new_args:
            return True
        return bool(old_args) and new_args[0] >= old_args[0]
    if old_base == new_base == "NUMERIC":
        if not new_args:
            return True
        if not old_args:
            return False
        old_precision, old_scale = (old_args + (0,))[:2]
        new_precision, new_scale = (new_args + (0,))[:2]
        return new_scale >= old_scale and new_precision - new_scale >= old_precision - old_scale
    return False


def _create_index(index: Index, rebuild: bool, new_table: bool = False) -> Operation:
    if new_table:
        risk, detail = SAFE, "index on a newly created table"
    elif rebuild:
        risk, detail = LOCK_WARNING, "rebuilds the index with its new definition; blocks writes while building"
    else:
        risk, detail = LOCK_WARNING, "builds a new index; blocks writes while building"
    return Operation(
        "create_index",
        index.table,
        index.name,
        risk,
        index.to_sql(),
        f"DROP INDEX {quote_identifier(index.name)};",
        detail,
    )


def _drop_index(index: Index, rebuild: bool) -> Operation:
    detail = "drops the old definition before rebuilding the index" if rebuild else "index is no longer defined"
    return Operation(
        "drop_index",
        index.table,
        index.name,
        SAFE,
        f"DROP INDEX {quote_identifier(index.name)};",
        index.to_sql(),
        detail,
    )


def _add_constraint(table: Table, constraint: Constraint, rebuild: bool) -> Operation:
    detail = "re-creates the constraint with its new definition" if rebuild else "new constraint"
    return Operation(
        "add_constraint",
        table.name,
        constraint.name,
        LOCK_WARNING,
        _alter_table(table.name, f"ADD {constraint.to_sql()}"),
        _alter_table(table.name, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),
        f"{detail}; validates existing rows under lock",
    )


def _drop_constraint(table: Table, constraint: Constraint, rebuild: bool) -> Operation:
    detail = "drops the old definition before re-creating it" if rebuild else "constraint is no longer defined"
    return Operation(
        "drop_constraint",
        table.name,
        constraint.name,
        SAFE,
        _alter_table(table.name, f"DROP CONSTRAINT {quote_identifier(constraint.name)}"),
        _alter_table(table.name, f"ADD {constraint.to_sql()}"),
        detail,
    )
