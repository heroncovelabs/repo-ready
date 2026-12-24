"""Deterministic SQL schema diff engine and safe migration / rollback planner.

Pure standard library.  Works on the normalized model of
:mod:`repo_ready.sql_schema_model_l23_a02`; DDL strings are parsed (and
validated, failing closed with
:class:`~repo_ready.sql_schema_model_l23_a02.SchemaValidationError`) first.

:func:`diff_schemas` compares a *base* and a *target* schema and returns a
:class:`SchemaDiff` listing table adds/drops, column adds/drops/type,
nullability and default changes, index adds/drops/rebuilds and constraint
adds/drops/rebuilds, every list sorted by name.

:func:`plan_migration` turns that diff into a :class:`MigrationPlan`: an
ordered tuple of :class:`MigrationOperation` objects, each classified with a
risk level (:data:`RISK_LEVELS`):

``safe``
    Metadata-only or additive change that cannot lose data: creating a table,
    adding a nullable column or a column with a default, dropping
    ``NOT NULL``, changing a default, dropping an index or a constraint.
``lock_warning``
    No data is lost, but the statement takes a heavy lock, rewrites or scans
    the table, or fails on existing rows: adding a ``NOT NULL`` column without a
    default, ``SET NOT NULL``, widening a column type, (re)building an index,
    adding a constraint to an existing table.
``destructive``
    Data is lost: dropping a table, dropping a column, narrowing or otherwise
    converting a column type.

Each operation carries its forward SQL and, when the change is lossless, the
rollback SQL that undoes it.  Destructive operations have no rollback
(``reversible`` is false).  Forward steps are emitted in a fixed phase order
so every statement's prerequisites already exist:

1. drop constraints (foreign keys first), 2. drop indexes, 3. create tables
(without foreign keys), 4. add columns, 5. alter columns, 6. create/rebuild
indexes, 7. add constraints (foreign keys last), 8. drop columns, 9. drop
tables (referencing tables before the tables they reference).

:attr:`MigrationPlan.rollback_sql` is the reversible operations' rollback
statements in reverse forward order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from repo_ready.sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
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
)

__all__ = [
    "SAFE",
    "LOCK_WARNING",
    "DESTRUCTIVE",
    "RISK_LEVELS",
    "OPERATION_KINDS",
    "ColumnChange",
    "MigrationOperation",
    "MigrationPlan",
    "SchemaDiff",
    "diff_schemas",
    "is_widening",
    "plan_migration",
]

SAFE = "safe"
LOCK_WARNING = "lock_warning"
DESTRUCTIVE = "destructive"
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)
_RISK_RANK = {level: rank for rank, level in enumerate(RISK_LEVELS)}

OPERATION_KINDS = (
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column_type",
    "alter_column_nullability",
    "alter_column_default",
    "create_index",
    "rebuild_index",
    "add_constraint",
    "rebuild_constraint",
    "drop_column",
    "drop_table",
)

SchemaInput = Union[Schema, str]


# --------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnChange:
    table: str
    name: str
    before: Column
    after: Column

    @property
    def type_changed(self) -> bool:
        return self.before.type != self.after.type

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

    @property
    def type_changes(self) -> tuple[ColumnChange, ...]:
        return tuple(change for change in self.changed_columns if change.type_changed)

    def to_dict(self) -> dict:
        return {
            "added_tables": [t.name for t in self.added_tables],
            "dropped_tables": [t.name for t in self.dropped_tables],
            "added_columns": [f"{t}.{c.name}" for t, c in self.added_columns],
            "dropped_columns": [f"{t}.{c.name}" for t, c in self.dropped_columns],
            "changed_columns": [
                {
                    "column": f"{c.table}.{c.name}",
                    "type": [c.before.type, c.after.type] if c.type_changed else None,
                    "nullable": [c.before.nullable, c.after.nullable] if c.nullability_changed else None,
                    "default": [c.before.default, c.after.default] if c.default_changed else None,
                }
                for c in self.changed_columns
            ],
            "added_indexes": [i.name for i in self.added_indexes],
            "dropped_indexes": [i.name for i in self.dropped_indexes],
            "changed_indexes": [after.name for _, after in self.changed_indexes],
            "added_constraints": [c.name for _, c in self.added_constraints],
            "dropped_constraints": [c.name for _, c in self.dropped_constraints],
            "changed_constraints": [after.name for _, _, after in self.changed_constraints],
        }


def _as_schema(value: SchemaInput) -> Schema:
    if isinstance(value, Schema):
        return value
    if isinstance(value, str):
        return parse_schema(value)
    raise TypeError("schema must be a Schema or a DDL string")


def diff_schemas(base: SchemaInput, target: SchemaInput) -> SchemaDiff:
    """Structural difference between two schemas; deterministic for equal inputs."""
    base_schema, target_schema = _as_schema(base), _as_schema(target)
    base_names, target_names = set(base_schema.table_names), set(target_schema.table_names)

    added_tables = tuple(target_schema.table(n) for n in sorted(target_names - base_names))
    dropped_tables = tuple(base_schema.table(n) for n in sorted(base_names - target_names))
    added_columns: list[tuple[str, Column]] = []
    dropped_columns: list[tuple[str, Column]] = []
    changed_columns: list[ColumnChange] = []
    added_constraints: list[tuple[str, Constraint]] = []
    dropped_constraints: list[tuple[str, Constraint]] = []
    changed_constraints: list[tuple[str, Constraint, Constraint]] = []

    for name in sorted(base_names & target_names):
        before, after = base_schema.table(name), target_schema.table(name)
        assert before is not None and after is not None
        before_cols = {c.name: c for c in before.columns}
        after_cols = {c.name: c for c in after.columns}
        for column in after.columns:  # keep declaration order for adds
            if column.name not in before_cols:
                added_columns.append((name, column))
        for column_name in sorted(before_cols):
            if column_name not in after_cols:
                dropped_columns.append((name, before_cols[column_name]))
            elif before_cols[column_name] != after_cols[column_name]:
                changed_columns.append(ColumnChange(name, column_name, before_cols[column_name], after_cols[column_name]))
        before_cons = {c.name: c for c in before.constraints}
        after_cons = {c.name: c for c in after.constraints}
        for cname in sorted(after_cons):
            if cname not in before_cons:
                added_constraints.append((name, after_cons[cname]))
            elif before_cons[cname] != after_cons[cname]:
                changed_constraints.append((name, before_cons[cname], after_cons[cname]))
        for cname in sorted(before_cons):
            if cname not in after_cons:
                dropped_constraints.append((name, before_cons[cname]))

    # Foreign keys of new tables are added as separate constraint operations.
    for table in added_tables:
        assert table is not None
        for fk in table.foreign_keys:
            added_constraints.append((table.name, fk))

    base_idx = {i.name: i for i in base_schema.indexes}
    target_idx = {i.name: i for i in target_schema.indexes}
    added_indexes = tuple(target_idx[n] for n in sorted(target_idx) if n not in base_idx)
    dropped_indexes = tuple(
        base_idx[n] for n in sorted(base_idx) if n not in target_idx and base_idx[n].table in target_names
    )
    changed_indexes = tuple(
        (base_idx[n], target_idx[n])
        for n in sorted(base_idx)
        if n in target_idx and base_idx[n].definition() != target_idx[n].definition()
    )
    return SchemaDiff(
        added_tables=added_tables,  # type: ignore[arg-type]
        dropped_tables=dropped_tables,  # type: ignore[arg-type]
        added_columns=tuple(sorted(added_columns, key=lambda item: item[0])),
        dropped_columns=tuple(dropped_columns),
        changed_columns=tuple(changed_columns),
        added_indexes=added_indexes,
        dropped_indexes=dropped_indexes,
        changed_indexes=changed_indexes,
        added_constraints=tuple(sorted(added_constraints, key=lambda item: (item[0], item[1].name))),
        dropped_constraints=tuple(dropped_constraints),
        changed_constraints=tuple(changed_constraints),
    )


# --------------------------------------------------------------------------
# Type widening
# --------------------------------------------------------------------------

_INTEGER_RANK = {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2}
_FLOAT_RANK = {"REAL": 0, "DOUBLE PRECISION": 1}
_TEXT_TYPES = ("VARCHAR", "TEXT")
_TYPE_RE = re.compile(r"^([A-Z][A-Z ]*?)(?:\((\d+)(?:,(\d+))?\))?$")


def _split_type(type_name: str) -> tuple[str, tuple[int, ...]] | None:
    match = _TYPE_RE.match(type_name)
    if not match:
        return None
    params = tuple(int(group) for group in match.groups()[1:] if group is not None)
    return match.group(1), params


def is_widening(before: str, after: str) -> bool:
    """True when every value of type ``before`` is representable unchanged in type ``after``."""
    if before == after:
        return True
    left, right = _split_type(before), _split_type(after)
    if left is None or right is None:
        return False
    (lbase, lparams), (rbase, rparams) = left, right
    if lbase in _INTEGER_RANK and rbase in _INTEGER_RANK:
        return _INTEGER_RANK[lbase] <= _INTEGER_RANK[rbase]
    if lbase in _INTEGER_RANK and rbase == "NUMERIC":
        if not rparams:
            return True
        digits = {"SMALLINT": 5, "INTEGER": 10, "BIGINT": 19}[lbase]
        scale = rparams[1] if len(rparams) > 1 else 0
        return rparams[0] - scale >= digits
    if lbase in _FLOAT_RANK and rbase in _FLOAT_RANK:
        return _FLOAT_RANK[lbase] <= _FLOAT_RANK[rbase]
    if lbase in ("VARCHAR", "CHAR") and rbase == "TEXT":
        return lbase == "VARCHAR"
    if lbase == "VARCHAR" and rbase == "VARCHAR":
        if not rparams:
            return True
        if not lparams:
            return False
        return rparams[0] >= lparams[0]
    if lbase == "NUMERIC" and rbase == "NUMERIC":
        if not rparams:
            return True
        if not lparams:
            return False
        lp, ls = lparams[0], (lparams[1] if len(lparams) > 1 else 0)
        rp, rs = rparams[0], (rparams[1] if len(rparams) > 1 else 0)
        return rs >= ls and (rp - rs) >= (lp - ls)
    return False


# --------------------------------------------------------------------------
# Plan
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MigrationOperation:
    kind: str
    table: str
    name: str
    risk: str
    forward_sql: tuple[str, ...]
    rollback_sql: tuple[str, ...]
    reason: str

    @property
    def reversible(self) -> bool:
        return bool(self.rollback_sql)

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "table": self.table,
            "name": self.name,
            "risk": self.risk,
            "reversible": self.reversible,
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...]

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(stmt for op in self.operations for stmt in op.forward_sql)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        return tuple(stmt for op in reversed(self.operations) for stmt in op.rollback_sql)

    @property
    def irreversible_operations(self) -> tuple[MigrationOperation, ...]:
        return tuple(op for op in self.operations if not op.reversible)

    @property
    def fully_reversible(self) -> bool:
        return not self.irreversible_operations

    @property
    def max_risk(self) -> str | None:
        if not self.operations:
            return None
        return max((op.risk for op in self.operations), key=_RISK_RANK.__getitem__)

    @property
    def has_destructive(self) -> bool:
        return any(op.risk == DESTRUCTIVE for op in self.operations)

    @property
    def risk_counts(self) -> dict[str, int]:
        counts = {level: 0 for level in RISK_LEVELS}
        for op in self.operations:
            counts[op.risk] += 1
        return counts

    def operations_by_risk(self, risk: str) -> tuple[MigrationOperation, ...]:
        if risk not in RISK_LEVELS:
            raise ValueError(f"unknown risk level: {risk!r}")
        return tuple(op for op in self.operations if op.risk == risk)

    def forward_script(self) -> str:
        return "\n".join(self.forward_sql) + ("\n" if self.operations else "")

    def rollback_script(self) -> str:
        statements = self.rollback_sql
        return "\n".join(statements) + ("\n" if statements else "")

    def to_dict(self) -> dict:
        return {
            "operations": [op.to_dict() for op in self.operations],
            "forward_sql": list(self.forward_sql),
            "rollback_sql": list(self.rollback_sql),
            "max_risk": self.max_risk,
            "risk_counts": self.risk_counts,
            "fully_reversible": self.fully_reversible,
            "irreversible": [f"{op.kind}:{op.table}.{op.name}" for op in self.irreversible_operations],
        }


def _q(name: str) -> str:
    return ".".join(quote_identifier(part) for part in name.split("."))


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {_q(table)} {clause};"


def _drop_index(index: Index) -> str:
    return f"DROP INDEX {_q(index.name)};"


def _add_constraint(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {render_constraint(constraint)}")


def _drop_constraint(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {quote_identifier(constraint.name)}")


def _set_type(table: str, column: str, type_name: str) -> str:
    return _alter(table, f"ALTER COLUMN {quote_identifier(column)} TYPE {type_name}")


def _set_nullability(table: str, column: str, nullable: bool) -> str:
    verb = "DROP" if nullable else "SET"
    return _alter(table, f"ALTER COLUMN {quote_identifier(column)} {verb} NOT NULL")


def _set_default(table: str, column: str, default: str | None) -> str:
    clause = "DROP DEFAULT" if default is None else f"SET DEFAULT {default}"
    return _alter(table, f"ALTER COLUMN {quote_identifier(column)} {clause}")


def _drop_table_order(tables: tuple[Table, ...]) -> list[Table]:
    """Referencing tables before the tables they reference; ties and cycles by name."""
    names = {t.name for t in tables}
    referenced_by: dict[str, set[str]] = {t.name: set() for t in tables}
    for table in tables:
        for fk in table.foreign_keys:
            if fk.ref_table in names and fk.ref_table != table.name:
                referenced_by[fk.ref_table].add(table.name)  # type: ignore[index]
    by_name = {t.name: t for t in tables}
    ordered: list[Table] = []
    remaining = set(names)
    while remaining:
        ready = sorted(n for n in remaining if not (referenced_by[n] & remaining))
        if not ready:  # cycle: DROP TABLE ... CASCADE is not used, fall back to name order
            ready = [min(remaining)]
        for name in ready:
            ordered.append(by_name[name])
            remaining.discard(name)
    return ordered


def plan_migration(base: SchemaInput, target: SchemaInput) -> MigrationPlan:
    """Plan an ordered, risk-classified migration from ``base`` to ``target``."""
    base_schema, target_schema = _as_schema(base), _as_schema(target)
    diff = diff_schemas(base_schema, target_schema)
    added_table_names = {t.name for t in diff.added_tables}
    phases: dict[int, list[MigrationOperation]] = {phase: [] for phase in range(1, 10)}

    def emit(phase: int, op: MigrationOperation) -> None:
        phases[phase].append(op)

    # 1. drop constraints (foreign keys first so referenced keys can go afterwards)
    drops = sorted(diff.dropped_constraints, key=lambda item: (item[1].kind != FOREIGN_KEY, item[0], item[1].name))
    for table, constraint in drops:
        emit(
            1,
            MigrationOperation(
                "drop_constraint",
                table,
                constraint.name,
                SAFE,
                (_drop_constraint(table, constraint),),
                (_add_constraint(table, constraint),),
                f"drop {constraint.kind} constraint; recreated losslessly on rollback",
            ),
        )
    # 2. drop indexes
    for index in diff.dropped_indexes:
        emit(
            2,
            MigrationOperation(
                "drop_index",
                index.table,
                index.name,
                SAFE,
                (_drop_index(index),),
                (render_create_index(index),),
                "drop index; rebuilt on rollback",
            ),
        )
    # 3. create tables (foreign keys follow in phase 7)
    for table in diff.added_tables:
        emit(
            3,
            MigrationOperation(
                "create_table",
                table.name,
                table.name,
                SAFE,
                (render_create_table(table, include_foreign_keys=False),),
                (f"DROP TABLE {_q(table.name)};",),
                "new table",
            ),
        )
    # 4. add columns
    for table, column in diff.added_columns:
        if column.nullable or column.default is not None:
            risk, reason = SAFE, "additive column (nullable or defaulted)"
        else:
            risk, reason = LOCK_WARNING, "NOT NULL column without DEFAULT fails on non-empty tables; backfill first"
        emit(
            4,
            MigrationOperation(
                "add_column",
                table,
                column.name,
                risk,
                (_alter(table, f"ADD COLUMN {render_column(column)}"),),
                (_alter(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                reason,
            ),
        )
    # 5. alter columns
    for change in diff.changed_columns:
        table, column, before, after = change.table, change.name, change.before, change.after
        if change.type_changed:
            if is_widening(before.type, after.type):
                op = MigrationOperation(
                    "alter_column_type",
                    table,
                    column,
                    LOCK_WARNING,
                    (_set_type(table, column, after.type),),
                    (_set_type(table, column, before.type),),
                    f"widening {before.type} -> {after.type} may rewrite the table under an exclusive lock",
                )
            else:
                op = MigrationOperation(
                    "alter_column_type",
                    table,
                    column,
                    DESTRUCTIVE,
                    (_set_type(table, column, after.type),),
                    (),
                    f"narrowing or converting {before.type} -> {after.type} can truncate or reject data",
                )
            emit(5, op)
        if change.nullability_changed:
            if after.nullable:
                risk, reason = SAFE, "relax NOT NULL"
            else:
                risk, reason = LOCK_WARNING, "SET NOT NULL scans the table and fails if NULLs exist"
            emit(
                5,
                MigrationOperation(
                    "alter_column_nullability",
                    table,
                    column,
                    risk,
                    (_set_nullability(table, column, after.nullable),),
                    (_set_nullability(table, column, before.nullable),),
                    reason,
                ),
            )
        if change.default_changed:
            emit(
                5,
                MigrationOperation(
                    "alter_column_default",
                    table,
                    column,
                    SAFE,
                    (_set_default(table, column, after.default),),
                    (_set_default(table, column, before.default),),
                    "default change affects new rows only",
                ),
            )
    # 6. create / rebuild indexes
    index_ops = [("create", None, index) for index in diff.added_indexes]
    index_ops += [("rebuild", before, after) for before, after in diff.changed_indexes]
    for action, before, index in sorted(index_ops, key=lambda item: item[2].name):
        new_table = index.table in added_table_names
        risk = SAFE if new_table and action == "create" else LOCK_WARNING
        if action == "create":
            emit(
                6,
                MigrationOperation(
                    "create_index",
                    index.table,
                    index.name,
                    risk,
                    (render_create_index(index),),
                    (_drop_index(index),),
                    "index on new table" if new_table else "index build blocks writes on the table",
                ),
            )
        else:
            assert before is not None
            emit(
                6,
                MigrationOperation(
                    "rebuild_index",
                    index.table,
                    index.name,
                    LOCK_WARNING,
                    (_drop_index(before), render_create_index(index)),
                    (_drop_index(index), render_create_index(before)),
                    "index definition changed; drop and rebuild blocks writes",
                ),
            )
    # 7. add constraints (non-foreign keys first, foreign keys last)
    adds = [(t, None, c) for t, c in diff.added_constraints]
    adds += [(t, before, after) for t, before, after in diff.changed_constraints]
    for table, before, constraint in sorted(adds, key=lambda item: (item[2].kind == FOREIGN_KEY, item[0], item[2].name)):
        on_new_table = table in added_table_names
        if before is None:
            emit(
                7,
                MigrationOperation(
                    "add_constraint",
                    table,
                    constraint.name,
                    SAFE if on_new_table else LOCK_WARNING,
                    (_add_constraint(table, constraint),),
                    (_drop_constraint(table, constraint),),
                    "constraint on new table" if on_new_table else "validating the constraint scans the table under lock",
                ),
            )
        else:
            emit(
                7,
                MigrationOperation(
                    "rebuild_constraint",
                    table,
                    constraint.name,
                    LOCK_WARNING,
                    (_drop_constraint(table, before), _add_constraint(table, constraint)),
                    (_drop_constraint(table, constraint), _add_constraint(table, before)),
                    "constraint definition changed; revalidation scans the table under lock",
                ),
            )
    # 8. drop columns
    for table, column in diff.dropped_columns:
        emit(
            8,
            MigrationOperation(
                "drop_column",
                table,
                column.name,
                DESTRUCTIVE,
                (_alter(table, f"DROP COLUMN {quote_identifier(column.name)}"),),
                (),
                "column data is permanently lost",
            ),
        )
    # 9. drop tables
    for table in _drop_table_order(diff.dropped_tables):
        emit(
            9,
            MigrationOperation(
                "drop_table",
                table.name,
                table.name,
                DESTRUCTIVE,
                (f"DROP TABLE {_q(table.name)};",),
                (),
                "table data is permanently lost",
            ),
        )

    operations = tuple(op for phase in range(1, 10) for op in phases[phase])
    return MigrationPlan(operations=operations)

