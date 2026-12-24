"""Diff two SQL schemas and plan a risk-classified migration with rollback.

:func:`diff_schemas` compares a base and a target
:class:`~repo_ready.sql_schema_model_l23_b02.Schema` and returns one
:class:`MigrationOperation` per change: table creates/drops, column
adds/drops, column type/nullability/default changes, constraint
adds/drops/rebuilds and index adds/drops/rebuilds. :func:`plan_migration`
wraps them in a :class:`MigrationPlan` and also accepts DDL strings.

Every operation carries a risk level:

- ``safe``: no data loss and no long blocking lock;
- ``lock_warning``: no data loss, but the change scans or rewrites a table,
  holds a blocking lock, or fails if existing rows violate it;
- ``destructive``: data is lost (dropped tables or columns, narrowing or
  incompatible type changes).

Operations also carry forward SQL and, when the change is lossless, the SQL
that undoes it; destructive operations have no rollback. Operations are
ordered so each step's dependencies already exist: foreign keys and other
removed constraints are dropped first, then removed indexes; tables are
created, columns added and altered, constraints and foreign keys added, then
indexes added or rebuilt; dropped tables and columns come last. Within a
phase operations are sorted by table and object name, so plans are fully
deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    Column,
    Constraint,
    Index,
    Schema,
    Table,
    parse_schema,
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

# Risk levels from least to most severe.
RISK_LEVELS = (SAFE, LOCK_WARNING, DESTRUCTIVE)

# Execution phases; operations are emitted phase by phase in this order.
_PHASES = (
    "drop_foreign_key",
    "drop_constraint",
    "drop_index",
    "create_table",
    "add_column",
    "alter_column",
    "add_constraint",
    "add_foreign_key",
    "index",
    "drop_table",
    "drop_column",
)

_SIMPLE_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_$]*\Z")
_TYPE_RE = re.compile(r"(?P<base>[A-Z][A-Z0-9 ]*?)(?:\((?P<args>[^)]*)\))?\Z")
_TYPE_RANKS = (
    {"SMALLINT": 0, "INTEGER": 1, "BIGINT": 2},
    {"REAL": 0, "DOUBLE PRECISION": 1},
)


@dataclass(frozen=True)
class MigrationOperation:
    """One schema change.

    ``name`` is the column, constraint or index affected (``None`` for whole
    tables). ``rollback`` is ``None`` when undoing the change would not be
    lossless.
    """

    kind: str
    risk: str
    table: str
    name: str | None
    forward: tuple[str, ...]
    rollback: tuple[str, ...] | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback is not None


@dataclass(frozen=True)
class MigrationPlan:
    operations: tuple[MigrationOperation, ...] = ()

    @property
    def risk(self) -> str:
        """The most severe risk of any operation (``safe`` for an empty plan)."""
        return max((op.risk for op in self.operations), key=RISK_LEVELS.index, default=SAFE)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(statement for op in self.operations for statement in op.forward)

    @property
    def is_reversible(self) -> bool:
        return all(op.reversible for op in self.operations)

    @property
    def rollback_sql(self) -> tuple[str, ...] | None:
        """Statements undoing the whole plan, or ``None`` if any operation loses data."""
        if not self.is_reversible:
            return None
        return tuple(statement for op in reversed(self.operations) for statement in op.rollback or ())


def _quote(name: str) -> str:
    return name if _SIMPLE_IDENTIFIER.match(name) else '"' + name.replace('"', '""') + '"'


def _names(names: tuple[str, ...]) -> str:
    return ", ".join(_quote(name) for name in names)


def _alter(table: str, clause: str) -> str:
    return f"ALTER TABLE {_quote(table)} {clause};"


def _column_sql(column: Column) -> str:
    sql = f"{_quote(column.name)} {column.type}"
    if not column.nullable:
        sql += " NOT NULL"
    if column.default is not None:
        sql += f" DEFAULT {column.default}"
    return sql


def _constraint_sql(constraint: Constraint) -> str:
    if constraint.kind == PRIMARY_KEY:
        body = f"PRIMARY KEY ({_names(constraint.columns)})"
    elif constraint.kind == FOREIGN_KEY:
        body = (
            f"FOREIGN KEY ({_names(constraint.columns)}) "
            f"REFERENCES {_quote(constraint.ref_table or '')} ({_names(constraint.ref_columns)})"
        )
        if constraint.on_delete:
            body += f" ON DELETE {constraint.on_delete}"
        if constraint.on_update:
            body += f" ON UPDATE {constraint.on_update}"
    elif constraint.kind == CHECK:
        body = f"CHECK ({constraint.expression})"
    else:
        body = f"UNIQUE ({_names(constraint.columns)})"
    return f"CONSTRAINT {_quote(constraint.name)} {body}"


def _add_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"ADD {_constraint_sql(constraint)}")


def _drop_constraint_sql(table: str, constraint: Constraint) -> str:
    return _alter(table, f"DROP CONSTRAINT {_quote(constraint.name)}")


def _create_index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_quote(index.name)} ON {_quote(index.table)} ({_names(index.columns)});"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {_quote(index.name)};"


def _default_clause(default: str | None) -> str:
    return "DROP DEFAULT" if default is None else f"SET DEFAULT {default}"


def _split_type(column_type: str) -> tuple[str, tuple[int, ...] | None]:
    """Split ``"NUMERIC(10,2)"`` into ``("NUMERIC", (10, 2))``; args are ``None`` if not integers."""
    match = _TYPE_RE.match(column_type)
    if match is None:
        return column_type, None
    args = match["args"]
    if args is None:
        return match["base"], ()
    parts = args.split(",")
    return match["base"], tuple(int(part) for part in parts) if all(part.isdigit() for part in parts) else None


def _is_widening(old_type: str, new_type: str) -> bool:
    """Whether every value of ``old_type`` converts losslessly to ``new_type``."""
    old_base, old_args = _split_type(old_type)
    new_base, new_args = _split_type(new_type)
    if old_args is None or new_args is None:
        return False
    for ranks in _TYPE_RANKS:
        if old_base in ranks and new_base in ranks:
            return not old_args and not new_args and ranks[old_base] < ranks[new_base]
    if old_base == "VARCHAR" and new_base == "TEXT":
        return not new_args
    if old_base != new_base or old_base not in ("VARCHAR", "NUMERIC"):
        return False
    if not new_args:
        return True
    if not old_args:
        return False
    if old_base == "VARCHAR":
        return new_args[0] >= old_args[0]
    old_precision, old_scale = (*old_args, 0)[:2]
    new_precision, new_scale = (*new_args, 0)[:2]
    return new_scale == old_scale and new_precision >= old_precision


def _create_table(table: Table) -> MigrationOperation:
    # Foreign keys are added afterwards so tables can be created in any order.
    elements = [_column_sql(column) for column in table.columns]
    elements += [_constraint_sql(c) for c in table.constraints if c.kind != FOREIGN_KEY]
    return MigrationOperation(
        kind="create_table",
        risk=SAFE,
        table=table.name,
        name=None,
        forward=(f"CREATE TABLE {_quote(table.name)} ({', '.join(elements)});",),
        rollback=(f"DROP TABLE {_quote(table.name)};",),
        reason="new table",
    )


def _drop_table(table: Table) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_table",
        risk=DESTRUCTIVE,
        table=table.name,
        name=None,
        forward=(f"DROP TABLE {_quote(table.name)};",),
        rollback=None,
        reason="dropping a table deletes its rows",
    )


def _add_constraint(table: str, constraint: Constraint, risk: str, reason: str) -> MigrationOperation:
    return MigrationOperation(
        kind="add_constraint",
        risk=risk,
        table=table,
        name=constraint.name,
        forward=(_add_constraint_sql(table, constraint),),
        rollback=(_drop_constraint_sql(table, constraint),),
        reason=reason,
    )


def _drop_constraint(table: str, constraint: Constraint, reason: str) -> MigrationOperation:
    return MigrationOperation(
        kind="drop_constraint",
        risk=SAFE,
        table=table,
        name=constraint.name,
        forward=(_drop_constraint_sql(table, constraint),),
        rollback=(_add_constraint_sql(table, constraint),),
        reason=reason,
    )


def _diff_constraints(old: Table, new: Table, phases: dict[str, list[MigrationOperation]]) -> None:
    old_constraints = {c.name: c for c in old.constraints}
    new_constraints = {c.name: c for c in new.constraints}
    for name in sorted(old_constraints.keys() | new_constraints.keys()):
        before, after = old_constraints.get(name), new_constraints.get(name)
        if before == after:
            continue
        if after is None:
            phase = "drop_foreign_key" if before.kind == FOREIGN_KEY else "drop_constraint"
            phases[phase].append(_drop_constraint(new.name, before, "constraint removed"))
            continue
        phase = "add_foreign_key" if after.kind == FOREIGN_KEY else "add_constraint"
        reason = "validating a constraint scans the table under lock and fails on violating rows"
        if before is None:
            phases[phase].append(_add_constraint(new.name, after, LOCK_WARNING, reason))
            continue
        phases[phase].append(
            MigrationOperation(
                kind="rebuild_constraint",
                risk=LOCK_WARNING,
                table=new.name,
                name=name,
                forward=(_drop_constraint_sql(new.name, before), _add_constraint_sql(new.name, after)),
                rollback=(_drop_constraint_sql(new.name, after), _add_constraint_sql(new.name, before)),
                reason=f"constraint definition changed; {reason}",
            )
        )


def _alter_column(table: str, before: Column, after: Column) -> list[MigrationOperation]:
    column = _quote(after.name)
    ops = []
    if before.type != after.type:
        widening = _is_widening(before.type, after.type)
        ops.append(
            MigrationOperation(
                kind="alter_column_type",
                risk=LOCK_WARNING if widening else DESTRUCTIVE,
                table=table,
                name=after.name,
                forward=(_alter(table, f"ALTER COLUMN {column} TYPE {after.type}"),),
                rollback=(_alter(table, f"ALTER COLUMN {column} TYPE {before.type}"),) if widening else None,
                reason=(
                    f"widening {before.type} to {after.type} rewrites the table under lock"
                    if widening
                    else f"converting {before.type} to {after.type} may truncate or reject existing values"
                ),
            )
        )
    if before.nullable != after.nullable:
        set_not_null = _alter(table, f"ALTER COLUMN {column} SET NOT NULL")
        drop_not_null = _alter(table, f"ALTER COLUMN {column} DROP NOT NULL")
        ops.append(
            MigrationOperation(
                kind="alter_column_nullability",
                risk=SAFE if after.nullable else LOCK_WARNING,
                table=table,
                name=after.name,
                forward=(drop_not_null,) if after.nullable else (set_not_null,),
                rollback=(set_not_null,) if after.nullable else (drop_not_null,),
                reason=(
                    "relaxing NOT NULL"
                    if after.nullable
                    else "SET NOT NULL scans the table under lock and fails on existing NULLs"
                ),
            )
        )
    if before.default != after.default:
        ops.append(
            MigrationOperation(
                kind="alter_column_default",
                risk=SAFE,
                table=table,
                name=after.name,
                forward=(_alter(table, f"ALTER COLUMN {column} {_default_clause(after.default)}"),),
                rollback=(_alter(table, f"ALTER COLUMN {column} {_default_clause(before.default)}"),),
                reason="column default changed",
            )
        )
    return ops


def _diff_columns(old: Table, new: Table, phases: dict[str, list[MigrationOperation]]) -> None:
    for column in new.columns:
        before = old.column(column.name)
        if before is not None:
            phases["alter_column"].extend(_alter_column(new.name, before, column))
            continue
        safe = column.nullable or column.default is not None
        phases["add_column"].append(
            MigrationOperation(
                kind="add_column",
                risk=SAFE if safe else LOCK_WARNING,
                table=new.name,
                name=column.name,
                forward=(_alter(new.name, f"ADD COLUMN {_column_sql(column)}"),),
                rollback=(_alter(new.name, f"DROP COLUMN {_quote(column.name)}"),),
                reason=(
                    "new column"
                    if safe
                    else "a NOT NULL column without a default fails or rewrites a populated table"
                ),
            )
        )
    for column in old.columns:
        if new.column(column.name) is None:
            phases["drop_column"].append(
                MigrationOperation(
                    kind="drop_column",
                    risk=DESTRUCTIVE,
                    table=new.name,
                    name=column.name,
                    forward=(_alter(new.name, f"DROP COLUMN {_quote(column.name)}"),),
                    rollback=None,
                    reason="dropping a column deletes its values",
                )
            )


def _diff_indexes(
    base: Schema, target: Schema, dropped_tables: set[str], new_tables: set[str], phases: dict[str, list[MigrationOperation]]
) -> None:
    old_indexes = {index.name: index for index in base.indexes}
    new_indexes = {index.name: index for index in target.indexes}
    lock_reason = "building an index blocks writes to the table"
    for name in sorted(old_indexes.keys() | new_indexes.keys()):
        before, after = old_indexes.get(name), new_indexes.get(name)
        if before == after:
            continue
        if after is None:
            if before.table not in dropped_tables:
                phases["drop_index"].append(
                    MigrationOperation(
                        kind="drop_index",
                        risk=LOCK_WARNING,
                        table=before.table,
                        name=name,
                        forward=(_drop_index_sql(before),),
                        rollback=(_create_index_sql(before),),
                        reason="dropping an index takes an exclusive lock and may slow queries",
                    )
                )
        elif before is None:
            new_table = after.table in new_tables
            phases["index"].append(
                MigrationOperation(
                    kind="add_index",
                    risk=SAFE if new_table else LOCK_WARNING,
                    table=after.table,
                    name=name,
                    forward=(_create_index_sql(after),),
                    rollback=(_drop_index_sql(after),),
                    reason="index on a new table" if new_table else lock_reason,
                )
            )
        else:
            phases["index"].append(
                MigrationOperation(
                    kind="rebuild_index",
                    risk=LOCK_WARNING,
                    table=after.table,
                    name=name,
                    forward=(_drop_index_sql(before), _create_index_sql(after)),
                    rollback=(_drop_index_sql(after), _create_index_sql(before)),
                    reason=f"index definition changed; {lock_reason}",
                )
            )


def diff_schemas(base: Schema, target: Schema) -> tuple[MigrationOperation, ...]:
    """Return the ordered operations that migrate ``base`` to ``target``."""
    base_tables = {table.name: table for table in base.tables}
    target_tables = {table.name: table for table in target.tables}
    phases: dict[str, list[MigrationOperation]] = {phase: [] for phase in _PHASES}
    for name in sorted(base_tables.keys() | target_tables.keys()):
        old, new = base_tables.get(name), target_tables.get(name)
        if old is None:
            phases["create_table"].append(_create_table(new))
            for constraint in new.constraints:
                if constraint.kind == FOREIGN_KEY:
                    phases["add_foreign_key"].append(
                        _add_constraint(name, constraint, SAFE, "foreign key on a new table")
                    )
        elif new is None:
            # Release outgoing foreign keys so dropped tables can go in any order.
            for constraint in old.constraints:
                if constraint.kind == FOREIGN_KEY and constraint.ref_table != name:
                    phases["drop_foreign_key"].append(
                        _drop_constraint(name, constraint, "release foreign key before dropping the table")
                    )
            phases["drop_table"].append(_drop_table(old))
        else:
            _diff_columns(old, new, phases)
            _diff_constraints(old, new, phases)
    dropped_tables = set(base_tables) - set(target_tables)
    new_tables = set(target_tables) - set(base_tables)
    _diff_indexes(base, target, dropped_tables, new_tables, phases)
    return tuple(op for phase in _PHASES for op in phases[phase])


def plan_migration(base: Schema | str, target: Schema | str) -> MigrationPlan:
    """Plan the migration from ``base`` to ``target``, each a schema or DDL string.

    Raises :class:`~repo_ready.sql_schema_model_l23_b02.SchemaValidationError`
    when either DDL string is invalid.
    """
    if isinstance(base, str):
        base = parse_schema(base)
    if isinstance(target, str):
        target = parse_schema(target)
    return MigrationPlan(diff_schemas(base, target))
