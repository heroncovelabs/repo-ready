"""Deterministic schema diff and safe migration/rollback planner.

``diff_schemas`` compares two :class:`~repo_ready.sql_schema_model_l23_a02.Schema`
values and reports table adds and drops, column adds, drops and type changes,
and index adds, drops and definition changes (an index whose columns or
uniqueness changed is reported as ``changed``).

``plan_migration`` turns a diff into ordered forward SQL steps.  Every step is
classified by risk:

- ``safe``: additive and non-blocking (create table, add nullable column, drop
  index);
- ``lock_warning``: additive but may block writes or fail on existing data
  (create index, add NOT NULL column without default);
- ``destructive``: may lose data (drop table, drop column, change column type).

Each step also carries rollback SQL when the rollback is lossless (dropping what
was added, recreating a dropped index).  A dropped table or column cannot be
restored without its data, so its rollback is ``None`` and the plan is marked
not fully reversible.  Inputs are validated first: duplicate table or column
names and foreign keys pointing at unknown tables or columns raise
:class:`~repo_ready.sql_schema_model_l23_a02.SchemaValidationError`.
"""

from __future__ import annotations

from dataclasses import dataclass

from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    ForeignKey,
    Index,
    Schema,
    SchemaValidationError,
    Table,
)

__all__ = [
    "IndexChange",
    "ColumnChange",
    "MigrationStep",
    "MigrationPlan",
    "SchemaDiff",
    "TableDiff",
    "diff_schemas",
    "plan_migration",
    "validate_schema",
]

RISK_SAFE = "safe"
RISK_LOCK_WARNING = "lock_warning"
RISK_DESTRUCTIVE = "destructive"
RISK_LEVELS = (RISK_SAFE, RISK_LOCK_WARNING, RISK_DESTRUCTIVE)
_RISK_ORDER = {level: rank for rank, level in enumerate(RISK_LEVELS)}


@dataclass(frozen=True)
class ColumnChange:
    """A column added to, dropped from, or retyped in an existing table.

    ``before`` and ``after`` hold the base and target column (``None`` when absent).
    """

    table: str
    kind: str  # "added", "dropped" or "type_changed"
    before: Column | None
    after: Column | None


@dataclass(frozen=True)
class IndexChange:
    """An index added, dropped, or redefined (``changed`` keeps both definitions)."""

    table: str
    name: str
    kind: str  # "added", "dropped" or "changed"
    before: Index | None
    after: Index | None


@dataclass(frozen=True)
class TableDiff:
    """All differences for one table that exists in both schemas, or one added/dropped table."""

    name: str
    columns: tuple[ColumnChange, ...] = ()
    indexes: tuple[IndexChange, ...] = ()


@dataclass(frozen=True)
class SchemaDiff:
    """Sorted differences between a base and a target schema."""

    added_tables: tuple[str, ...] = ()
    dropped_tables: tuple[str, ...] = ()
    tables: tuple[TableDiff, ...] = ()

    @property
    def empty(self) -> bool:
        """``True`` when the two schemas are identical."""
        return not (self.added_tables or self.dropped_tables or self.tables)


@dataclass(frozen=True)
class MigrationStep:
    """One ordered migration operation.

    ``rollback_sql`` is ``None`` when the operation cannot be reversed without
    losing data; ``reversible`` mirrors whether ``rollback_sql`` is present.
    """

    order: int
    operation: str
    table: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        """``True`` when the step has lossless rollback SQL."""
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered forward steps, the rollback script, and an overall risk summary."""

    steps: tuple[MigrationStep, ...]
    rollback_order: tuple[str, ...]

    @property
    def risk(self) -> str:
        """Highest risk among all steps, or ``safe`` for an empty plan."""
        if not self.steps:
            return RISK_SAFE
        return max((step.risk for step in self.steps), key=_RISK_ORDER.__getitem__)

    @property
    def reversible(self) -> bool:
        """``True`` only when every step has lossless rollback SQL."""
        return all(step.reversible for step in self.steps)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        """Forward statements in execution order."""
        return tuple(step.forward_sql for step in self.steps)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements for the reversible steps, in reverse execution order."""
        return self.rollback_order


def validate_schema(schema: Schema) -> None:
    """Fail closed on a :class:`Schema` that was built without :func:`parse_schema`.

    Raises :class:`SchemaValidationError` for a non-``Schema`` value, duplicate
    table, column or index names, and foreign keys that point at an unknown
    table or column.
    """
    if not isinstance(schema, Schema):
        raise SchemaValidationError("expected a Schema instance")
    table_names: set[str] = set()
    index_names: set[str] = set()
    for table in schema.tables:
        if table.name in table_names:
            raise SchemaValidationError(f"duplicate table {table.name!r}")
        table_names.add(table.name)
        column_names: set[str] = set()
        for column in table.columns:
            if column.name in column_names:
                raise SchemaValidationError(
                    f"duplicate column {column.name!r} in table {table.name!r}"
                )
            column_names.add(column.name)
        for index in table.indexes:
            if index.name in index_names:
                raise SchemaValidationError(f"duplicate index {index.name!r}")
            index_names.add(index.name)
    for table in schema.tables:
        for fk in table.foreign_keys:
            _check_foreign_key(schema, table, fk)


def _check_foreign_key(schema: Schema, table: Table, fk: ForeignKey) -> None:
    target = schema.table(fk.ref_table)
    if target is None:
        raise SchemaValidationError(
            f"foreign key in {table.name!r} references unknown table {fk.ref_table!r}"
        )
    for col in fk.ref_columns:
        if target.column(col) is None:
            raise SchemaValidationError(
                f"foreign key in {table.name!r} references unknown column {col!r} "
                f"of {fk.ref_table!r}"
            )


def _column_changes(base: Table, target: Table) -> list[ColumnChange]:
    changes: list[ColumnChange] = []
    base_cols = {col.name: col for col in base.columns}
    target_cols = {col.name: col for col in target.columns}
    for name in sorted(set(base_cols) | set(target_cols)):
        old = base_cols.get(name)
        new = target_cols.get(name)
        if old is None:
            changes.append(ColumnChange(target.name, "added", None, new))
        elif new is None:
            changes.append(ColumnChange(target.name, "dropped", old, None))
        elif old.type_name != new.type_name:
            changes.append(ColumnChange(target.name, "type_changed", old, new))
    return changes


def _index_changes(base: Table, target: Table) -> list[IndexChange]:
    changes: list[IndexChange] = []
    base_idx = {idx.name: idx for idx in base.indexes}
    target_idx = {idx.name: idx for idx in target.indexes}
    for name in sorted(set(base_idx) | set(target_idx)):
        old = base_idx.get(name)
        new = target_idx.get(name)
        if old is None:
            changes.append(IndexChange(target.name, name, "added", None, new))
        elif new is None:
            changes.append(IndexChange(target.name, name, "dropped", old, None))
        elif old.columns != new.columns or old.unique != new.unique:
            changes.append(IndexChange(target.name, name, "changed", old, new))
    return changes


def diff_schemas(base: Schema, target: Schema) -> SchemaDiff:
    """Return the deterministic differences from ``base`` to ``target``.

    Both schemas are validated first.  Tables, columns and indexes are reported
    in sorted name order; unchanged tables are omitted.
    """
    validate_schema(base)
    validate_schema(target)
    base_tables = {tbl.name: tbl for tbl in base.tables}
    target_tables = {tbl.name: tbl for tbl in target.tables}
    added = sorted(set(target_tables) - set(base_tables))
    dropped = sorted(set(base_tables) - set(target_tables))
    table_diffs = []
    for name in sorted(set(base_tables) & set(target_tables)):
        columns = _column_changes(base_tables[name], target_tables[name])
        indexes = _index_changes(base_tables[name], target_tables[name])
        if columns or indexes:
            table_diffs.append(TableDiff(name, tuple(columns), tuple(indexes)))
    return SchemaDiff(tuple(added), tuple(dropped), tuple(table_diffs))


def _q(name: str) -> str:
    """Quote an identifier for SQL output, doubling embedded double quotes."""
    return '"' + name.replace('"', '""') + '"'


def _column_sql(column: Column) -> str:
    text = f"{_q(column.name)} {column.type_name}"
    if not column.nullable:
        text += " NOT NULL"
    if column.default is not None:
        text += f" DEFAULT {column.default}"
    return text


def _cols_sql(names: tuple[str, ...]) -> str:
    return "(" + ", ".join(_q(name) for name in names) + ")"


def _index_sql(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {_q(index.name)} ON {_q(index.table)} {_cols_sql(index.columns)}"


def _drop_index_sql(index: Index) -> str:
    return f"DROP INDEX {_q(index.name)}"


def _create_table_sql(table: Table) -> str:
    items = [_column_sql(col) for col in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY {_cols_sql(table.primary_key)}")
    for unique in table.unique_constraints:
        items.append(f"UNIQUE {_cols_sql(unique)}")
    for fk in table.foreign_keys:
        items.append(
            f"FOREIGN KEY {_cols_sql(fk.columns)} REFERENCES {_q(fk.ref_table)} "
            f"{_cols_sql(fk.ref_columns)}"
        )
    body = ",\n  ".join(items)
    return f"CREATE TABLE {_q(table.name)} (\n  {body}\n)"


def _dependency_order(tables: dict[str, Table], names: set[str]) -> list[str]:
    """Order ``names`` so every table comes after the tables it references (sorted ties).

    Raises :class:`SchemaValidationError` on a circular foreign-key dependency.
    """
    remaining = set(names)
    ordered: list[str] = []
    while remaining:
        ready = sorted(
            name
            for name in remaining
            if not any(
                fk.ref_table in remaining and fk.ref_table != name
                for fk in tables[name].foreign_keys
            )
        )
        if not ready:
            raise SchemaValidationError(
                f"circular foreign key dependency among tables: {sorted(remaining)}"
            )
        ordered.extend(ready)
        remaining.difference_update(ready)
    return ordered


def _add_column_step(change: ColumnChange) -> MigrationStep:
    column = change.after
    assert column is not None
    lock = not column.nullable or column.default is not None
    risk = RISK_LOCK_WARNING if lock else RISK_SAFE
    reason = (
        "adds a NOT NULL or defaulted column, which may rewrite or block the table"
        if lock
        else "adds a nullable column without a default"
    )
    return MigrationStep(
        order=0,
        operation="add_column",
        table=change.table,
        risk=risk,
        forward_sql=f"ALTER TABLE {_q(change.table)} ADD COLUMN {_column_sql(column)}",
        rollback_sql=f"ALTER TABLE {_q(change.table)} DROP COLUMN {_q(column.name)}",
        reason=reason,
    )


def _drop_column_step(change: ColumnChange) -> MigrationStep:
    column = change.before
    assert column is not None
    return MigrationStep(
        order=0,
        operation="drop_column",
        table=change.table,
        risk=RISK_DESTRUCTIVE,
        forward_sql=f"ALTER TABLE {_q(change.table)} DROP COLUMN {_q(column.name)}",
        rollback_sql=None,
        reason="drops column data, which cannot be restored",
    )


def _type_change_step(change: ColumnChange) -> MigrationStep:
    old, new = change.before, change.after
    assert old is not None and new is not None
    return MigrationStep(
        order=0,
        operation="alter_column_type",
        table=change.table,
        risk=RISK_DESTRUCTIVE,
        forward_sql=(
            f"ALTER TABLE {_q(change.table)} ALTER COLUMN {_q(new.name)} "
            f"TYPE {new.type_name}"
        ),
        rollback_sql=None,
        reason=f"changes type {old.type_name} to {new.type_name}, which may lose data",
    )


def _create_index_step(index: Index, reason: str, risk: str) -> MigrationStep:
    return MigrationStep(
        order=0,
        operation="create_index",
        table=index.table,
        risk=risk,
        forward_sql=_index_sql(index),
        rollback_sql=_drop_index_sql(index),
        reason=reason,
    )


def _drop_index_step(index: Index, reason: str) -> MigrationStep:
    return MigrationStep(
        order=0,
        operation="drop_index",
        table=index.table,
        risk=RISK_SAFE,
        forward_sql=_drop_index_sql(index),
        rollback_sql=_index_sql(index),
        reason=reason,
    )


def _create_table_step(table: Table) -> MigrationStep:
    return MigrationStep(
        order=0,
        operation="create_table",
        table=table.name,
        risk=RISK_SAFE,
        forward_sql=_create_table_sql(table),
        rollback_sql=f"DROP TABLE {_q(table.name)}",
        reason="creates a new table with no existing rows",
    )


def _drop_table_step(table: Table) -> MigrationStep:
    return MigrationStep(
        order=0,
        operation="drop_table",
        table=table.name,
        risk=RISK_DESTRUCTIVE,
        forward_sql=f"DROP TABLE {_q(table.name)}",
        rollback_sql=None,
        reason="drops the table and all of its rows",
    )


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Return the ordered migration from ``base`` to ``target`` with rollback SQL.

    Phases run in this order: create tables (referenced tables first, with
    their indexes), drop indexes, add columns, alter column types, drop
    columns, create indexes on existing tables, and finally drop tables
    (referencing tables first).  Both schemas are validated first; an
    identical pair yields an empty plan.
    """
    diff = diff_schemas(base, target)
    base_tables = {tbl.name: tbl for tbl in base.tables}
    target_tables = {tbl.name: tbl for tbl in target.tables}
    steps: list[MigrationStep] = []

    for name in _dependency_order(target_tables, set(diff.added_tables)):
        table = target_tables[name]
        steps.append(_create_table_step(table))
        for index in table.indexes:
            steps.append(_create_index_step(index, "indexes a new table", RISK_SAFE))

    for table_diff in diff.tables:
        for change in table_diff.indexes:
            if change.kind == "dropped":
                steps.append(_drop_index_step(change.before, "removes an index"))
            elif change.kind == "changed":
                steps.append(_drop_index_step(change.before, "rebuilds a changed index"))

    for table_diff in diff.tables:
        for change in table_diff.columns:
            if change.kind == "added":
                steps.append(_add_column_step(change))

    for table_diff in diff.tables:
        for change in table_diff.columns:
            if change.kind == "type_changed":
                steps.append(_type_change_step(change))

    for table_diff in diff.tables:
        for change in table_diff.columns:
            if change.kind == "dropped":
                steps.append(_drop_column_step(change))

    for table_diff in diff.tables:
        for change in table_diff.indexes:
            if change.kind == "added":
                steps.append(
                    _create_index_step(change.after, "adds an index to an existing table", RISK_LOCK_WARNING)
                )
            elif change.kind == "changed":
                steps.append(
                    _create_index_step(change.after, "rebuilds a changed index", RISK_LOCK_WARNING)
                )

    for name in reversed(_dependency_order(base_tables, set(diff.dropped_tables))):
        steps.append(_drop_table_step(base_tables[name]))

    ordered = tuple(
        MigrationStep(
            order=rank,
            operation=step.operation,
            table=step.table,
            risk=step.risk,
            forward_sql=step.forward_sql,
            rollback_sql=step.rollback_sql,
            reason=step.reason,
        )
        for rank, step in enumerate(steps, start=1)
    )
    rollback = tuple(
        step.rollback_sql for step in reversed(ordered) if step.rollback_sql is not None
    )
    return MigrationPlan(steps=ordered, rollback_order=rollback)
