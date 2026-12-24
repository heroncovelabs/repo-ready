"""Deterministic schema diff and safe migration/rollback planner.

``plan_migration(base, target)`` compares two :class:`~repo_ready.sql_schema_model_l23_b02.Schema`
objects (both validated first) and returns a :class:`MigrationPlan`.

Detected changes: table adds and drops, column adds, drops and type changes,
and index adds, drops and rebuilds (same name with different table, columns
or uniqueness).  Constraint-only changes are not diffed.

Every step carries a risk level:

- ``safe``: additive, no existing data touched (new table, nullable or
  defaulted column, new-or-dropped index);
- ``lock_warning``: takes long locks or may fail on populated tables (NOT NULL
  column without default, type change, index build or rebuild);
- ``destructive``: loses data (table or column drop).

Forward steps are ordered so dependencies hold: tables are created first,
then columns added, types changed, indexes dropped and rebuilt, columns
dropped, and tables dropped last.

Rollback SQL is emitted only where it restores the base schema without losing
data (``reversible=True``).  Dropping a table or column, and changing a column
type, are not reversible; their ``rollback_sql`` is ``None``.  The plan-level
``rollback_sql`` lists the reversible steps' rollbacks in reverse order, and
``rollback_complete`` is true only when every step is reversible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from repo_ready.sql_schema_model_l23_b02 import (
    Column,
    Index,
    Schema,
    Table,
    validate_schema,
)

__all__ = [
    "RISK_LEVELS",
    "MigrationPlan",
    "MigrationStep",
    "plan_migration",
    "render_create_table",
]

RISK_LEVELS = ("safe", "lock_warning", "destructive")
_RISK_RANK = {level: rank for rank, level in enumerate(RISK_LEVELS)}


@dataclass(frozen=True)
class MigrationStep:
    """One forward operation with its risk, forward SQL and rollback SQL.

    ``rollback_sql`` is ``None`` when the step cannot be reversed losslessly;
    ``reversible`` mirrors whether it is not ``None``.
    """

    kind: str
    table: str
    target: str
    risk: str
    forward_sql: str
    rollback_sql: str | None
    reason: str

    @property
    def reversible(self) -> bool:
        return self.rollback_sql is not None


@dataclass(frozen=True)
class MigrationPlan:
    """Ordered forward steps plus the rollback script for the reversible ones."""

    steps: tuple[MigrationStep, ...] = field(default_factory=tuple)

    @property
    def forward_sql(self) -> tuple[str, ...]:
        return tuple(step.forward_sql for step in self.steps)

    @property
    def rollback_sql(self) -> tuple[str, ...]:
        """Rollback statements for reversible steps, in reverse application order."""
        return tuple(
            step.rollback_sql for step in reversed(self.steps) if step.rollback_sql is not None
        )

    @property
    def rollback_complete(self) -> bool:
        """True when every step can be rolled back losslessly (vacuously true when empty)."""
        return all(step.reversible for step in self.steps)

    @property
    def max_risk(self) -> str | None:
        """Highest risk among steps, or ``None`` for an empty plan."""
        if not self.steps:
            return None
        return max((step.risk for step in self.steps), key=_RISK_RANK.__getitem__)

    def counts(self) -> dict[str, int]:
        """Number of steps per risk level, keyed in :data:`RISK_LEVELS` order."""
        return {level: sum(step.risk == level for step in self.steps) for level in RISK_LEVELS}


def _column_definition(col: Column) -> str:
    parts = [col.name, col.type]
    if not col.nullable:
        parts.append("NOT NULL")
    if col.default is not None:
        parts.append(f"DEFAULT {col.default}")
    return " ".join(parts)


def _cols(names: tuple[str, ...]) -> str:
    return ", ".join(names)


def render_create_table(table: Table) -> str:
    """Render ``table`` as a ``CREATE TABLE`` statement (deterministic clause order)."""
    items = [_column_definition(col) for col in table.columns]
    if table.primary_key:
        items.append(f"PRIMARY KEY ({_cols(table.primary_key)})")
    for unique in table.unique_constraints:
        items.append(f"UNIQUE ({_cols(unique)})")
    for fk in table.foreign_keys:
        clause = f"FOREIGN KEY ({_cols(fk.columns)}) REFERENCES {fk.ref_table}"
        if fk.ref_columns:
            clause += f" ({_cols(fk.ref_columns)})"
        items.append(clause)
    body = ",\n  ".join(items)
    return f"CREATE TABLE {table.name} (\n  {body}\n)"


def _render_index(index: Index) -> str:
    unique = "UNIQUE " if index.unique else ""
    return f"CREATE {unique}INDEX {index.name} ON {index.table} ({_cols(index.columns)})"


def _step(
    kind: str,
    table: str,
    target: str,
    risk: str,
    forward: str,
    rollback: str | None,
    reason: str,
) -> MigrationStep:
    return MigrationStep(kind, table, target, risk, forward, rollback, reason)


def _table_steps(base: Schema, target: Schema) -> tuple[list[MigrationStep], list[MigrationStep]]:
    """Return ``(creates, drops)`` for tables present on only one side."""
    base_names = {t.name for t in base.tables}
    target_names = {t.name for t in target.tables}
    creates = []
    for table in sorted(target.tables, key=lambda t: t.name):
        if table.name not in base_names:
            creates.append(
                _step(
                    "create_table",
                    table.name,
                    table.name,
                    "safe",
                    render_create_table(table),
                    f"DROP TABLE {table.name}",
                    "new table",
                )
            )
    drops = []
    for table in sorted(base.tables, key=lambda t: t.name):
        if table.name not in target_names:
            drops.append(
                _step(
                    "drop_table",
                    table.name,
                    table.name,
                    "destructive",
                    f"DROP TABLE {table.name}",
                    None,
                    "table removed; its data cannot be restored",
                )
            )
    return creates, drops


def _ordered_creates(tables: list[Table]) -> list[Table]:
    """Order new tables so a referenced table is created before its referrers.

    Ties and cycles fall back to name order so the output stays deterministic.
    """
    pending = {t.name: t for t in tables}
    ordered: list[Table] = []
    while pending:
        ready = sorted(
            name
            for name, table in pending.items()
            if all(fk.ref_table not in pending or fk.ref_table == name for fk in table.foreign_keys)
        )
        if not ready:
            ready = [sorted(pending)[0]]
        for name in ready:
            ordered.append(pending.pop(name))
    return ordered


def _column_steps(base: Schema, target: Schema) -> tuple[list[MigrationStep], list[MigrationStep], list[MigrationStep]]:
    """Return ``(adds, type_changes, drops)`` for columns of tables present on both sides."""
    adds: list[MigrationStep] = []
    alters: list[MigrationStep] = []
    drops: list[MigrationStep] = []
    base_names = {t.name for t in base.tables}
    for new_table in sorted(target.tables, key=lambda t: t.name):
        if new_table.name not in base_names:
            continue
        old_table = base.table(new_table.name)
        assert old_table is not None
        for col in new_table.columns:
            old_col = old_table.column(col.name)
            if old_col is None:
                risk = "safe" if col.nullable or col.default is not None else "lock_warning"
                reason = (
                    "new column is nullable or has a default"
                    if risk == "safe"
                    else "NOT NULL without default fails on populated tables"
                )
                adds.append(
                    _step(
                        "add_column",
                        new_table.name,
                        col.name,
                        risk,
                        f"ALTER TABLE {new_table.name} ADD COLUMN {_column_definition(col)}",
                        f"ALTER TABLE {new_table.name} DROP COLUMN {col.name}",
                        reason,
                    )
                )
            elif old_col.type != col.type:
                alters.append(
                    _step(
                        "alter_column_type",
                        new_table.name,
                        col.name,
                        "lock_warning",
                        f"ALTER TABLE {new_table.name} ALTER COLUMN {col.name} TYPE {col.type}",
                        None,
                        f"type change {old_col.type} -> {col.type} may rewrite or truncate data",
                    )
                )
        for old_col in sorted(old_table.columns, key=lambda c: c.name):
            if new_table.column(old_col.name) is None:
                drops.append(
                    _step(
                        "drop_column",
                        new_table.name,
                        old_col.name,
                        "destructive",
                        f"ALTER TABLE {new_table.name} DROP COLUMN {old_col.name}",
                        None,
                        "column removed; its data cannot be restored",
                    )
                )
    return adds, alters, drops


def _index_steps(base: Schema, target: Schema) -> tuple[list[MigrationStep], list[MigrationStep]]:
    """Return ``(drops, creates)`` for index changes; a changed definition is a drop plus a create.

    Indexes on tables that the plan drops are left out: they go with the table.
    """
    dropped_tables = {t.name for t in base.tables} - {t.name for t in target.tables}
    base_idx = {i.name: i for i in base.indexes if i.table not in dropped_tables}
    target_idx = {i.name: i for i in target.indexes}

    drops: list[MigrationStep] = []
    creates: list[MigrationStep] = []
    for name in sorted(base_idx):
        old = base_idx[name]
        new = target_idx.get(name)
        if new == old:
            continue
        reason = "index removed" if new is None else "index definition changed; rebuilding"
        drops.append(
            _step(
                "drop_index",
                old.table,
                name,
                "safe",
                f"DROP INDEX {name}",
                _render_index(old),
                reason,
            )
        )
    for name in sorted(target_idx):
        new = target_idx[name]
        old = base_idx.get(name)
        if old == new:
            continue
        reason = "new index" if old is None else "index definition changed; rebuilding"
        creates.append(
            _step(
                "create_index",
                new.table,
                name,
                "lock_warning",
                _render_index(new),
                f"DROP INDEX {name}",
                reason + "; building an index locks writes on large tables",
            )
        )
    return drops, creates


def plan_migration(base: Schema, target: Schema) -> MigrationPlan:
    """Diff ``base`` to ``target`` and return an ordered, risk-classified plan.

    Both schemas are validated first (raising :class:`SchemaValidationError`).
    Step order: create tables (dependencies first), add columns, change column
    types, drop indexes, create indexes, drop columns, drop tables.  Identical
    schemas yield an empty plan.
    """
    if not isinstance(base, Schema) or not isinstance(target, Schema):
        raise TypeError("base and target must be Schema instances")
    validate_schema(base)
    validate_schema(target)

    creates, table_drops = _table_steps(base, target)
    ordered_creates = [
        _step(
            "create_table",
            t.name,
            t.name,
            "safe",
            render_create_table(t),
            f"DROP TABLE {t.name}",
            "new table",
        )
        for t in _ordered_creates([t for t in target.tables if base.table(t.name) is None])
    ]
    adds, alters, col_drops = _column_steps(base, target)
    idx_drops, idx_creates = _index_steps(base, target)

    # Drop tables in reverse dependency order: referrers go before the tables they
    # reference. The name-sorted list from _table_steps is replaced here.
    dropped_tables = [t for t in base.tables if target.table(t.name) is None]
    table_drops = [
        _step(
            "drop_table",
            t.name,
            t.name,
            "destructive",
            f"DROP TABLE {t.name}",
            None,
            "table removed; its data cannot be restored",
        )
        for t in reversed(_ordered_creates(dropped_tables))
    ]

    steps = (
        ordered_creates
        + adds
        + alters
        + idx_drops
        + idx_creates
        + col_drops
        + table_drops
    )
    return MigrationPlan(steps=tuple(steps))
