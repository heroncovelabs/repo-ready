"""Tests for the schema model and the migration planner."""

from __future__ import annotations

import pytest

from repo_ready.migration_planner_l23_a02 import MigrationPlan, diff_schemas, plan_migration
from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    build_schema,
    parse_schema,
)

USERS = "CREATE TABLE users (id INT PRIMARY KEY, email TEXT NOT NULL)"


# --------------------------------------------------------------------------- #
# Parsing and validation
# --------------------------------------------------------------------------- #


def test_parse_basic_table_columns_and_nullability() -> None:
    schema = parse_schema(USERS)
    table = schema.table("users")
    assert table is not None
    assert [c.name for c in table.columns] == ["id", "email"]
    assert table.columns[0] == Column(name="id", type="INT", nullable=False)
    assert table.columns[1] == Column(name="email", type="TEXT", nullable=False)


def test_parse_normalises_quoted_identifiers_and_type_case() -> None:
    schema = parse_schema('CREATE TABLE "Users" ("Id" int not null DEFAULT 0)')
    table = schema.tables[0]
    assert table.name == "users"
    assert table.columns[0] == Column(name="id", type="INT", nullable=False, default="0")


def test_parse_empty_text_gives_empty_schema() -> None:
    assert parse_schema("") == Schema(tables=(), indexes=())


def test_parse_index_and_inline_foreign_key() -> None:
    schema = parse_schema(
        "CREATE TABLE users (id INT PRIMARY KEY);"
        "CREATE TABLE posts (id INT PRIMARY KEY, user_id INT REFERENCES users (id));"
        "CREATE UNIQUE INDEX ix_posts_user ON posts (user_id)"
    )
    assert [t.name for t in schema.tables] == ["posts", "users"]
    posts = schema.table("posts")
    assert posts is not None
    assert any(
        c.kind == "foreign_key" and c.ref_table == "users" and c.ref_columns == ("id",)
        for c in posts.constraints
    )
    assert schema.indexes == (Index(name="ix_posts_user", table="posts", columns=("user_id",), unique=True),)


def test_comments_are_ignored() -> None:
    schema = parse_schema("-- note\nCREATE TABLE t (id INT) /* block */")
    assert schema.table("t") is not None


def test_duplicate_table_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema("CREATE TABLE a (x INT); CREATE TABLE A (y INT)")
    assert info.value.code == "duplicate_table"


def test_duplicate_column_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema("CREATE TABLE a (x INT, X TEXT)")
    assert info.value.code == "duplicate_column"


def test_foreign_key_to_unknown_table_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema("CREATE TABLE a (id INT, b_id INT REFERENCES nope (id))")
    assert info.value.code == "invalid_foreign_key"


def test_foreign_key_to_unknown_column_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema("CREATE TABLE b (x INT); CREATE TABLE a (b_id INT REFERENCES b (id))")
    assert info.value.code == "invalid_foreign_key"


def test_foreign_key_column_count_mismatch_fails_closed() -> None:
    table_a = Table(
        name="a",
        columns=(Column("x", "INT"), Column("y", "INT")),
        constraints=(
            Constraint(kind="foreign_key", columns=("x", "y"), ref_table="b", ref_columns=("id",)),
        ),
    )
    table_b = Table(name="b", columns=(Column("id", "INT"),))
    with pytest.raises(SchemaValidationError) as info:
        build_schema([table_a, table_b])
    assert info.value.code == "invalid_foreign_key"


def test_index_on_unknown_column_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema(f"{USERS}; CREATE INDEX ix ON users (missing)")
    assert info.value.code == "unknown_column"


def test_duplicate_index_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema(f"{USERS}; CREATE INDEX ix ON users (email); CREATE INDEX IX ON users (id)")
    assert info.value.code == "duplicate_index"


def test_table_without_columns_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        build_schema([Table(name="empty", columns=())])
    assert info.value.code == "invalid_definition"


def test_unsupported_statement_fails_closed() -> None:
    with pytest.raises(SchemaValidationError) as info:
        parse_schema("DROP TABLE users")
    assert info.value.code == "parse_error"


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_schema(42)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Diffs and planning
# --------------------------------------------------------------------------- #


def test_identical_schemas_give_empty_plan() -> None:
    plan = plan_migration(USERS, USERS)
    assert plan.is_empty
    assert plan.operations == ()
    assert plan.max_risk == "safe"
    assert plan.rollback_complete


def test_add_nullable_column_is_safe_and_reversible() -> None:
    plan = plan_migration(USERS, USERS.replace(")", ", age INT)"))
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert (op.kind, op.table, op.object, op.risk) == ("add_column", "users", "age", "safe")
    assert op.forward_sql == 'ALTER TABLE "users" ADD COLUMN "age" INT'
    assert op.rollback_sql == 'ALTER TABLE "users" DROP COLUMN "age"'
    assert plan.rollback_complete


def test_add_not_null_column_without_default_is_lock_warning() -> None:
    plan = plan_migration("CREATE TABLE t (id INT)", "CREATE TABLE t (id INT, w INT NOT NULL)")
    assert plan.operations[0].risk == "lock_warning"
    assert plan.max_risk == "lock_warning"


def test_drop_column_is_destructive_and_not_reversible() -> None:
    plan = plan_migration("CREATE TABLE t (id INT, old_name TEXT)", "CREATE TABLE t (id INT)")
    op = plan.operations[0]
    assert op.kind == "drop_column"
    assert op.risk == "destructive"
    assert op.forward_sql == 'ALTER TABLE "t" DROP COLUMN "old_name"'
    assert op.rollback_sql is None
    assert not plan.rollback_complete
    assert plan.rollback == ()


def test_drop_table_is_destructive() -> None:
    plan = plan_migration("CREATE TABLE a (id INT); CREATE TABLE b (id INT)", "CREATE TABLE a (id INT)")
    assert [op.kind for op in plan.operations] == ["drop_table"]
    assert plan.operations[0].forward_sql == 'DROP TABLE "b"'
    assert plan.operations[0].risk == "destructive"
    assert plan.operations[0].rollback_sql is None


def test_type_change_is_lock_warning_and_not_reversible() -> None:
    plan = plan_migration("CREATE TABLE t (v INT)", "CREATE TABLE t (v BIGINT)")
    op = plan.operations[0]
    assert op.kind == "alter_type"
    assert op.risk == "lock_warning"
    assert op.forward_sql == 'ALTER TABLE "t" ALTER COLUMN "v" TYPE BIGINT'
    assert op.rollback_sql is None


def test_index_rebuild_drops_then_recreates() -> None:
    base = f"{USERS}; CREATE INDEX ix_email ON users (email)"
    target = f"{USERS}; CREATE UNIQUE INDEX ix_email ON users (email)"
    plan = plan_migration(base, target)
    assert [op.kind for op in plan.operations] == ["drop_index", "create_index"]
    assert plan.forward == (
        'DROP INDEX "ix_email"',
        'CREATE UNIQUE INDEX "ix_email" ON "users" ("email")',
    )
    assert plan.operations[0].rollback_sql == 'CREATE INDEX "ix_email" ON "users" ("email")'
    assert plan.operations[1].rollback_sql == 'DROP INDEX "ix_email"'
    assert plan.operations[1].risk == "lock_warning"
    assert plan.operations[0].risk == "safe"


def test_index_add_and_drop_are_detected() -> None:
    base = f"{USERS}; CREATE INDEX ix_old ON users (id)"
    target = f"{USERS}; CREATE INDEX ix_new ON users (email)"
    kinds = [(op.kind, op.object) for op in plan_migration(base, target).operations]
    assert kinds == [("drop_index", "ix_old"), ("create_index", "ix_new")]


def test_operations_are_ordered_drops_before_adds() -> None:
    base = "CREATE TABLE a (id INT, gone INT)"
    target = "CREATE TABLE a (id INT, n INT); CREATE TABLE b (id INT)"
    plan = plan_migration(base, target)
    assert [op.kind for op in plan.operations] == ["drop_column", "create_table", "add_column"]
    assert plan.forward[1] == 'CREATE TABLE "b" (\n  "id" INT\n)'


def test_rollback_is_reverse_of_reversible_operations() -> None:
    base = "CREATE TABLE a (id INT)"
    target = "CREATE TABLE a (id INT, n INT); CREATE TABLE b (id INT)"
    plan = plan_migration(base, target)
    assert plan.rollback == ('ALTER TABLE "a" DROP COLUMN "n"', 'DROP TABLE "b"')
    assert plan.rollback_complete


def test_diff_schemas_accepts_schema_objects() -> None:
    base = parse_schema("CREATE TABLE a (id INT)")
    target = parse_schema("CREATE TABLE a (id INT, z INT)")
    ops = diff_schemas(base, target)
    assert [op.kind for op in ops] == ["add_column"]


def test_plan_is_deterministic_regardless_of_table_order() -> None:
    base = "CREATE TABLE a (id INT)"
    target_1 = "CREATE TABLE c (id INT); CREATE TABLE b (id INT)"
    target_2 = "CREATE TABLE b (id INT); CREATE TABLE c (id INT)"
    assert plan_migration(base, target_1) == plan_migration(base, target_2)


def test_plan_migration_rejects_wrong_type() -> None:
    with pytest.raises(TypeError):
        plan_migration(1, "")  # type: ignore[arg-type]


def test_plan_migration_fails_closed_on_invalid_target() -> None:
    with pytest.raises(SchemaValidationError) as info:
        plan_migration("CREATE TABLE a (id INT)", "CREATE TABLE a (x INT); CREATE TABLE a (y INT)")
    assert info.value.code == "duplicate_table"


def test_plan_is_migration_plan_instance() -> None:
    assert isinstance(plan_migration("", ""), MigrationPlan)
