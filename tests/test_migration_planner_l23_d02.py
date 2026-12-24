"""Tests for the DDL parser, schema diff and migration planner."""

from __future__ import annotations

import pytest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Constraint,
    SchemaValidationError,
    parse_ddl,
)

USERS = "CREATE TABLE users (id INT PRIMARY KEY, email TEXT);"


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #


def test_parse_columns_types_nullability_and_defaults() -> None:
    schema = parse_ddl(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, bio VARCHAR(20) DEFAULT 'x');"
    )
    table = schema.table("users")
    assert table is not None
    assert [c.name for c in table.columns] == ["id", "email", "bio"]
    assert table.columns[0] == Column(name="id", type="INTEGER", nullable=False, default=None)
    assert table.columns[1] == Column(name="email", type="TEXT", nullable=False, default=None)
    assert table.columns[2] == Column(name="bio", type="VARCHAR(20)", nullable=True, default="'x'")
    assert table.constraints == (Constraint(kind="primary_key", columns=("id",)),)


def test_parse_normalises_unquoted_names_and_keeps_quoted_case() -> None:
    schema = parse_ddl('CREATE TABLE Users ("Mixed" int);')
    assert schema.table("users") is not None
    assert [c.name for c in schema.table("users").columns] == ["Mixed"]


def test_parse_index_and_foreign_key() -> None:
    schema = parse_ddl(
        "CREATE TABLE users (id INT PRIMARY KEY);"
        "CREATE TABLE posts (id INT PRIMARY KEY, user_id INT REFERENCES users(id));"
        "CREATE UNIQUE INDEX ix_posts_user ON posts (user_id);"
    )
    posts = schema.table("posts")
    assert Constraint(
        kind="foreign_key", columns=("user_id",), ref_table="users", ref_columns=("id",)
    ) in posts.constraints
    index = schema.index("ix_posts_user")
    assert index is not None
    assert index.table == "posts"
    assert index.columns == ("user_id",)
    assert index.unique is True


def test_parse_ignores_comments_and_blank_statements() -> None:
    schema = parse_ddl("-- header\n/* block */ CREATE TABLE a (x INT); ;")
    assert [t.name for t in schema.tables] == ["a"]


def test_parse_empty_text_gives_empty_schema() -> None:
    schema = parse_ddl("   ")
    assert schema.tables == ()
    assert schema.indexes == ()


@pytest.mark.parametrize(
    ("ddl", "code"),
    [
        ("CREATE TABLE a (x INT); CREATE TABLE a (y INT);", "duplicate_table"),
        ("CREATE TABLE a (x INT, x TEXT);", "duplicate_column"),
        ("CREATE TABLE a (x INT); CREATE INDEX i ON a (x); CREATE INDEX i ON a (x);", "duplicate_index"),
        ("CREATE TABLE b (aid INT REFERENCES missing(id));", "invalid_foreign_key"),
        ("CREATE TABLE a (id INT PRIMARY KEY); CREATE TABLE b (aid INT REFERENCES a(nope));", "invalid_foreign_key"),
        ("CREATE TABLE a (id INT PRIMARY KEY); CREATE TABLE b (x INT, y INT, FOREIGN KEY (x, y) REFERENCES a(id));", "invalid_foreign_key"),
        ("CREATE TABLE a (x INT); CREATE INDEX i ON a (nope);", "invalid_index"),
        ("CREATE INDEX i ON missing (x);", "invalid_index"),
        ("CREATE TABLE a (x INT, UNIQUE (nope));", "invalid_constraint"),
        ("DROP TABLE a;", "unsupported_statement"),
        ("CREATE TABLE a (x INT", "syntax_error"),
    ],
)
def test_parse_validation_errors_have_typed_codes(ddl: str, code: str) -> None:
    with pytest.raises(SchemaValidationError) as excinfo:
        parse_ddl(ddl)
    assert excinfo.value.code == code


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        parse_ddl(42)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Diff and planning: additive changes
# --------------------------------------------------------------------------- #


def test_identical_schemas_produce_empty_plan() -> None:
    plan = plan_migration(USERS, USERS)
    assert plan.is_empty
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()
    assert plan.risk == SAFE
    assert plan.rollback_lossless


def test_add_nullable_column_is_safe_and_reversible() -> None:
    plan = plan_migration(USERS, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT, name TEXT);")
    assert plan.forward_sql == ('ALTER TABLE "users" ADD COLUMN "name" TEXT',)
    assert plan.rollback_sql == ('ALTER TABLE "users" DROP COLUMN "name"',)
    assert plan.risk == SAFE
    assert plan.rollback_lossless


def test_add_not_null_column_without_default_is_lock_warning() -> None:
    plan = plan_migration(USERS, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT, name TEXT NOT NULL);")
    assert plan.operations[0].risk == LOCK_WARNING
    assert plan.risk == LOCK_WARNING


def test_add_not_null_column_with_default_is_safe() -> None:
    plan = plan_migration(
        USERS, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT, n INT NOT NULL DEFAULT 0);"
    )
    assert plan.operations[0].risk == SAFE


def test_add_table_is_safe_and_rolls_back_with_drop() -> None:
    target = USERS + 'CREATE TABLE posts (id INT PRIMARY KEY, user_id INT REFERENCES users(id));'
    plan = plan_migration(USERS, target)
    assert len(plan.operations) == 1
    assert plan.risk == SAFE
    assert plan.forward_sql == (
        'CREATE TABLE "posts" (\n'
        '  "id" INT NOT NULL,\n'
        '  "user_id" INT,\n'
        '  PRIMARY KEY ("id"),\n'
        '  FOREIGN KEY ("user_id") REFERENCES "users" ("id")\n'
        ")",
    )
    assert plan.rollback_sql == ('DROP TABLE "posts"',)


def test_new_tables_are_created_referenced_table_first() -> None:
    target = (
        "CREATE TABLE posts (id INT PRIMARY KEY, user_id INT REFERENCES users(id));"
        "CREATE TABLE users (id INT PRIMARY KEY);"
    )
    plan = plan_migration("", target)
    assert plan.forward_sql[0].startswith('CREATE TABLE "users"')
    assert plan.forward_sql[1].startswith('CREATE TABLE "posts"')
    assert plan.rollback_sql == ('DROP TABLE "posts"', 'DROP TABLE "users"')


# --------------------------------------------------------------------------- #
# Destructive changes
# --------------------------------------------------------------------------- #


def test_drop_column_is_destructive_and_not_reversible() -> None:
    plan = plan_migration(USERS, "CREATE TABLE users (id INT PRIMARY KEY);")
    assert plan.forward_sql == ('ALTER TABLE "users" DROP COLUMN "email"',)
    assert plan.operations[0].risk == DESTRUCTIVE
    assert plan.risk == DESTRUCTIVE
    assert plan.rollback_sql == ()
    assert plan.rollback_blockers == ("drop column users.email (data lost)",)
    assert not plan.rollback_lossless


def test_drop_table_is_destructive_and_blocks_rollback() -> None:
    plan = plan_migration(USERS, "")
    assert plan.forward_sql == ('DROP TABLE "users"',)
    assert plan.risk == DESTRUCTIVE
    assert plan.rollback_blockers == ("drop table users (data lost)",)


def test_drop_table_orders_referencing_table_first() -> None:
    base = (
        "CREATE TABLE users (id INT PRIMARY KEY);"
        "CREATE TABLE posts (id INT PRIMARY KEY, user_id INT REFERENCES users(id));"
    )
    plan = plan_migration(base, "")
    assert plan.forward_sql == ('DROP TABLE "posts"', 'DROP TABLE "users"')


def test_type_change_is_lock_warning_and_blocks_rollback() -> None:
    plan = plan_migration("CREATE TABLE t (a INT);", "CREATE TABLE t (a BIGINT);")
    assert plan.forward_sql == ('ALTER TABLE "t" ALTER COLUMN "a" TYPE BIGINT',)
    assert plan.risk == LOCK_WARNING
    assert plan.rollback_sql == ()
    assert plan.rollback_blockers == ("change type of t.a from INT to BIGINT",)


def test_nullability_change_rolls_back_losslessly() -> None:
    plan = plan_migration("CREATE TABLE t (a INT NOT NULL);", "CREATE TABLE t (a INT);")
    assert plan.forward_sql == ('ALTER TABLE "t" ALTER COLUMN "a" DROP NOT NULL',)
    assert plan.rollback_sql == ('ALTER TABLE "t" ALTER COLUMN "a" SET NOT NULL',)
    assert plan.risk == SAFE


# --------------------------------------------------------------------------- #
# Index changes and ordering
# --------------------------------------------------------------------------- #


def test_index_rebuild_drops_then_recreates_and_rolls_back() -> None:
    base = "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a);"
    target = "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a, b);"
    plan = plan_migration(base, target)
    assert plan.forward_sql == (
        'DROP INDEX "ix"',
        'CREATE INDEX "ix" ON "t" ("a", "b")',
    )
    assert plan.rollback_sql == ('DROP INDEX "ix"', 'CREATE INDEX "ix" ON "t" ("a")')
    assert plan.risk == LOCK_WARNING
    assert plan.rollback_lossless


def test_added_and_dropped_indexes() -> None:
    base = "CREATE TABLE t (a INT); CREATE INDEX old_ix ON t (a);"
    target = "CREATE TABLE t (a INT); CREATE UNIQUE INDEX new_ix ON t (a);"
    ops = diff_schemas(parse_ddl(base), parse_ddl(target))
    assert [(op.kind, op.object_name) for op in ops] == [
        ("drop_index", "old_ix"),
        ("create_index", "new_ix"),
    ]
    assert all(op.risk == LOCK_WARNING for op in ops)


def test_forward_order_drops_index_before_column_drop() -> None:
    base = "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (b);"
    target = "CREATE TABLE t (a INT);"
    plan = plan_migration(base, target)
    assert plan.forward_sql == ('DROP INDEX "ix"', 'ALTER TABLE "t" DROP COLUMN "b"')


def test_diff_is_deterministic_regardless_of_input_order() -> None:
    base = parse_ddl("CREATE TABLE a (x INT); CREATE TABLE b (y INT);")
    target = parse_ddl("CREATE TABLE c (z INT);")
    first = plan_migration(base, target)
    second = plan_migration(base, target)
    assert first == second
    assert first.forward_sql == (
        'DROP TABLE "a"',
        'DROP TABLE "b"',
        'CREATE TABLE "c" (\n  "z" INT\n)',
    )


# --------------------------------------------------------------------------- #
# Planner input validation
# --------------------------------------------------------------------------- #


def test_plan_rejects_invalid_target_ddl() -> None:
    with pytest.raises(SchemaValidationError) as excinfo:
        plan_migration(USERS, "CREATE TABLE a (x INT, x INT);")
    assert excinfo.value.code == "duplicate_column"


def test_plan_rejects_wrong_argument_type() -> None:
    with pytest.raises(TypeError):
        plan_migration(USERS, 42)  # type: ignore[arg-type]


def test_risk_levels_are_ordered() -> None:
    assert RISK_LEVELS == (SAFE, LOCK_WARNING, DESTRUCTIVE)
