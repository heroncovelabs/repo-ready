"""Tests for the SQL schema model and migration planner."""

from __future__ import annotations

import pytest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    Schema,
    SchemaValidationError,
    parse_schema,
)


BASE_DDL = """
CREATE TABLE users (
    id INTEGER NOT NULL PRIMARY KEY,
    email TEXT NOT NULL,
    legacy VARCHAR(20)
);
CREATE INDEX idx_users_email ON users (email);
"""

TARGET_DDL = """
CREATE TABLE users (
    id INTEGER NOT NULL PRIMARY KEY,
    email TEXT NOT NULL,
    nickname TEXT
);
CREATE TABLE posts (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (id)
);
CREATE UNIQUE INDEX idx_users_email ON users (email, nickname);
"""


# ---------------------------------------------------------------------------
# Parsing and normalization
# ---------------------------------------------------------------------------

def test_parse_normalizes_identifiers_and_types():
    schema = parse_schema('-- header\nCREATE TABLE "Users" (ID integer   not null, amt NUMERIC(10, 2) NOT NULL DEFAULT 0)')
    table = schema.table("users")
    assert table is not None
    assert [c.name for c in table.columns] == ["id", "amt"]
    assert table.column("id").type == "INTEGER"
    assert table.column("id").nullable is False
    assert table.column("amt").type == "NUMERIC(10, 2)"
    assert table.column("amt").default == "0"


def test_parse_collects_keys_and_indexes():
    schema = parse_schema(TARGET_DDL)
    assert [t.name for t in schema.tables] == ["users", "posts"]
    posts = schema.table("posts")
    assert posts.primary_key == ("id",)
    assert posts.foreign_keys[0].columns == ("user_id",)
    assert posts.foreign_keys[0].ref_table == "users"
    assert posts.foreign_keys[0].ref_columns == ("id",)
    assert schema.indexes[0].name == "idx_users_email"
    assert schema.indexes[0].unique is True
    assert schema.indexes[0].columns == ("email", "nickname")


def test_parse_empty_text_gives_empty_schema():
    assert parse_schema("") == Schema()
    assert parse_schema("  ;  ") == Schema()


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_schema(None)


def test_parse_rejects_unsupported_statement():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("DROP TABLE a")
    assert exc.value.code == "unsupported_statement"


def test_parse_rejects_unbalanced_parenthesis():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (id INTEGER")
    assert exc.value.code == "syntax_error"


def test_parse_rejects_table_without_columns():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (PRIMARY KEY (id))")
    assert exc.value.code == "syntax_error"


# ---------------------------------------------------------------------------
# Validation errors (fail closed)
# ---------------------------------------------------------------------------

def test_duplicate_table_is_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (id INTEGER); CREATE TABLE a (id INTEGER)")
    assert exc.value.code == "duplicate_table"


def test_duplicate_column_is_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (id INTEGER, ID TEXT)")
    assert exc.value.code == "duplicate_column"


def test_duplicate_index_is_rejected():
    ddl = "CREATE TABLE a (id INTEGER); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id)"
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema(ddl)
    assert exc.value.code == "duplicate_index"


def test_foreign_key_to_unknown_table_is_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (id INTEGER REFERENCES nope (id))")
    assert exc.value.code == "invalid_foreign_key"


def test_foreign_key_to_unknown_column_is_rejected():
    ddl = (
        "CREATE TABLE b (id INTEGER PRIMARY KEY);"
        "CREATE TABLE a (id INTEGER, x INTEGER, FOREIGN KEY (x) REFERENCES b (missing))"
    )
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema(ddl)
    assert exc.value.code == "invalid_foreign_key"


def test_foreign_key_column_count_mismatch_is_rejected():
    ddl = (
        "CREATE TABLE b (id INTEGER PRIMARY KEY, k INTEGER);"
        "CREATE TABLE a (x INTEGER, y INTEGER, FOREIGN KEY (x, y) REFERENCES b (id))"
    )
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema(ddl)
    assert exc.value.code == "invalid_foreign_key"


def test_index_on_unknown_column_is_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE TABLE a (id INTEGER); CREATE INDEX i ON a (nope)")
    assert exc.value.code == "invalid_index"


def test_index_on_unknown_table_is_rejected():
    with pytest.raises(SchemaValidationError) as exc:
        parse_schema("CREATE INDEX i ON ghost (id)")
    assert exc.value.code == "invalid_index"


def test_error_code_must_be_known():
    with pytest.raises(ValueError):
        SchemaValidationError("made_up", "x")


# ---------------------------------------------------------------------------
# Diff and planning: additive changes
# ---------------------------------------------------------------------------

def test_identical_schemas_give_empty_safe_plan():
    plan = plan_migration(BASE_DDL, BASE_DDL)
    assert plan.is_empty
    assert plan.risk == SAFE
    assert plan.reversible is True
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()


def test_additive_changes_are_ordered_and_classified():
    plan = plan_migration(BASE_DDL, TARGET_DDL)
    kinds = [op.kind for op in plan.operations]
    assert kinds == [
        "create_table",
        "add_column",
        "drop_index",
        "create_index",
        "drop_column",
    ]
    create = plan.operations[0]
    assert create.table == "posts"
    assert create.risk == SAFE
    assert create.forward_sql == (
        'CREATE TABLE "posts" ("id" INTEGER NOT NULL, "user_id" INTEGER NOT NULL, '
        'PRIMARY KEY ("id"), FOREIGN KEY ("user_id") REFERENCES "users" ("id"))'
    )
    add = plan.operations[1]
    assert add.risk == SAFE
    assert add.forward_sql == 'ALTER TABLE "users" ADD COLUMN "nickname" TEXT'
    assert add.rollback_sql == 'ALTER TABLE "users" DROP COLUMN "nickname"'


def test_not_null_column_without_default_is_lock_warning():
    base = "CREATE TABLE t (id INTEGER)"
    target = "CREATE TABLE t (id INTEGER, code TEXT NOT NULL)"
    plan = plan_migration(base, target)
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert op.kind == "add_column"
    assert op.risk == LOCK_WARNING
    assert op.forward_sql == 'ALTER TABLE "t" ADD COLUMN "code" TEXT NOT NULL'
    assert op.rollback_sql == 'ALTER TABLE "t" DROP COLUMN "code"'
    assert plan.risk == LOCK_WARNING
    assert plan.reversible is True


def test_nullable_column_with_default_is_safe():
    base = "CREATE TABLE t (id INTEGER)"
    target = "CREATE TABLE t (id INTEGER, code TEXT NOT NULL DEFAULT 'x')"
    plan = plan_migration(base, target)
    assert plan.operations[0].risk == SAFE


# ---------------------------------------------------------------------------
# Destructive changes
# ---------------------------------------------------------------------------

def test_dropping_column_is_destructive_and_not_reversible():
    base = "CREATE TABLE t (id INTEGER, legacy VARCHAR(20))"
    target = "CREATE TABLE t (id INTEGER)"
    plan = plan_migration(base, target)
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert op.kind == "drop_column"
    assert op.risk == DESTRUCTIVE
    assert op.reversible is False
    assert op.forward_sql == 'ALTER TABLE "t" DROP COLUMN "legacy"'
    assert op.rollback_sql is None
    assert plan.risk == DESTRUCTIVE
    assert plan.reversible is False
    assert plan.rollback_sql == ()


def test_dropping_table_is_destructive():
    plan = plan_migration("CREATE TABLE a (id INTEGER)", "")
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert op.kind == "drop_table"
    assert op.risk == DESTRUCTIVE
    assert op.forward_sql == 'DROP TABLE "a"'
    assert op.rollback_sql is None


def test_type_change_is_lock_warning_and_not_reversible():
    plan = plan_migration("CREATE TABLE t (a INTEGER)", "CREATE TABLE t (a BIGINT)")
    op = plan.operations[0]
    assert op.kind == "alter_column_type"
    assert op.risk == LOCK_WARNING
    assert op.forward_sql == 'ALTER TABLE "t" ALTER COLUMN "a" TYPE BIGINT'
    assert op.reversible is False
    assert op.rollback_sql is None


# ---------------------------------------------------------------------------
# Index rebuilds
# ---------------------------------------------------------------------------

def test_changed_index_is_rebuilt_drop_then_create():
    base = "CREATE TABLE t (a INTEGER, b INTEGER); CREATE INDEX ia ON t (a)"
    target = "CREATE TABLE t (a INTEGER, b INTEGER); CREATE UNIQUE INDEX ia ON t (a)"
    plan = plan_migration(base, target)
    assert [op.kind for op in plan.operations] == ["drop_index", "create_index"]
    assert plan.operations[0].risk == SAFE
    assert plan.operations[1].risk == LOCK_WARNING
    assert plan.forward_sql == (
        'DROP INDEX "ia"',
        'CREATE UNIQUE INDEX "ia" ON "t" ("a")',
    )
    assert plan.risk == LOCK_WARNING
    assert plan.reversible is True


def test_dropped_index_is_safe_and_reversible():
    base = "CREATE TABLE t (a INTEGER); CREATE INDEX ia ON t (a)"
    plan = plan_migration(base, "CREATE TABLE t (a INTEGER)")
    op = plan.operations[0]
    assert op.kind == "drop_index"
    assert op.risk == SAFE
    assert op.rollback_sql == 'CREATE INDEX "ia" ON "t" ("a")'


# ---------------------------------------------------------------------------
# Rollback generation
# ---------------------------------------------------------------------------

def test_rollback_is_reverse_order_of_reversible_forward_steps():
    plan = plan_migration(BASE_DDL, TARGET_DDL)
    assert plan.reversible is False
    assert plan.rollback_sql == (
        'DROP INDEX "idx_users_email"',
        'CREATE INDEX "idx_users_email" ON "users" ("email")',
        'ALTER TABLE "users" DROP COLUMN "nickname"',
        'DROP TABLE "posts"',
    )


def test_fully_reversible_plan_has_full_rollback():
    plan = plan_migration("CREATE TABLE t (id INTEGER)",
                          "CREATE TABLE t (id INTEGER, note TEXT)")
    assert plan.reversible is True
    assert plan.rollback_sql == ('ALTER TABLE "t" DROP COLUMN "note"',)


def test_create_table_dependencies_come_first():
    ddl = (
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users (id));"
        "CREATE TABLE users (id INTEGER PRIMARY KEY)"
    )
    plan = plan_migration("", ddl)
    assert [op.table for op in plan.operations] == ["users", "posts"]
    assert plan.forward_sql[0] == 'CREATE TABLE "users" ("id" INTEGER NOT NULL, PRIMARY KEY ("id"))'


def test_plan_is_deterministic_regardless_of_statement_order():
    reordered = (
        "CREATE UNIQUE INDEX idx_users_email ON users (email, nickname);"
        "CREATE TABLE posts (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users (id));"
        "CREATE TABLE users (id INTEGER NOT NULL PRIMARY KEY, email TEXT NOT NULL, nickname TEXT);"
    )
    assert plan_migration(BASE_DDL, TARGET_DDL).to_dict() == plan_migration(BASE_DDL, reordered).to_dict()


def test_plan_accepts_schema_objects_and_rejects_wrong_types():
    assert plan_migration(parse_schema(BASE_DDL), parse_schema(BASE_DDL)).is_empty
    with pytest.raises(TypeError):
        plan_migration(42, "")
