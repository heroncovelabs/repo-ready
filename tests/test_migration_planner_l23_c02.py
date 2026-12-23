"""Tests for the SQL schema model and migration planner."""

from __future__ import annotations

import pytest

from repo_ready.migration_planner_l23_c02 import (
    RISK_DESTRUCTIVE,
    RISK_LOCK_WARNING,
    RISK_SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    Schema,
    SchemaParseError,
    SchemaValidationError,
    parse_schema,
)

USERS = "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL);"


# --------------------------------------------------------------------------- #
# Parser and model
# --------------------------------------------------------------------------- #


def test_parse_normalizes_bare_identifiers_and_types():
    schema = parse_schema("create table Users (ID int, Name  varchar(10) not null)")
    table = schema.table("users")
    assert table is not None
    assert [c.name for c in table.columns] == ["id", "name"]
    assert table.columns[0].type == "INT"
    assert table.columns[1].type == "VARCHAR(10)"
    assert table.columns[1].nullable is False


def test_parse_quoted_identifier_keeps_case():
    schema = parse_schema('CREATE TABLE "Users" ("Id" INT)')
    assert schema.table("Users") is not None
    assert schema.table("Users").column("Id") is not None


def test_parse_primary_key_marks_column_not_null():
    table = parse_schema(USERS).table("users")
    assert table.primary_key == ("id",)
    assert table.column("id").primary_key is True
    assert table.column("id").nullable is False
    assert table.column("email").nullable is False


def test_parse_index_and_comments():
    sql = """
    -- a comment
    CREATE TABLE t (a INT, b INT); /* block */
    CREATE UNIQUE INDEX ix_t_a ON t (a);
    """
    schema = parse_schema(sql)
    index = schema.table("t").indexes[0]
    assert index.name == "ix_t_a"
    assert index.columns == ("a",)
    assert index.unique is True
    assert schema.indexes == (index,)


def test_parse_empty_text_gives_empty_schema():
    assert parse_schema("   ") == Schema(())


def test_parse_rejects_non_string():
    with pytest.raises(TypeError):
        parse_schema(None)  # type: ignore[arg-type]


def test_parse_rejects_unsupported_statement():
    with pytest.raises(SchemaParseError):
        parse_schema("DROP TABLE users")


def test_parse_rejects_unbalanced_parenthesis():
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t (a INT")


def test_parse_rejects_table_without_columns():
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t ()")


def test_parse_rejects_duplicate_table():
    with pytest.raises(SchemaValidationError):
        parse_schema("CREATE TABLE t (a INT); CREATE TABLE T (b INT)")


def test_parse_rejects_duplicate_column():
    with pytest.raises(SchemaValidationError):
        parse_schema("CREATE TABLE t (a INT, A TEXT)")


def test_parse_rejects_duplicate_index():
    sql = "CREATE TABLE t (a INT); CREATE INDEX ix ON t (a); CREATE INDEX ix ON t (a)"
    with pytest.raises(SchemaValidationError):
        parse_schema(sql)


def test_parse_rejects_index_on_unknown_table():
    with pytest.raises(SchemaValidationError):
        parse_schema("CREATE TABLE t (a INT); CREATE INDEX ix ON missing (a)")


def test_parse_rejects_index_on_unknown_column():
    with pytest.raises(SchemaValidationError):
        parse_schema("CREATE TABLE t (a INT); CREATE INDEX ix ON t (zzz)")


def test_parse_rejects_foreign_key_to_unknown_table():
    sql = "CREATE TABLE orders (id INT, user_id INT REFERENCES users(id))"
    with pytest.raises(SchemaValidationError):
        parse_schema(sql)


def test_parse_rejects_foreign_key_to_unknown_column():
    sql = "CREATE TABLE users (id INT); CREATE TABLE orders (user_id INT REFERENCES users(nope))"
    with pytest.raises(SchemaValidationError):
        parse_schema(sql)


def test_parse_rejects_table_level_foreign_key_to_unknown_table():
    sql = "CREATE TABLE orders (user_id INT, FOREIGN KEY (user_id) REFERENCES users (id))"
    with pytest.raises(SchemaValidationError):
        parse_schema(sql)


# --------------------------------------------------------------------------- #
# Diff and planning
# --------------------------------------------------------------------------- #


def test_identical_schemas_give_empty_safe_plan():
    plan = plan_migration(USERS, USERS)
    assert plan.is_empty
    assert plan.operations == ()
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()
    assert plan.max_risk == RISK_SAFE
    assert plan.rollback_lossless is True


def test_add_nullable_column_is_safe_and_reversible():
    plan = plan_migration("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT, age INT)")
    assert len(plan.operations) == 1
    op = plan.operations[0]
    assert op.kind == "add_column"
    assert op.risk == RISK_SAFE
    assert plan.forward_sql == ('ALTER TABLE "t" ADD COLUMN "age" INT',)
    assert plan.rollback_sql == ('ALTER TABLE "t" DROP COLUMN "age"',)
    assert plan.rollback_lossless is True
    assert plan.max_risk == RISK_SAFE


def test_add_not_null_column_without_default_is_lock_warning():
    plan = plan_migration("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT, age INT NOT NULL)")
    assert plan.operations[0].risk == RISK_LOCK_WARNING
    assert plan.max_risk == RISK_LOCK_WARNING


def test_add_not_null_column_with_default_is_safe():
    plan = plan_migration("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT, age INT NOT NULL DEFAULT 0)")
    assert plan.operations[0].risk == RISK_SAFE
    assert plan.forward_sql == ('ALTER TABLE "t" ADD COLUMN "age" INT NOT NULL DEFAULT 0',)


def test_drop_column_is_destructive_and_not_lossless():
    plan = plan_migration("CREATE TABLE t (a INT, b INT)", "CREATE TABLE t (a INT)")
    op = plan.operations[0]
    assert op.kind == "drop_column"
    assert op.risk == RISK_DESTRUCTIVE
    assert op.rollback_sql == ()
    assert op.rollback_lossless is False
    assert plan.forward_sql == ('ALTER TABLE "t" DROP COLUMN "b"',)
    assert plan.rollback_sql == ()
    assert plan.rollback_lossless is False
    assert plan.max_risk == RISK_DESTRUCTIVE


def test_drop_table_is_destructive():
    plan = plan_migration("CREATE TABLE t (a INT)", "")
    assert plan.operations[0].kind == "drop_table"
    assert plan.forward_sql == ('DROP TABLE "t"',)
    assert plan.rollback_lossless is False
    assert plan.max_risk == RISK_DESTRUCTIVE


def test_add_table_renders_create_and_rolls_back_with_drop():
    plan = plan_migration("", "CREATE TABLE t (id INT PRIMARY KEY, name TEXT)")
    assert plan.operations[0].kind == "add_table"
    assert plan.operations[0].risk == RISK_SAFE
    assert plan.forward_sql == ('CREATE TABLE "t" ("id" INT NOT NULL, "name" TEXT, PRIMARY KEY ("id"))',)
    assert plan.rollback_sql == ('DROP TABLE "t"',)
    assert plan.rollback_lossless is True


def test_type_change_is_lock_warning_and_not_lossless():
    plan = plan_migration("CREATE TABLE t (a INT)", "CREATE TABLE t (a BIGINT)")
    op = plan.operations[0]
    assert op.kind == "alter_column_type"
    assert op.risk == RISK_LOCK_WARNING
    assert plan.forward_sql == ('ALTER TABLE "t" ALTER COLUMN "a" TYPE BIGINT',)
    assert plan.rollback_sql == ()
    assert plan.rollback_lossless is False


def test_set_not_null_is_lock_warning_and_reversible():
    plan = plan_migration("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT NOT NULL)")
    op = plan.operations[0]
    assert op.kind == "alter_column_nullability"
    assert op.risk == RISK_LOCK_WARNING
    assert plan.forward_sql == ('ALTER TABLE "t" ALTER COLUMN "a" SET NOT NULL',)
    assert plan.rollback_sql == ('ALTER TABLE "t" ALTER COLUMN "a" DROP NOT NULL',)
    assert plan.rollback_lossless is True


def test_drop_not_null_is_safe():
    plan = plan_migration("CREATE TABLE t (a INT NOT NULL)", "CREATE TABLE t (a INT)")
    assert plan.operations[0].risk == RISK_SAFE
    assert plan.forward_sql == ('ALTER TABLE "t" ALTER COLUMN "a" DROP NOT NULL',)


def test_index_rebuild_drops_then_creates_and_rolls_back_in_reverse():
    base = "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a);"
    target = "CREATE TABLE t (a INT, b INT); CREATE INDEX ix ON t (a, b);"
    plan = plan_migration(base, target)
    assert [op.kind for op in plan.operations] == ["drop_index", "add_index"]
    assert plan.forward_sql == (
        'DROP INDEX "ix"',
        'CREATE INDEX "ix" ON "t" ("a", "b")',
    )
    assert plan.rollback_sql == (
        'DROP INDEX "ix"',
        'CREATE INDEX "ix" ON "t" ("a")',
    )
    assert plan.rollback_lossless is True
    assert plan.max_risk == RISK_LOCK_WARNING


def test_add_and_drop_index():
    base = "CREATE TABLE t (a INT)"
    target = "CREATE TABLE t (a INT); CREATE UNIQUE INDEX ux ON t (a)"
    plan = plan_migration(base, target)
    assert plan.forward_sql == ('CREATE UNIQUE INDEX "ux" ON "t" ("a")',)
    assert plan.rollback_sql == ('DROP INDEX "ux"',)
    back = plan_migration(target, base)
    assert back.forward_sql == ('DROP INDEX "ux"',)
    assert back.rollback_sql == ('CREATE UNIQUE INDEX "ux" ON "t" ("a")',)
    assert back.max_risk == RISK_SAFE


def test_add_foreign_key_is_rendered_and_reversible():
    base = "CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE orders (id INT PRIMARY KEY, user_id INT);"
    target = (
        "CREATE TABLE users (id INT PRIMARY KEY); "
        "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users(id));"
    )
    plan = plan_migration(base, target)
    assert plan.forward_sql == (
        'ALTER TABLE "orders" ADD CONSTRAINT "fk_orders_user_id_users" '
        'FOREIGN KEY ("user_id") REFERENCES "users" ("id")',
    )
    assert plan.rollback_sql == ('ALTER TABLE "orders" DROP CONSTRAINT "fk_orders_user_id_users"',)
    assert plan.max_risk == RISK_LOCK_WARNING


def test_new_table_is_created_before_its_foreign_key_is_added():
    base = "CREATE TABLE users (id INT PRIMARY KEY)"
    target = (
        "CREATE TABLE users (id INT PRIMARY KEY); "
        "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users(id))"
    )
    plan = plan_migration(base, target)
    assert plan.forward_sql[0].startswith('CREATE TABLE "orders"')
    assert plan.forward_sql[1].startswith('ALTER TABLE "orders" ADD CONSTRAINT')


def test_drops_run_before_adds_and_rollback_reverses_order():
    base = "CREATE TABLE old_t (a INT); CREATE TABLE t (a INT, b INT)"
    target = "CREATE TABLE t (a INT, c INT)"
    plan = plan_migration(base, target)
    kinds = [op.kind for op in plan.operations]
    assert kinds == ["drop_table", "drop_column", "add_column"]
    assert plan.rollback_sql == ('ALTER TABLE "t" DROP COLUMN "c"',)


def test_plan_is_deterministic_regardless_of_statement_order():
    base = "CREATE TABLE a (x INT); CREATE TABLE b (y INT)"
    target_one = "CREATE TABLE a (x INT, z INT); CREATE TABLE b (y INT); CREATE TABLE c (q INT)"
    target_two = "CREATE TABLE c (q INT); CREATE TABLE b (y INT); CREATE TABLE a (z INT, x INT)"
    first = plan_migration(base, target_one)
    assert first == plan_migration(base, target_one)
    assert plan_migration(base, target_two).forward_sql == first.forward_sql


def test_diff_schemas_accepts_schema_objects_and_rejects_others():
    base = parse_schema("CREATE TABLE t (a INT)")
    target = parse_schema("CREATE TABLE t (a INT, b INT)")
    pairs = diff_schemas(base, target)
    assert [op.kind for _, op in pairs] == ["add_column"]
    with pytest.raises(TypeError):
        diff_schemas(base, "CREATE TABLE t (a INT)")  # type: ignore[arg-type]


def test_plan_rejects_wrong_argument_type():
    with pytest.raises(TypeError):
        plan_migration(123, USERS)  # type: ignore[arg-type]


def test_plan_propagates_validation_errors_from_ddl_text():
    with pytest.raises(SchemaValidationError):
        plan_migration(USERS, "CREATE TABLE t (a INT, a INT)")
