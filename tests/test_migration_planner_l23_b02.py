import pytest

from repo_ready.migration_planner_l23_b02 import plan_migration
from repo_ready.sql_schema_model_l23_b02 import (
    Column,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    build_schema,
    parse_ddl,
)

BASE = """
CREATE TABLE users (id INTEGER NOT NULL PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, age INT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users (id), total DECIMAL(10, 2));
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def test_parse_normalizes_identifiers_types_and_keys():
    schema = parse_ddl(BASE)
    assert [t.name for t in schema.tables] == ["orders", "users"]
    users = schema.table("users")
    assert users.primary_key == ("id",)
    assert users.column("id") == Column("id", "INTEGER", False)
    assert users.column("email").type == "VARCHAR(255)"
    assert users.column("age").nullable is True
    orders = schema.table("orders")
    assert orders.column("total").type == "DECIMAL(10,2)"
    assert orders.foreign_keys[0].ref_table == "users"
    names = [i.name for i in orders.indexes]
    assert names == ["orders_user_idx"]


def test_unique_constraint_becomes_unique_index():
    schema = parse_ddl(BASE)
    users = schema.table("users")
    assert users.indexes == (Index("users_email_key", "users", ("email",), True),)


def test_comments_and_case_are_ignored():
    schema = parse_ddl("-- note\nCreate Table \"Items\" (ID int not null); -- trailing")
    assert schema.table("items").column("id") == Column("id", "INT", False)


def test_parse_is_deterministic():
    assert parse_ddl(BASE) == parse_ddl(BASE)


def test_additive_changes_are_safe_except_not_null_and_fk():
    target = BASE + """
    CREATE TABLE audit (id INT PRIMARY KEY, note TEXT);
    """
    plan = plan_migration(BASE, target.replace("age INT", "age INT, nick TEXT"))
    kinds = [(op["kind"], op["risk"]) for op in plan["operations"]]
    assert ("create_table", "safe") in kinds
    assert ("add_column", "safe") in kinds
    assert plan["fully_reversible"] is True
    assert plan["summary"]["destructive"] == 0
    assert plan["summary"]["max_risk"] == "safe"


def test_new_not_null_column_is_lock_warning():
    target = BASE.replace("age INT", "age INT, score INT NOT NULL")
    plan = plan_migration(BASE, target)
    ops = [op for op in plan["operations"] if op["kind"] == "add_column"]
    assert len(ops) == 1
    assert ops[0]["risk"] == "lock_warning"
    assert ops[0]["forward_sql"] == 'ALTER TABLE "users" ADD COLUMN "score" INT NOT NULL'
    assert ops[0]["rollback_sql"] == 'ALTER TABLE "users" DROP COLUMN "score"'


def test_destructive_column_drop_has_no_rollback():
    target = BASE.replace(", age INT", "")
    plan = plan_migration(BASE, target)
    drop = next(op for op in plan["operations"] if op["kind"] == "drop_column")
    assert drop["risk"] == "destructive"
    assert drop["rollback_sql"] is None
    assert drop["forward_sql"] == 'ALTER TABLE "users" DROP COLUMN "age"'
    assert plan["fully_reversible"] is False
    assert plan["irreversible"] == [plan["operations"].index(drop)]
    assert plan["summary"]["destructive"] == 1
    assert plan["summary"]["max_risk"] == "destructive"


def test_type_change_is_destructive_and_irreversible():
    target = BASE.replace("age INT", "age BIGINT")
    plan = plan_migration(BASE, target)
    op = next(op for op in plan["operations"] if op["kind"] == "alter_column")
    assert op["risk"] == "destructive"
    assert op["rollback_sql"] is None
    assert op["forward_sql"] == 'ALTER TABLE "users" ALTER COLUMN "age" TYPE BIGINT'


def test_tightening_to_not_null_is_lock_warning_with_reversible_rollback():
    target = BASE.replace("age INT", "age INT NOT NULL")
    plan = plan_migration(BASE, target)
    op = next(op for op in plan["operations"] if op["kind"] == "alter_column")
    assert op["risk"] == "lock_warning"
    assert op["forward_sql"] == 'ALTER TABLE "users" ALTER COLUMN "age" SET NOT NULL'
    assert op["rollback_sql"] == 'ALTER TABLE "users" ALTER COLUMN "age" DROP NOT NULL'


def test_index_rebuild_drops_then_creates():
    target = BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id);")
    plan = plan_migration(BASE, target)
    kinds = [op["kind"] for op in plan["operations"]]
    assert kinds == ["drop_index", "create_index"]
    drop, create = plan["operations"]
    assert drop["forward_sql"] == 'DROP INDEX "orders_user_idx"'
    assert drop["rollback_sql"] == 'CREATE INDEX "orders_user_idx" ON "orders" ("user_id")'
    assert create["forward_sql"] == 'CREATE UNIQUE INDEX "orders_user_idx" ON "orders" ("user_id")'
    assert create["risk"] == "lock_warning"
    assert "rebuild" in create["reason"]


def test_index_drop_and_add_are_planned():
    target = BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", "CREATE INDEX orders_total_idx ON orders (total);")
    plan = plan_migration(BASE, target)
    by_kind = {(op["kind"], op["name"]) for op in plan["operations"]}
    assert ("drop_index", "orders_user_idx") in by_kind
    assert ("create_index", "orders_total_idx") in by_kind


def test_rollback_runs_in_reverse_and_skips_irreversible():
    target = BASE.replace("age INT", "age BIGINT").replace("total DECIMAL(10, 2)", "total DECIMAL(10, 2), note TEXT")
    plan = plan_migration(BASE, target)
    assert [op["kind"] for op in plan["operations"]] == ["add_column", "alter_column"]
    assert plan["forward_sql"] == [
        'ALTER TABLE "orders" ADD COLUMN "note" TEXT',
        'ALTER TABLE "users" ALTER COLUMN "age" TYPE BIGINT',
    ]
    assert plan["rollback_sql"] == ['ALTER TABLE "orders" DROP COLUMN "note"']
    assert plan["irreversible"] == [1]
    assert plan["summary"]["reversible"] == 1


def test_forward_order_respects_dependencies():
    target = """
    CREATE TABLE users (id INTEGER PRIMARY KEY);
    CREATE TABLE shops (id INTEGER PRIMARY KEY, owner INTEGER REFERENCES users (id));
    """
    plan = plan_migration("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT);", target)
    assert [op["kind"] for op in plan["operations"]] == ["create_table", "drop_column", "add_foreign_key"]
    assert plan["operations"][2]["name"] == "fk_shops_owner__users"
    assert plan["operations"][2]["risk"] == "lock_warning"


def test_drop_table_is_destructive_and_irreversible():
    target = "CREATE TABLE users (id INTEGER NOT NULL PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, age INT);"
    plan = plan_migration(BASE, target)
    assert [op["kind"] for op in plan["operations"]] == ["drop_table"]
    drop = plan["operations"][0]
    assert drop["table"] == "orders"
    assert drop["risk"] == "destructive"
    assert drop["forward_sql"] == 'DROP TABLE "orders"'
    assert drop["rollback_sql"] is None
    assert plan["fully_reversible"] is False


def test_identical_schemas_produce_no_operations():
    plan = plan_migration(BASE, BASE)
    assert plan["operations"] == []
    assert plan["forward_sql"] == []
    assert plan["rollback_sql"] == []
    assert plan["fully_reversible"] is True
    assert plan["summary"]["max_risk"] is None
    assert plan["summary"]["operations"] == 0


def test_plan_accepts_schema_objects():
    schema = parse_ddl("CREATE TABLE a (id INT PRIMARY KEY)")
    plan = plan_migration(Schema(), schema)
    assert plan["summary"]["safe"] == 1


def test_duplicate_table_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT); CREATE TABLE A (id INT);")
    assert info.value.code == "duplicate_table"


def test_duplicate_column_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT, ID TEXT)")
    assert info.value.code == "duplicate_column"


def test_duplicate_index_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT, n INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (n);")
    assert info.value.code == "duplicate_index"


def test_foreign_key_to_unknown_table_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES missing (id))")
    assert info.value.code == "invalid_foreign_key"


def test_foreign_key_to_unknown_column_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT PRIMARY KEY); CREATE TABLE b (a_id INT REFERENCES a (nope))")
    assert info.value.code == "invalid_foreign_key"


def test_foreign_key_to_non_unique_column_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT PRIMARY KEY, code TEXT); CREATE TABLE b (a_code TEXT REFERENCES a (code))")
    assert info.value.code == "invalid_foreign_key"


def test_foreign_key_to_unique_column_is_accepted():
    schema = parse_ddl("CREATE TABLE a (id INT PRIMARY KEY, code TEXT UNIQUE); CREATE TABLE b (a_code TEXT REFERENCES a (code))")
    assert schema.table("b").foreign_keys[0].ref_columns == ("code",)


def test_index_on_unknown_column_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT); CREATE INDEX i ON a (missing)")
    assert info.value.code == "invalid_index"


def test_primary_key_on_unknown_column_is_rejected():
    with pytest.raises(SchemaValidationError) as info:
        parse_ddl("CREATE TABLE a (id INT, PRIMARY KEY (nope))")
    assert info.value.code == "invalid_primary_key"


def test_malformed_ddl_is_parse_error():
    for bad in ["DROP TABLE a", "CREATE TABLE a ()", "CREATE TABLE a (id INT", "CREATE TABLE a (id)"]:
        with pytest.raises(SchemaValidationError) as info:
            parse_ddl(bad)
        assert info.value.code == "parse_error"


def test_non_string_input_is_type_error():
    with pytest.raises(TypeError):
        parse_ddl(None)
    with pytest.raises(TypeError):
        plan_migration(42, "")


def test_hand_built_schema_with_duplicates_fails_closed():
    table = Table("a", (Column("id", "INT"),))
    with pytest.raises(SchemaValidationError) as info:
        build_schema([table, table])
    assert info.value.code == "duplicate_table"
