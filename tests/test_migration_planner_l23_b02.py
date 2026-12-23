import pytest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    DuplicateNameError,
    InvalidForeignKeyError,
    SchemaError,
    SchemaParseError,
    parse_schema,
)

USERS = "CREATE TABLE users (id integer PRIMARY KEY, email text NOT NULL);"


def test_parse_normalizes_tables_columns_and_indexes():
    schema = parse_schema(
        '-- comment\nCREATE TABLE "Users" (id INTEGER PRIMARY KEY, email  TEXT NOT NULL UNIQUE);\n'
        "CREATE INDEX idx_email ON users (email);"
    )
    users = schema.tables["users"]
    assert [c.name for c in users.columns] == ["id", "email"]
    assert users.columns[0].type == "integer"
    assert users.columns[0].nullable is False
    assert users.primary_key == ("id",)
    assert users.columns[1].type == "text"
    assert users.columns[1].nullable is False
    assert schema.indexes["users_email_key"].unique is True
    assert schema.indexes["idx_email"].columns == ("email",)


def test_additive_nullable_column_is_safe_and_reversible():
    plan = plan_migration(USERS, USERS.replace("email text NOT NULL", "email text NOT NULL, nick text"))
    assert plan.forward_sql == ("ALTER TABLE users ADD COLUMN nick text",)
    assert plan.rollback_sql == ("ALTER TABLE users DROP COLUMN nick",)
    assert plan.reversible is True
    assert plan.risk == SAFE
    assert plan.operations[0].kind == "add_column"
    assert plan.operations[0].target == "users.nick"


def test_not_null_column_without_default_is_lock_warning():
    plan = plan_migration(USERS, "CREATE TABLE users (id integer PRIMARY KEY, email text NOT NULL, age integer NOT NULL);")
    assert plan.risk == LOCK_WARNING
    assert plan.operations[0].risk == LOCK_WARNING
    assert plan.forward_sql == ("ALTER TABLE users ADD COLUMN age integer NOT NULL",)
    assert plan.reversible is True


def test_dropping_column_is_destructive_and_not_reversible():
    plan = plan_migration(USERS, "CREATE TABLE users (id integer PRIMARY KEY);")
    assert plan.forward_sql == ("ALTER TABLE users DROP COLUMN email",)
    assert plan.rollback_sql == ()
    assert plan.reversible is False
    assert plan.risk == DESTRUCTIVE
    assert plan.operations[0].rollback_sql is None


def test_dropping_table_is_destructive_and_drops_its_indexes_implicitly():
    base = USERS + "\nCREATE TABLE posts (id integer PRIMARY KEY, user_id integer);\nCREATE INDEX idx_posts_user ON posts (user_id);"
    ops = diff_schemas(base, USERS)
    assert len(ops) == 1
    assert ops[0].kind == "drop_table"
    assert ops[0].target == "posts"
    assert ops[0].forward_sql == "DROP TABLE posts"
    assert ops[0].risk == DESTRUCTIVE


def test_created_table_rolls_back_with_drop_table():
    plan = plan_migration(USERS, USERS + "\nCREATE TABLE posts (id integer PRIMARY KEY);")
    assert plan.operations[0].kind == "create_table"
    assert plan.operations[0].risk == SAFE
    assert plan.forward_sql[0].startswith("CREATE TABLE posts (")
    assert plan.rollback_sql == ("DROP TABLE posts",)
    assert plan.reversible is True


def test_column_type_change_is_lock_warning_without_rollback():
    plan = plan_migration("CREATE TABLE t (n integer);", "CREATE TABLE t (n bigint);")
    assert plan.forward_sql == ("ALTER TABLE t ALTER COLUMN n TYPE bigint",)
    assert plan.rollback_sql == ()
    assert plan.reversible is False
    assert plan.risk == LOCK_WARNING
    assert plan.operations[0].kind == "alter_column_type"


def test_index_rebuild_drops_then_recreates_and_rolls_back():
    base = USERS + "\nCREATE INDEX idx_email ON users (email);"
    target = USERS + "\nCREATE UNIQUE INDEX idx_email ON users (email);"
    plan = plan_migration(base, target)
    assert [op.kind for op in plan.operations] == ["rebuild_index", "rebuild_index"]
    assert plan.forward_sql == ("DROP INDEX idx_email", "CREATE UNIQUE INDEX idx_email ON users (email)")
    assert plan.rollback_sql == ("DROP INDEX idx_email", "CREATE INDEX idx_email ON users (email)")
    assert plan.reversible is True
    assert plan.risk == LOCK_WARNING


def test_index_removal_and_addition():
    base = USERS + "\nCREATE INDEX idx_old ON users (email);"
    target = USERS + "\nCREATE INDEX idx_new ON users (id);"
    plan = plan_migration(base, target)
    assert plan.forward_sql == ("DROP INDEX idx_old", "CREATE INDEX idx_new ON users (id)")
    assert plan.rollback_sql == ("DROP INDEX idx_new", "CREATE INDEX idx_old ON users (email)")
    assert plan.risk == LOCK_WARNING


def test_forward_order_is_phased_and_names_are_sorted():
    base = "CREATE TABLE users (id integer);"
    target = "CREATE TABLE users (id integer, nick text);\nCREATE TABLE zeta (id integer);\nCREATE TABLE alpha (id integer);"
    ops = diff_schemas(base, target)
    assert [(op.kind, op.target) for op in ops] == [
        ("create_table", "alpha"),
        ("create_table", "zeta"),
        ("add_column", "users.nick"),
    ]


def test_identical_schemas_produce_empty_safe_plan():
    plan = plan_migration(USERS, USERS)
    assert plan.operations == ()
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()
    assert plan.reversible is True
    assert plan.risk == SAFE


def test_plan_is_deterministic_and_serialisable():
    target = USERS.replace("email text NOT NULL", "email text NOT NULL, nick text")
    first = plan_migration(USERS, target)
    assert first == plan_migration(USERS, target)
    data = first.to_dict()
    assert data["operations"][0]["kind"] == "add_column"
    assert data["risk"] == SAFE


def test_schema_objects_are_accepted_directly():
    base = parse_schema(USERS)
    target = parse_schema("CREATE TABLE users (id integer PRIMARY KEY);")
    plan = plan_migration(base, target)
    assert plan.forward_sql == ("ALTER TABLE users DROP COLUMN email",)


def test_duplicate_table_is_rejected():
    with pytest.raises(DuplicateNameError):
        parse_schema(USERS + USERS)


def test_duplicate_column_is_rejected():
    with pytest.raises(DuplicateNameError):
        parse_schema("CREATE TABLE t (a integer, A text);")


def test_duplicate_index_is_rejected():
    with pytest.raises(DuplicateNameError):
        parse_schema(USERS + "\nCREATE INDEX i ON users (id);\nCREATE INDEX i ON users (email);")


def test_foreign_key_to_unknown_table_is_rejected():
    with pytest.raises(InvalidForeignKeyError):
        parse_schema("CREATE TABLE posts (id integer, user_id integer REFERENCES users (id));")


def test_foreign_key_to_unknown_column_is_rejected():
    with pytest.raises(InvalidForeignKeyError):
        parse_schema(USERS + "\nCREATE TABLE posts (id integer, user_id integer REFERENCES users (nope));")


def test_table_level_foreign_key_to_unknown_table_is_rejected():
    with pytest.raises(InvalidForeignKeyError):
        parse_schema("CREATE TABLE posts (id integer, user_id integer, FOREIGN KEY (user_id) REFERENCES users (id));")


def test_valid_foreign_key_is_accepted():
    schema = parse_schema(USERS + "\nCREATE TABLE posts (id integer PRIMARY KEY, user_id integer REFERENCES users (id));")
    assert schema.tables["posts"].foreign_keys[0].ref_table == "users"


def test_malformed_and_unsupported_ddl_is_rejected():
    with pytest.raises(SchemaParseError):
        parse_schema("DROP TABLE users;")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t ();")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t (a integer, b integer PRIMARY KEY, c integer PRIMARY KEY);")


def test_all_validation_errors_share_base_class():
    with pytest.raises(SchemaError):
        parse_schema(USERS + USERS)


def test_wrong_argument_types_raise_type_error():
    with pytest.raises(TypeError):
        parse_schema(None)
    with pytest.raises(TypeError):
        plan_migration(USERS, 42)
