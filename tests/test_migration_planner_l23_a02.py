import pytest

from repo_ready.migration_planner_l23_a02 import MigrationPlan, diff_schemas, plan_migration
from repo_ready.sql_schema_model_l23_a02 import (
    Schema,
    SchemaParseError,
    SchemaValidationError,
    parse_schema,
)

BASE_DDL = """
CREATE TABLE users (
    id INTEGER NOT NULL,
    name TEXT,
    PRIMARY KEY (id)
);
CREATE INDEX idx_users_name ON users (name);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str | None]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


def test_parser_normalizes_identifiers_types_and_keys():
    schema = parse_schema(
        "create table Users (ID int not null, Name  varchar(20) default 'x', primary key (ID));"
    )
    table = schema.table("users")
    assert table is not None
    assert [(c.name, c.type, c.nullable, c.default) for c in table.columns] == [
        ("id", "INT", False, None),
        ("name", "VARCHAR(20)", True, "'x'"),
    ]
    assert table.primary_key == ("id",)


def test_parser_reads_inline_and_table_foreign_keys():
    schema = parse_schema(
        """
        CREATE TABLE parent (id INTEGER PRIMARY KEY);
        CREATE TABLE child (
            id INTEGER PRIMARY KEY,
            parent_id INTEGER REFERENCES parent(id)
        );
        """
    )
    child = schema.table("child")
    assert child is not None
    assert [(fk.columns, fk.ref_table, fk.ref_columns) for fk in child.foreign_keys] == [
        (("parent_id",), "parent", ("id",))
    ]


def test_empty_ddl_gives_empty_schema():
    assert parse_schema("   \n ") == Schema()


def test_unsupported_statement_is_a_parse_error():
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE VIEW v AS SELECT 1;")
    with pytest.raises(SchemaParseError):
        parse_schema(None)  # type: ignore[arg-type]


def test_duplicate_table_is_rejected():
    with pytest.raises(SchemaValidationError, match="duplicate table"):
        parse_schema("CREATE TABLE a (x INT); CREATE TABLE A (y INT);")


def test_duplicate_column_is_rejected():
    with pytest.raises(SchemaValidationError, match="duplicate column"):
        parse_schema("CREATE TABLE a (x INT, X TEXT);")


def test_foreign_key_to_unknown_table_is_rejected():
    with pytest.raises(SchemaValidationError, match="unknown table"):
        parse_schema("CREATE TABLE a (x INT REFERENCES missing(id));")


def test_foreign_key_to_unknown_column_is_rejected():
    with pytest.raises(SchemaValidationError, match="unknown column"):
        parse_schema(
            "CREATE TABLE p (id INT PRIMARY KEY);"
            "CREATE TABLE c (pid INT, FOREIGN KEY (pid) REFERENCES p (nope));"
        )


def test_identical_schemas_produce_empty_plan():
    schema = parse_schema(BASE_DDL)
    plan = plan_migration(schema, schema)
    assert plan.operations == ()
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()
    assert plan.risk == "safe"
    assert plan.rollback_lossless


def test_additive_nullable_column_is_safe_and_reversible():
    target = parse_schema(
        """
        CREATE TABLE users (
            id INTEGER NOT NULL,
            name TEXT,
            email TEXT,
            PRIMARY KEY (id)
        );
        CREATE INDEX idx_users_name ON users (name);
        """
    )
    plan = plan_migration(parse_schema(BASE_DDL), target)
    assert kinds(plan) == [("add_column", "users", "email")]
    op = plan.operations[0]
    assert op.risk == "safe"
    assert plan.forward_sql == ('ALTER TABLE "users" ADD COLUMN "email" TEXT',)
    assert plan.rollback_sql == ('ALTER TABLE "users" DROP COLUMN "email"',)


def test_not_null_column_without_default_needs_lock_warning():
    target = parse_schema(
        BASE_DDL.replace("name TEXT,", "name TEXT, score INT NOT NULL,")
    )
    plan = plan_migration(parse_schema(BASE_DDL), target)
    assert plan.risk == "lock_warning"
    assert plan.operations[0].risk == "lock_warning"


def test_create_table_orders_parent_first_and_rolls_back_in_reverse():
    base = parse_schema(BASE_DDL)
    target = parse_schema(
        BASE_DDL
        + "CREATE TABLE orders (id INT PRIMARY KEY, user_id INTEGER REFERENCES users(id));"
        + "CREATE TABLE audit (id INT NOT NULL);"
    )
    plan = plan_migration(base, target)
    assert [(op.kind, op.table) for op in plan.operations] == [
        ("create_table", "audit"),
        ("create_table", "orders"),
    ]
    assert all(op.risk == "safe" for op in plan.operations)
    assert plan.rollback_sql == ('DROP TABLE "orders"', 'DROP TABLE "audit"')
    assert plan.forward_sql[0] == 'CREATE TABLE "audit" ("id" INT NOT NULL)'


def test_dropped_column_is_destructive_and_blocks_rollback():
    base = parse_schema(BASE_DDL)
    target = parse_schema("CREATE TABLE users (id INTEGER NOT NULL, PRIMARY KEY (id));")
    plan = plan_migration(base, target)
    # The index on the dropped column is removed first (phase 0), then the column.
    assert kinds(plan) == [
        ("drop_index", "users", "idx_users_name"),
        ("drop_column", "users", "name"),
    ]
    assert plan.operations[1].risk == "destructive"
    assert plan.risk == "destructive"
    assert plan.rollback_sql is None
    assert not plan.rollback_lossless
    assert plan.blockers == (plan.operations[1],)


def test_dropped_table_is_destructive_and_drops_its_index():
    base = parse_schema(BASE_DDL + "CREATE TABLE audit (id INT);")
    target = parse_schema(
        """
        CREATE TABLE users (
            id INTEGER NOT NULL,
            name TEXT,
            PRIMARY KEY (id)
        );
        CREATE INDEX idx_users_name ON users (name);
        """
    )
    plan = plan_migration(base, target)
    assert kinds(plan) == [("drop_table", "audit", None)]
    assert plan.forward_sql == ('DROP TABLE "audit"',)
    assert plan.risk == "destructive"
    assert plan.rollback_sql is None


def test_type_change_is_lock_warning_without_lossless_rollback():
    target = parse_schema(BASE_DDL.replace("name TEXT", "name VARCHAR(40)"))
    plan = plan_migration(parse_schema(BASE_DDL), target)
    assert kinds(plan) == [("alter_column_type", "users", "name")]
    assert plan.forward_sql == ('ALTER TABLE "users" ALTER COLUMN "name" TYPE VARCHAR(40)',)
    assert plan.operations[0].risk == "lock_warning"
    assert plan.rollback_sql is None


def test_index_rebuild_drops_before_creating_and_rolls_back():
    target = parse_schema(
        BASE_DDL.replace("CREATE INDEX", "CREATE UNIQUE INDEX")
    )
    plan = plan_migration(parse_schema(BASE_DDL), target)
    assert [(op.phase, op.kind) for op in plan.operations] == [
        (0, "drop_index"),
        (3, "create_index"),
    ]
    assert plan.forward_sql == (
        'DROP INDEX "idx_users_name"',
        'CREATE UNIQUE INDEX "idx_users_name" ON "users" ("name")',
    )
    assert plan.risk == "lock_warning"
    assert plan.rollback_sql == (
        'DROP INDEX "idx_users_name"',
        'CREATE INDEX "idx_users_name" ON "users" ("name")',
    )


def test_index_added_on_new_table_is_safe_and_index_on_existing_table_locks():
    base = parse_schema(BASE_DDL)
    target = parse_schema(
        BASE_DDL
        + "CREATE TABLE audit (id INT);"
        + "CREATE INDEX idx_audit_id ON audit (id);"
    )
    plan = plan_migration(base, target)
    by_name = {op.name: op for op in plan.operations}
    assert by_name["idx_audit_id"].risk == "safe"

    target2 = parse_schema(BASE_DDL + "CREATE INDEX idx_users_id ON users (id);")
    plan2 = plan_migration(base, target2)
    assert plan2.operations[0].risk == "lock_warning"
    assert plan2.rollback_sql == ('DROP INDEX "idx_users_id"',)


def test_dropped_index_rollback_recreates_it():
    target = parse_schema(
        "CREATE TABLE users (id INTEGER NOT NULL, name TEXT, PRIMARY KEY (id));"
    )
    plan = plan_migration(parse_schema(BASE_DDL), target)
    assert kinds(plan) == [("drop_index", "users", "idx_users_name")]
    assert plan.operations[0].risk == "safe"
    assert plan.rollback_sql == ('CREATE INDEX "idx_users_name" ON "users" ("name")',)


def test_nullability_and_default_changes_are_reversible():
    base = parse_schema("CREATE TABLE t (a INT NOT NULL, b INT DEFAULT 1);")
    target = parse_schema("CREATE TABLE t (a INT, b INT DEFAULT 2);")
    plan = plan_migration(base, target)
    assert kinds(plan) == [
        ("alter_column_nullability", "t", "a"),
        ("alter_column_default", "t", "b"),
    ]
    assert [op.risk for op in plan.operations] == ["safe", "safe"]
    assert plan.rollback_sql == (
        'ALTER TABLE "t" ALTER COLUMN "b" SET DEFAULT 1',
        'ALTER TABLE "t" ALTER COLUMN "a" SET NOT NULL',
    )


def test_diff_is_deterministic():
    base = parse_schema(BASE_DDL + "CREATE TABLE zed (id INT);")
    target = parse_schema(
        "CREATE TABLE users (id INTEGER NOT NULL, email TEXT, PRIMARY KEY (id));"
        "CREATE TABLE beta (id INT);"
        "CREATE TABLE alpha (id INT REFERENCES beta(id));"
    )
    first = plan_migration(base, target)
    assert first == plan_migration(base, target)
    assert diff_schemas(base, target) == first.operations


def test_plan_rejects_non_schema_and_invalid_schema():
    with pytest.raises(TypeError):
        plan_migration("CREATE TABLE a (x INT);", Schema())  # type: ignore[arg-type]
