import pytest

from repo_ready.migration_planner_l23_a02 import (
    RISK_DESTRUCTIVE,
    RISK_LOCK_WARNING,
    RISK_SAFE,
    diff_schemas,
    plan_migration,
    validate_schema,
)
from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    ForeignKey,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
)

USERS_V1 = """
CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  email VARCHAR(255) NOT NULL,
  name TEXT DEFAULT 'x'
);
CREATE INDEX idx_users_name ON users (name);
"""

ORDERS = """
CREATE TABLE orders (
  id INTEGER PRIMARY KEY,
  user_id INTEGER NOT NULL REFERENCES users(id),
  total DECIMAL(10, 2)
);
"""


def test_parse_normalizes_columns_keys_and_foreign_keys():
    schema = parse_schema(USERS_V1 + ORDERS)
    assert [t.name for t in schema.tables] == ["orders", "users"]
    users = schema.table("users")
    assert [c.name for c in users.columns] == ["email", "id", "name"]
    assert users.column("email") == Column("email", "VARCHAR(255)", nullable=False)
    assert users.column("name") == Column("name", "TEXT", nullable=True, default="'x'")
    assert users.primary_key == ("id",)
    orders = schema.table("orders")
    assert orders.column("total").type_name == "DECIMAL(10,2)"
    assert len(orders.foreign_keys) == 1
    fk = orders.foreign_keys[0]
    assert (fk.columns, fk.ref_table, fk.ref_columns) == (("user_id",), "users", ("id",))


def test_parse_table_level_constraints_and_index_order():
    schema = parse_schema(
        """
        CREATE TABLE t (
          a INTEGER,
          b INTEGER,
          PRIMARY KEY (a),
          UNIQUE (b),
          FOREIGN KEY (b) REFERENCES u (id)
        );
        CREATE TABLE u (id INTEGER PRIMARY KEY);
        CREATE INDEX z_idx ON t (b);
        CREATE UNIQUE INDEX a_idx ON t (a);
        """
    )
    t = schema.table("t")
    assert t.primary_key == ("a",)
    assert t.unique_constraints == (("b",),)
    assert [idx.name for idx in t.indexes] == ["a_idx", "z_idx"]
    assert t.index("a_idx").unique is True
    assert t.index("z_idx").unique is False


def test_parse_is_case_insensitive_for_identifiers():
    schema = parse_schema('create table "Users" (Id integer primary key)')
    assert schema.table("users").column("id").name == "id"


@pytest.mark.parametrize(
    "sql",
    [
        "   ",
        ";;",
        "CREATE TABLE a (x INTEGER); CREATE TABLE A (y INTEGER)",
        "CREATE TABLE a (x INTEGER, x TEXT)",
        "CREATE TABLE a (x INTEGER REFERENCES missing(id))",
        "CREATE TABLE a (x INTEGER REFERENCES a(nope))",
        "CREATE TABLE a (x INTEGER, FOREIGN KEY (y) REFERENCES a (x))",
        "CREATE TABLE a (x INTEGER); CREATE INDEX i ON missing (x)",
        "CREATE TABLE a (x INTEGER); CREATE INDEX i ON a (nope)",
        "CREATE TABLE a (x INTEGER); CREATE INDEX i ON a (x); CREATE INDEX i ON a (x)",
        "CREATE TABLE a ()",
        "DROP TABLE a",
    ],
)
def test_invalid_ddl_fails_closed(sql):
    with pytest.raises(SchemaValidationError):
        parse_schema(sql)


def test_non_string_source_is_rejected():
    with pytest.raises(SchemaValidationError):
        parse_schema(None)  # type: ignore[arg-type]


def test_validate_schema_rejects_hand_built_duplicates():
    dup_table = Schema((Table("a", ()), Table("a", ())))
    with pytest.raises(SchemaValidationError):
        validate_schema(dup_table)
    dup_column = Schema((Table("a", (Column("x", "INT"), Column("x", "TEXT"))),))
    with pytest.raises(SchemaValidationError):
        validate_schema(dup_column)
    with pytest.raises(SchemaValidationError):
        validate_schema("not a schema")  # type: ignore[arg-type]


def test_diff_detects_table_column_and_type_changes():
    base = parse_schema(USERS_V1 + ORDERS)
    target = parse_schema(
        """
        CREATE TABLE users (
          id INTEGER PRIMARY KEY,
          email VARCHAR(320) NOT NULL,
          phone TEXT
        );
        """
    )
    diff = diff_schemas(base, target)
    assert diff.added_tables == ()
    assert diff.dropped_tables == ("orders",)
    assert [td.name for td in diff.tables] == ["users"]
    kinds = [(c.kind, c.table, c.before and c.before.name, c.after and c.after.name)
             for c in diff.tables[0].columns]
    assert kinds == [
        ("type_changed", "users", "email", "email"),
        ("dropped", "users", "name", None),
        ("added", "users", None, "phone"),
    ]
    assert [(c.kind, c.name) for c in diff.tables[0].indexes] == [("dropped", "idx_users_name")]


def test_diff_of_identical_schemas_is_empty():
    schema = parse_schema(USERS_V1 + ORDERS)
    diff = diff_schemas(schema, parse_schema(USERS_V1 + ORDERS))
    assert diff.empty
    assert plan_migration(schema, schema).steps == ()


def test_diff_reports_index_add_drop_and_change():
    base = parse_schema("CREATE TABLE t (a INT, b INT); CREATE INDEX i1 ON t (a); CREATE INDEX i2 ON t (b);")
    target = parse_schema(
        "CREATE TABLE t (a INT, b INT); CREATE UNIQUE INDEX i1 ON t (a); CREATE INDEX i3 ON t (b);"
    )
    changes = diff_schemas(base, target).tables[0].indexes
    assert [(c.kind, c.name) for c in changes] == [
        ("changed", "i1"),
        ("dropped", "i2"),
        ("added", "i3"),
    ]


def test_additive_nullable_column_is_safe_with_exact_sql():
    base = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY);")
    target = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY, phone TEXT);")
    plan = plan_migration(base, target)
    assert len(plan.steps) == 1
    step = plan.steps[0]
    assert (step.order, step.operation, step.table, step.risk) == (1, "add_column", "users", RISK_SAFE)
    assert step.forward_sql == 'ALTER TABLE "users" ADD COLUMN "phone" TEXT'
    assert plan.rollback_sql == ('ALTER TABLE "users" DROP COLUMN "phone"',)
    assert plan.reversible
    assert plan.risk == RISK_SAFE


def test_not_null_column_without_default_is_lock_warning():
    base = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY);")
    target = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY, code TEXT NOT NULL);")
    plan = plan_migration(base, target)
    assert plan.steps[0].risk == RISK_LOCK_WARNING
    assert plan.steps[0].forward_sql == 'ALTER TABLE "users" ADD COLUMN "code" TEXT NOT NULL'
    assert plan.risk == RISK_LOCK_WARNING


def test_dropped_column_is_destructive_and_not_reversible():
    base = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY, nick TEXT);")
    target = parse_schema("CREATE TABLE users (id INTEGER PRIMARY KEY);")
    plan = plan_migration(base, target)
    step = plan.steps[0]
    assert (step.operation, step.risk) == ("drop_column", RISK_DESTRUCTIVE)
    assert step.forward_sql == 'ALTER TABLE "users" DROP COLUMN "nick"'
    assert step.rollback_sql is None
    assert not step.reversible
    assert plan.rollback_sql == ()
    assert not plan.reversible
    assert plan.risk == RISK_DESTRUCTIVE


def test_type_change_is_destructive_without_rollback():
    base = parse_schema("CREATE TABLE t (a INT);")
    target = parse_schema("CREATE TABLE t (a BIGINT);")
    plan = plan_migration(base, target)
    assert plan.steps[0].operation == "alter_column_type"
    assert plan.steps[0].forward_sql == 'ALTER TABLE "t" ALTER COLUMN "a" TYPE BIGINT'
    assert plan.steps[0].risk == RISK_DESTRUCTIVE
    assert not plan.reversible


def test_dropped_table_is_destructive():
    base = parse_schema(USERS_V1 + ORDERS)
    target = parse_schema(USERS_V1)
    plan = plan_migration(base, target)
    assert [s.operation for s in plan.steps] == ["drop_table"]
    assert plan.steps[0].forward_sql == 'DROP TABLE "orders"'
    assert plan.steps[0].risk == RISK_DESTRUCTIVE
    assert plan.risk == RISK_DESTRUCTIVE


def test_index_rebuild_drops_then_recreates_with_lossless_rollback():
    base = parse_schema("CREATE TABLE users (email TEXT); CREATE INDEX idx_e ON users (email);")
    target = parse_schema("CREATE TABLE users (email TEXT); CREATE UNIQUE INDEX idx_e ON users (email);")
    plan = plan_migration(base, target)
    assert [(s.operation, s.risk) for s in plan.steps] == [
        ("drop_index", RISK_SAFE),
        ("create_index", RISK_LOCK_WARNING),
    ]
    assert plan.forward_sql == (
        'DROP INDEX "idx_e"',
        'CREATE UNIQUE INDEX "idx_e" ON "users" ("email")',
    )
    assert plan.rollback_sql == (
        'DROP INDEX "idx_e"',
        'CREATE INDEX "idx_e" ON "users" ("email")',
    )
    assert plan.reversible


def test_new_index_on_existing_table_is_lock_warning():
    base = parse_schema("CREATE TABLE users (email TEXT);")
    target = parse_schema("CREATE TABLE users (email TEXT); CREATE INDEX idx_e ON users (email);")
    plan = plan_migration(base, target)
    assert plan.steps[0].operation == "create_index"
    assert plan.steps[0].risk == RISK_LOCK_WARNING
    assert plan.rollback_sql == ('DROP INDEX "idx_e"',)


def test_new_tables_are_created_referenced_first_and_rolled_back_in_reverse():
    base = Schema()
    target = parse_schema(ORDERS + USERS_V1)
    plan = plan_migration(base, target)
    assert [(s.operation, s.table) for s in plan.steps] == [
        ("create_table", "users"),
        ("create_index", "users"),
        ("create_table", "orders"),
    ]
    assert all(s.risk == RISK_SAFE for s in plan.steps)
    assert plan.rollback_sql == (
        'DROP TABLE "orders"',
        'DROP INDEX "idx_users_name"',
        'DROP TABLE "users"',
    )
    assert plan.reversible


def test_dropped_tables_referencing_first():
    base = parse_schema(USERS_V1 + ORDERS)
    target = Schema()
    plan = plan_migration(base, target)
    order = [s.table for s in plan.steps]
    assert order.index("orders") < order.index("users")


def test_circular_foreign_keys_are_rejected_when_creating():
    target = parse_schema(
        """
        CREATE TABLE a (id INTEGER PRIMARY KEY, b_id INTEGER REFERENCES b(id));
        CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a(id));
        """
    )
    with pytest.raises(SchemaValidationError):
        plan_migration(Schema(), target)


def test_planner_validates_inputs_and_is_deterministic():
    bad = Schema(
        (
            Table(
                "a",
                (Column("x", "INT"),),
                foreign_keys=(ForeignKey(("x",), "missing", ("id",)),),
            ),
        )
    )
    with pytest.raises(SchemaValidationError):
        plan_migration(bad, Schema())
    base = parse_schema(USERS_V1)
    target = parse_schema(USERS_V1 + ORDERS)
    assert plan_migration(base, target) == plan_migration(base, target)


def test_rollback_sql_quotes_identifiers():
    base = Schema()
    target = parse_schema('CREATE TABLE "my table" (id INTEGER PRIMARY KEY)')
    plan = plan_migration(base, target)
    assert plan.rollback_sql == ('DROP TABLE "my table"',)
