import pytest

from repo_ready.migration_planner_l23_d02 import MigrationPlan, Operation, diff_schemas
from repo_ready.sql_schema_model_l23_d02 import (
    SchemaModel,
    SchemaValidationError,
    parse_schema,
)

BASE = """
CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(120) NOT NULL, legacy TEXT);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id)
);
CREATE INDEX idx_users_email ON users (email);
"""


def test_parse_normalizes_identifiers_and_types():
    model = parse_schema(
        "create table Users (ID integer primary key, Email varchar( 120 ) not null, "
        "score double precision default 0);"
    )
    users = model.table("users")
    assert users is not None
    assert users.primary_key == ("id",)
    assert [c.name for c in users.columns] == ["email", "id", "score"]
    email = users.column("email")
    assert (email.type, email.nullable, email.default) == ("VARCHAR(120)", False, None)
    score = users.column("score")
    assert (score.type, score.nullable, score.default) == ("DOUBLE PRECISION", True, "0")
    assert users.column("id").primary_key is True


def test_parse_tables_are_sorted_and_foreign_keys_kept():
    model = parse_schema(BASE)
    assert [t.name for t in model.tables] == ["orders", "users"]
    orders = model.table("orders")
    assert len(orders.foreign_keys) == 1
    fk = orders.foreign_keys[0]
    assert (fk.table, fk.columns, fk.ref_table, fk.ref_columns) == (
        "orders",
        ("user_id",),
        "users",
        ("id",),
    )


def test_identical_schemas_produce_empty_plan():
    plan = diff_schemas(BASE, BASE)
    assert plan == MigrationPlan(operations=())
    assert plan.is_empty
    assert plan.max_risk == "safe"
    assert plan.reversible
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()


def test_additive_nullable_column_is_safe_and_reversible():
    target = BASE.replace("legacy TEXT", "legacy TEXT, nickname TEXT")
    plan = diff_schemas(BASE, target)
    assert plan.forward_sql == ("ALTER TABLE users ADD COLUMN nickname TEXT",)
    assert plan.rollback_sql == ("ALTER TABLE users DROP COLUMN nickname",)
    (op,) = plan.operations
    assert op.kind == "add_column"
    assert op.risk == "safe"
    assert plan.reversible


def test_added_not_null_column_without_default_is_lock_warning():
    target = BASE.replace("legacy TEXT", "legacy TEXT, score INT NOT NULL")
    plan = diff_schemas(BASE, target)
    assert plan.operations[0].risk == "lock_warning"
    assert plan.max_risk == "lock_warning"


def test_destructive_column_drop_has_no_rollback():
    target = BASE.replace(", legacy TEXT", "")
    plan = diff_schemas(BASE, target)
    (op,) = plan.operations
    assert op == Operation(
        kind="drop_column",
        table="users",
        subject="legacy",
        risk="destructive",
        forward_sql="ALTER TABLE users DROP COLUMN legacy",
        rollback_sql=None,
        detail="column data is lost",
    )
    assert plan.max_risk == "destructive"
    assert not plan.reversible
    assert plan.irreversible == ("drop_column users.legacy",)
    assert plan.rollback_sql == ()


def test_type_change_is_lock_warning_with_inverse():
    target = BASE.replace("VARCHAR(120)", "VARCHAR(255)")
    plan = diff_schemas(BASE, target)
    (op,) = plan.operations
    assert op.kind == "alter_type"
    assert op.risk == "lock_warning"
    assert op.detail == "VARCHAR(120) -> VARCHAR(255)"
    assert plan.forward_sql == ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255)",)
    assert plan.rollback_sql == ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(120)",)
    assert plan.reversible


def test_index_definition_change_rebuilds_in_order():
    target = BASE.replace(
        "CREATE INDEX idx_users_email ON users (email);",
        "CREATE INDEX idx_users_email ON users (email, id);",
    )
    plan = diff_schemas(BASE, target)
    assert plan.forward_sql == (
        "DROP INDEX idx_users_email",
        "CREATE INDEX idx_users_email ON users (email, id)",
    )
    assert plan.rollback_sql == (
        "DROP INDEX idx_users_email",
        "CREATE INDEX idx_users_email ON users (email)",
    )
    assert [op.risk for op in plan.operations] == ["safe", "safe"]


def test_new_unique_index_is_lock_warning_and_removed_index_is_dropped():
    target = BASE.replace(
        "CREATE INDEX idx_users_email ON users (email);",
        "CREATE UNIQUE INDEX uq_users_email ON users (email);",
    )
    plan = diff_schemas(BASE, target)
    assert plan.forward_sql == (
        "DROP INDEX idx_users_email",
        "CREATE UNIQUE INDEX uq_users_email ON users (email)",
    )
    assert plan.operations[1].risk == "lock_warning"
    assert plan.rollback_sql == (
        "DROP INDEX uq_users_email",
        "CREATE INDEX idx_users_email ON users (email)",
    )


def test_create_table_orders_referenced_table_first():
    target = """
    CREATE TABLE orders (
        id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users (id)
    );
    CREATE TABLE users (id INTEGER PRIMARY KEY);
    """
    plan = diff_schemas("", target)
    assert [op.subject for op in plan.operations] == ["users", "orders"]
    assert plan.forward_sql[0] == "CREATE TABLE users (id INTEGER NOT NULL, PRIMARY KEY (id))"
    assert plan.rollback_sql == ("DROP TABLE orders", "DROP TABLE users")
    assert plan.max_risk == "safe"


def test_drop_table_is_destructive_and_irreversible():
    target = """
    CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(120) NOT NULL, legacy TEXT);
    """
    plan = diff_schemas(BASE, target)
    kinds = [(op.kind, op.table) for op in plan.operations]
    assert ("drop_index", "users") in kinds
    assert ("drop_table", "orders") in kinds
    drop = next(op for op in plan.operations if op.kind == "drop_table")
    assert drop.risk == "destructive"
    assert drop.forward_sql == "DROP TABLE orders"
    assert drop.rollback_sql is None
    assert "drop_table orders" in plan.irreversible


def test_accepts_prebuilt_models():
    plan = diff_schemas(SchemaModel(tables=()), parse_schema("CREATE TABLE t (a INT);"))
    assert plan.forward_sql == ("CREATE TABLE t (a INT)",)


def test_plan_is_deterministic():
    target = BASE.replace("VARCHAR(120)", "VARCHAR(255)")
    assert diff_schemas(BASE, target) == diff_schemas(BASE, target)


@pytest.mark.parametrize(
    "ddl",
    [
        "CREATE TABLE t (a INT); CREATE TABLE T (b INT);",
        "CREATE TABLE t (a INT, A TEXT);",
        "CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES ghosts (id));",
        "CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES t (missing));",
        "CREATE TABLE t (a INT, FOREIGN KEY (zz) REFERENCES t (a));",
        "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);",
        "CREATE INDEX i ON missing (a);",
        "CREATE TABLE t (a INT); CREATE INDEX i ON t (nope);",
        "CREATE TABLE t ();",
        "CREATE TABLE t (a INT, PRIMARY KEY (b));",
        "CREATE TABLE t (a INT, b INT, PRIMARY KEY (a), PRIMARY KEY (b));",
        "DROP TABLE t;",
        "CREATE TABLE t (a INT, b TEXT",
        "CREATE TABLE t (a INT DEFAULT 'open);",
    ],
)
def test_invalid_schemas_fail_closed(ddl):
    with pytest.raises(SchemaValidationError):
        parse_schema(ddl)


def test_invalid_schema_is_rejected_by_diff():
    with pytest.raises(SchemaValidationError):
        diff_schemas(BASE, "CREATE TABLE t (a INT, a INT);")


def test_non_string_input_is_rejected():
    with pytest.raises(SchemaValidationError):
        parse_schema(None)
    with pytest.raises(TypeError):
        diff_schemas(BASE, 42)
