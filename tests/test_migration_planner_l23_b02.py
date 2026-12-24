import dataclasses

import pytest

from repo_ready.migration_planner_l23_b02 import (
    MigrationPlan,
    plan_migration,
    render_create_table,
)
from repo_ready.sql_schema_model_l23_b02 import (
    Schema,
    SchemaParseError,
    SchemaValidationError,
    parse_schema,
    validate_schema,
)

BASE_DDL = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email VARCHAR(255) NOT NULL,
    legacy_code TEXT
);
CREATE UNIQUE INDEX idx_users_email ON users (email);
"""


def test_parse_normalizes_names_types_and_constraints():
    schema = parse_schema(
        """
        CREATE TABLE "Orders" (
            ID integer primary key,
            user_id   INT NOT NULL REFERENCES users (id),
            total NUMERIC(10, 2) DEFAULT 0,
            CONSTRAINT uq_ref UNIQUE (user_id, total)
        );
        create index idx_total on orders (total);
        """
    )
    orders = schema.table("orders")
    assert orders is not None
    assert [c.name for c in orders.columns] == ["id", "user_id", "total"]
    assert orders.columns[0] == orders.column("id")
    assert orders.columns[0].primary_key and not orders.columns[0].nullable
    assert orders.columns[1].type == "INT"
    assert orders.columns[1].nullable is False
    assert orders.columns[2].type == "NUMERIC(10, 2)"
    assert orders.columns[2].default == "0"
    assert orders.primary_key == ("id",)
    assert orders.unique_constraints == (("user_id", "total"),)
    assert orders.foreign_keys[0].ref_table == "users"
    assert orders.foreign_keys[0].ref_columns == ("id",)
    assert schema.indexes[0].name == "idx_total"
    assert schema.indexes[0].table == "orders"


def test_parse_table_level_foreign_key():
    schema = parse_schema(
        "CREATE TABLE users (id INT PRIMARY KEY);"
        "CREATE TABLE posts (id INT, uid INT, FOREIGN KEY (uid) REFERENCES users (id));"
    )
    fk = schema.table("posts").foreign_keys[0]
    assert fk.columns == ("uid",)
    assert fk.ref_table == "users"
    assert fk.ref_columns == ("id",)


def test_parse_rejects_empty_and_unknown_statements():
    with pytest.raises(SchemaParseError):
        parse_schema("   ;  ")
    with pytest.raises(SchemaParseError):
        parse_schema("DROP TABLE users;")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t ();")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t (a INT, PRIMARY KEY (a), PRIMARY KEY (a));")
    with pytest.raises(SchemaParseError):
        parse_schema("CREATE TABLE t (a INT")


def test_validate_fails_closed_on_duplicates():
    schema = parse_schema("CREATE TABLE t (a INT); CREATE TABLE t (b INT);")
    with pytest.raises(SchemaValidationError) as info:
        validate_schema(schema)
    assert "duplicate table name: t" in info.value.problems

    dup_col = parse_schema("CREATE TABLE t (a INT, a TEXT);")
    with pytest.raises(SchemaValidationError) as info:
        validate_schema(dup_col)
    assert info.value.problems == ("duplicate column name: t.a",)


def test_validate_fails_closed_on_invalid_foreign_keys():
    unknown = parse_schema(
        "CREATE TABLE posts (id INT, uid INT REFERENCES users (id));"
    )
    with pytest.raises(SchemaValidationError) as info:
        validate_schema(unknown)
    assert info.value.problems == (
        "foreign key in posts references unknown table: users",
    )

    bad_column = parse_schema(
        "CREATE TABLE users (id INT PRIMARY KEY);"
        "CREATE TABLE posts (uid INT REFERENCES users (missing));"
    )
    with pytest.raises(SchemaValidationError) as info:
        validate_schema(bad_column)
    assert "references unknown column: users.missing" in info.value.problems[0]

    no_pk = parse_schema(
        "CREATE TABLE users (id INT);"
        "CREATE TABLE posts (uid INT REFERENCES users);"
    )
    with pytest.raises(SchemaValidationError):
        validate_schema(no_pk)


def test_validate_accepts_consistent_schema_and_returns_it():
    schema = parse_schema(BASE_DDL)
    assert validate_schema(schema) is schema


def test_validation_error_is_value_error():
    assert issubclass(SchemaValidationError, ValueError)
    assert issubclass(SchemaParseError, ValueError)


def test_identical_schemas_produce_empty_plan():
    plan = plan_migration(parse_schema(BASE_DDL), parse_schema(BASE_DDL))
    assert plan == MigrationPlan(steps=())
    assert plan.forward_sql == ()
    assert plan.rollback_sql == ()
    assert plan.rollback_complete is True
    assert plan.max_risk is None
    assert plan.counts() == {"safe": 0, "lock_warning": 0, "destructive": 0}


def test_additive_nullable_column_and_new_table_are_safe():
    base = parse_schema(BASE_DDL)
    target = parse_schema(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            legacy_code TEXT,
            nickname TEXT
        );
        CREATE UNIQUE INDEX idx_users_email ON users (email);
        CREATE TABLE audit (id INT PRIMARY KEY, note TEXT);
        """
    )
    plan = plan_migration(base, target)
    assert [s.kind for s in plan.steps] == ["create_table", "add_column"]
    create, add = plan.steps
    assert create.table == "audit" and create.risk == "safe"
    assert create.forward_sql.startswith("CREATE TABLE audit (")
    assert create.rollback_sql == "DROP TABLE audit"
    assert add.table == "users" and add.target == "nickname"
    assert add.risk == "safe"
    assert add.forward_sql == "ALTER TABLE users ADD COLUMN nickname TEXT"
    assert add.rollback_sql == "ALTER TABLE users DROP COLUMN nickname"
    assert plan.rollback_complete is True
    assert plan.max_risk == "safe"
    assert plan.rollback_sql == (
        "ALTER TABLE users DROP COLUMN nickname",
        "DROP TABLE audit",
    )


def test_not_null_column_without_default_is_lock_warning():
    base = parse_schema("CREATE TABLE t (id INT);")
    target = parse_schema("CREATE TABLE t (id INT, code TEXT NOT NULL);")
    (step,) = plan_migration(base, target).steps
    assert step.kind == "add_column"
    assert step.risk == "lock_warning"
    assert step.forward_sql == "ALTER TABLE t ADD COLUMN code TEXT NOT NULL"
    assert step.rollback_sql == "ALTER TABLE t DROP COLUMN code"


def test_not_null_column_with_default_is_safe():
    base = parse_schema("CREATE TABLE t (id INT);")
    target = parse_schema("CREATE TABLE t (id INT, code TEXT NOT NULL DEFAULT 'x');")
    (step,) = plan_migration(base, target).steps
    assert step.risk == "safe"
    assert step.forward_sql == "ALTER TABLE t ADD COLUMN code TEXT NOT NULL DEFAULT 'x'"


def test_type_change_is_lock_warning_without_rollback():
    base = parse_schema("CREATE TABLE t (id INT, amount INT);")
    target = parse_schema("CREATE TABLE t (id INT, amount BIGINT);")
    plan = plan_migration(base, target)
    (step,) = plan.steps
    assert step.kind == "alter_column_type"
    assert step.risk == "lock_warning"
    assert step.forward_sql == "ALTER TABLE t ALTER COLUMN amount TYPE BIGINT"
    assert step.rollback_sql is None
    assert plan.rollback_complete is False
    assert plan.rollback_sql == ()


def test_column_drop_is_destructive_and_not_reversible():
    base = parse_schema(BASE_DDL)
    target = parse_schema(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email VARCHAR(255) NOT NULL
        );
        CREATE UNIQUE INDEX idx_users_email ON users (email);
        """
    )
    plan = plan_migration(base, target)
    (step,) = plan.steps
    assert step.kind == "drop_column"
    assert step.table == "users" and step.target == "legacy_code"
    assert step.risk == "destructive"
    assert step.forward_sql == "ALTER TABLE users DROP COLUMN legacy_code"
    assert step.rollback_sql is None
    assert plan.max_risk == "destructive"
    assert plan.counts() == {"safe": 0, "lock_warning": 0, "destructive": 1}


def test_table_drop_is_destructive_and_drops_its_indexes_with_it():
    base = parse_schema(BASE_DDL + "CREATE TABLE old_log (id INT);" "CREATE INDEX ix_log ON old_log (id);")
    target = parse_schema(BASE_DDL)
    plan = plan_migration(base, target)
    assert [s.kind for s in plan.steps] == ["drop_table"]
    (step,) = plan.steps
    assert step.forward_sql == "DROP TABLE old_log"
    assert step.risk == "destructive"
    assert step.rollback_sql is None


def test_index_rebuild_drops_then_creates_with_reversible_rollback():
    base = parse_schema(BASE_DDL)
    target = parse_schema(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            legacy_code TEXT
        );
        CREATE INDEX idx_users_email ON users (email, legacy_code);
        """
    )
    plan = plan_migration(base, target)
    assert [s.kind for s in plan.steps] == ["drop_index", "create_index"]
    drop, create = plan.steps
    assert drop.forward_sql == "DROP INDEX idx_users_email"
    assert drop.risk == "safe"
    assert drop.rollback_sql == "CREATE UNIQUE INDEX idx_users_email ON users (email)"
    assert create.forward_sql == "CREATE INDEX idx_users_email ON users (email, legacy_code)"
    assert create.risk == "lock_warning"
    assert create.rollback_sql == "DROP INDEX idx_users_email"
    assert plan.rollback_complete is True
    assert plan.rollback_sql == (
        "DROP INDEX idx_users_email",
        "CREATE UNIQUE INDEX idx_users_email ON users (email)",
    )


def test_new_and_removed_indexes():
    base = parse_schema("CREATE TABLE t (a INT, b INT); CREATE INDEX ix_a ON t (a);")
    target = parse_schema("CREATE TABLE t (a INT, b INT); CREATE INDEX ix_b ON t (b);")
    plan = plan_migration(base, target)
    assert [(s.kind, s.forward_sql) for s in plan.steps] == [
        ("drop_index", "DROP INDEX ix_a"),
        ("create_index", "CREATE INDEX ix_b ON t (b)"),
    ]
    assert plan.steps[1].rollback_sql == "DROP INDEX ix_b"


def test_step_order_creates_columns_then_drops_last():
    base = parse_schema(
        "CREATE TABLE gone (id INT);"
        "CREATE TABLE t (id INT, old_c INT, ty INT);"
    )
    target = parse_schema(
        "CREATE TABLE parent (id INT PRIMARY KEY);"
        "CREATE TABLE child (id INT, pid INT REFERENCES parent (id));"
        "CREATE TABLE t (id INT, ty BIGINT, new_c TEXT);"
    )
    plan = plan_migration(base, target)
    assert [s.kind for s in plan.steps] == [
        "create_table",
        "create_table",
        "add_column",
        "alter_column_type",
        "drop_column",
        "drop_table",
    ]
    assert [s.target for s in plan.steps][:2] == ["parent", "child"]
    assert plan.steps[-1].forward_sql == "DROP TABLE gone"


def test_plan_rejects_invalid_schemas_before_diffing():
    good = parse_schema(BASE_DDL)
    bad = Schema(tables=good.tables + good.tables)
    with pytest.raises(SchemaValidationError):
        plan_migration(bad, good)
    with pytest.raises(SchemaValidationError):
        plan_migration(good, bad)
    with pytest.raises(TypeError):
        plan_migration("CREATE TABLE t (a INT);", good)


def test_render_create_table_is_deterministic():
    table = parse_schema(
        "CREATE TABLE p (id INT PRIMARY KEY);"
        "CREATE TABLE c (id INT, pid INT NOT NULL, UNIQUE (pid),"
        " FOREIGN KEY (pid) REFERENCES p (id));"
    ).table("c")
    assert render_create_table(table) == (
        "CREATE TABLE c (\n"
        "  id INT,\n"
        "  pid INT NOT NULL,\n"
        "  UNIQUE (pid),\n"
        "  FOREIGN KEY (pid) REFERENCES p (id)\n"
        ")"
    )


def test_plan_and_step_are_frozen():
    plan = plan_migration(parse_schema(BASE_DDL), parse_schema(BASE_DDL))
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.steps = ()  # type: ignore[misc]
