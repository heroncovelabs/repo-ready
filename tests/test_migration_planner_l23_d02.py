import pytest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_d02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
)

BASE = """
-- users and their orders
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT,
    age SMALLINT
);
CREATE TABLE orders (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,
    total NUMERIC(10, 2) DEFAULT 0,
    CONSTRAINT orders_pk PRIMARY KEY (id)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def plan(base_ddl: str, target_ddl: str):
    return plan_migration(parse_schema(base_ddl), parse_schema(target_ddl))


def only_operation(migration):
    assert len(migration.operations) == 1
    return migration.operations[0]


# parsing and normalization


def test_parse_normalizes_tables_columns_and_constraints() -> None:
    schema = parse_schema(BASE)

    assert [table.name for table in schema.tables] == ["orders", "users"]
    users = schema.table("users")
    assert users.columns == (
        Column("id", "INTEGER", nullable=False),
        Column("email", "VARCHAR(100)", nullable=False),
        Column("nickname", "TEXT"),
        Column("age", "SMALLINT"),
    )
    assert users.constraints == (
        Constraint("users_pkey", PRIMARY_KEY, ("id",)),
        Constraint("users_email_key", UNIQUE, ("email",)),
    )
    orders = schema.table("orders")
    assert orders.column("id") == Column("id", "BIGINT", nullable=False)
    assert orders.column("total") == Column("total", "NUMERIC(10,2)", default="0")
    assert orders.constraint("orders_user_id_fkey") == Constraint(
        "orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), ("ON DELETE CASCADE",)
    )
    assert orders.primary_key == Constraint("orders_pk", PRIMARY_KEY, ("id",))
    assert schema.indexes == (Index("orders_user_idx", "orders", ("user_id",)),)


def test_parse_handles_quotes_comments_checks_and_defaults() -> None:
    schema = parse_schema(
        """
        /* block comment; with a semicolon */
        CREATE TABLE IF NOT EXISTS "Audit" (
            "Id" integer,
            note varchar(20) DEFAULT 'a;b' CHECK (length(note) > 0),
            created_at TIMESTAMP DEFAULT now(),
            CHECK ("Id" > 0)
        );
        CREATE UNIQUE INDEX IF NOT EXISTS audit_note ON "Audit" (note);
        """
    )

    audit = schema.table("Audit")
    assert audit.column("Id") == Column("Id", "INTEGER")
    assert audit.column("note") == Column("note", "VARCHAR(20)", default="'a;b'")
    assert audit.column("created_at") == Column("created_at", "TIMESTAMP", default="now()")
    assert audit.constraints == (
        Constraint("Audit_check_1", CHECK, expression="(length(note) > 0)"),
        Constraint("Audit_check_2", CHECK, expression='("Id" > 0)'),
    )
    assert schema.index("audit_note") == Index("audit_note", "Audit", ("note",), unique=True)


@pytest.mark.parametrize(
    "ddl",
    [
        "DROP TABLE users;",
        "CREATE TABLE t (id INTEGER COLLATE nocase);",
        "CREATE TABLE t (id INTEGER;",
        "CREATE TABLE t (id);",
        "CREATE TABLE t (id INTEGER, );",
        "CREATE INDEX i ON t;",
        "CREATE TABLE t (note TEXT DEFAULT 'oops);",
    ],
)
def test_parse_rejects_unsupported_or_malformed_ddl(ddl: str) -> None:
    with pytest.raises(SchemaValidationError) as error:
        parse_schema(ddl)
    assert error.value.code == "syntax"


# validation errors


@pytest.mark.parametrize(
    ("ddl", "code"),
    [
        ("CREATE TABLE a (id INTEGER); CREATE TABLE A (id INTEGER);", "duplicate_table"),
        ("CREATE TABLE a (id INTEGER, ID TEXT);", "duplicate_column"),
        ("CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, PRIMARY KEY (x));", "duplicate_primary_key"),
        ("CREATE TABLE a (id INTEGER UNIQUE, CONSTRAINT a_id_key UNIQUE (id));", "duplicate_constraint"),
        ("CREATE TABLE a (id INTEGER, PRIMARY KEY (missing));", "unknown_column"),
        ("CREATE TABLE a (id INTEGER); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);", "duplicate_index"),
        ("CREATE TABLE a (id INTEGER); CREATE INDEX i ON b (id);", "unknown_table"),
        ("CREATE TABLE a (id INTEGER); CREATE INDEX i ON a (nope);", "unknown_column"),
        ("CREATE TABLE a (b_id INTEGER REFERENCES b (id));", "invalid_foreign_key"),
        ("CREATE TABLE b (id INTEGER PRIMARY KEY); CREATE TABLE a (b_id INTEGER REFERENCES b (nope));", "invalid_foreign_key"),
        ("CREATE TABLE b (id INTEGER, x INTEGER); CREATE TABLE a (b_id INTEGER REFERENCES b (x));", "invalid_foreign_key"),
        ("CREATE TABLE b (id INTEGER); CREATE TABLE a (b_id INTEGER REFERENCES b);", "invalid_foreign_key"),
        (
            "CREATE TABLE b (id INTEGER PRIMARY KEY); CREATE TABLE a (x INTEGER, FOREIGN KEY (x) REFERENCES b (id, id));",
            "invalid_foreign_key",
        ),
    ],
)
def test_invalid_schemas_fail_closed_with_typed_error(ddl: str, code: str) -> None:
    with pytest.raises(SchemaValidationError) as error:
        parse_schema(ddl)
    assert error.value.code == code
    assert isinstance(error.value, ValueError)


def test_foreign_key_may_target_a_unique_index() -> None:
    schema = parse_schema(
        """
        CREATE TABLE b (code TEXT);
        CREATE UNIQUE INDEX b_code ON b (code);
        CREATE TABLE a (b_code TEXT REFERENCES b (code));
        """
    )
    assert schema.table("a").constraint("a_b_code_fkey").ref_columns == ("code",)


def test_schema_constructed_directly_is_validated() -> None:
    table = Table("t", (Column("id", "INTEGER"),))
    with pytest.raises(SchemaValidationError) as error:
        Schema((table, table))
    assert error.value.code == "duplicate_table"
    with pytest.raises(SchemaValidationError) as error:
        Schema((Table("t", (Column("id", "INTEGER"), Column("id", "TEXT"))),))
    assert error.value.code == "duplicate_column"


# diffs


def test_diff_detects_table_column_and_index_changes() -> None:
    target = """
    CREATE TABLE users (
        id INT PRIMARY KEY,
        email VARCHAR(255) NOT NULL UNIQUE,
        age INTEGER,
        bio TEXT
    );
    CREATE TABLE products (sku TEXT PRIMARY KEY);
    CREATE INDEX users_age_idx ON users (age);
    """
    changes = diff_schemas(parse_schema(BASE), parse_schema(target))

    assert [(change.kind, change.table, change.name) for change in changes] == [
        ("drop_table", "orders", "orders"),
        ("add_table", "products", "products"),
        ("add_column", "users", "bio"),
        ("drop_column", "users", "nickname"),
        ("alter_column_type", "users", "age"),
        ("alter_column_type", "users", "email"),
        ("add_index", "users", "users_age_idx"),
    ]


def test_identical_schemas_produce_an_empty_plan() -> None:
    migration = plan(BASE, BASE)
    assert diff_schemas(parse_schema(BASE), parse_schema(BASE)) == ()
    assert migration.operations == ()
    assert migration.risk == SAFE
    assert migration.reversible


def test_plan_is_deterministic_regardless_of_statement_order() -> None:
    reordered = """
    CREATE TABLE orders (
        id BIGINT,
        user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,
        total NUMERIC(10, 2) DEFAULT 0,
        CONSTRAINT orders_pk PRIMARY KEY (id)
    );
    CREATE INDEX orders_user_idx ON orders (user_id);
    CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT, age SMALLINT);
    """
    target = "CREATE TABLE users (id INT PRIMARY KEY, email TEXT NOT NULL, bio TEXT);"

    first = plan(BASE, target)
    assert plan(reordered, target) == first
    assert plan(BASE, target).to_dict() == first.to_dict()


# additive changes


def test_additive_changes_are_safe_and_reversible() -> None:
    target = BASE + """
    CREATE TABLE tags (id INTEGER PRIMARY KEY, label TEXT NOT NULL);
    CREATE TABLE order_tags (
        order_id BIGINT REFERENCES orders,
        tag_id INTEGER REFERENCES tags (id)
    );
    CREATE INDEX tags_label_idx ON tags (label);
    """
    migration = plan(BASE, target)

    assert migration.forward_sql == (
        "CREATE TABLE order_tags (order_id BIGINT, tag_id INTEGER);",
        "CREATE TABLE tags (id INTEGER NOT NULL, label TEXT NOT NULL, CONSTRAINT tags_pkey PRIMARY KEY (id));",
        "ALTER TABLE order_tags ADD CONSTRAINT order_tags_order_id_fkey FOREIGN KEY (order_id) REFERENCES orders (id);",
        "ALTER TABLE order_tags ADD CONSTRAINT order_tags_tag_id_fkey FOREIGN KEY (tag_id) REFERENCES tags (id);",
        "CREATE INDEX tags_label_idx ON tags (label);",
    )
    assert {op.risk for op in migration.operations} == {SAFE}
    assert migration.risk == SAFE
    assert migration.reversible
    assert migration.rollback_sql == (
        "DROP INDEX tags_label_idx;",
        "ALTER TABLE order_tags DROP CONSTRAINT order_tags_tag_id_fkey;",
        "ALTER TABLE order_tags DROP CONSTRAINT order_tags_order_id_fkey;",
        "DROP TABLE tags;",
        "DROP TABLE order_tags;",
    )


@pytest.mark.parametrize(
    ("column", "risk"),
    [
        ("bio TEXT", SAFE),
        ("score INTEGER NOT NULL DEFAULT 0", LOCK_WARNING),
        ("score INTEGER NOT NULL", LOCK_WARNING),
    ],
)
def test_add_column_risk_depends_on_nullability(column: str, risk: str) -> None:
    operation = only_operation(plan("CREATE TABLE t (id INTEGER);", f"CREATE TABLE t (id INTEGER, {column});"))

    assert operation.kind == "add_column"
    assert operation.risk == risk
    assert operation.forward_sql == f"ALTER TABLE t ADD COLUMN {column};"
    assert operation.rollback_sql == f"ALTER TABLE t DROP COLUMN {column.split()[0]};"


def test_new_index_and_constraint_on_existing_table_warn_about_locks() -> None:
    migration = plan(
        "CREATE TABLE t (id INTEGER, code TEXT);",
        "CREATE TABLE t (id INTEGER, code TEXT UNIQUE); CREATE INDEX t_id_idx ON t (id);",
    )

    assert [(op.kind, op.risk) for op in migration.operations] == [
        ("add_constraint", LOCK_WARNING),
        ("create_index", LOCK_WARNING),
    ]
    assert migration.forward_sql[0] == "ALTER TABLE t ADD CONSTRAINT t_code_key UNIQUE (code);"
    assert migration.risk == LOCK_WARNING


# destructive changes


def test_dropping_a_column_is_destructive_without_rollback() -> None:
    migration = plan(BASE, BASE.replace("    nickname TEXT,\n", ""))
    operation = only_operation(migration)

    assert operation.kind == "drop_column"
    assert operation.risk == DESTRUCTIVE
    assert operation.forward_sql == "ALTER TABLE users DROP COLUMN nickname;"
    assert operation.rollback_sql is None
    assert not migration.reversible
    assert migration.risk == DESTRUCTIVE
    assert migration.rollback_sql == ()


def test_dropping_a_column_drops_its_dependants_first() -> None:
    base = """
    CREATE TABLE users (id INT PRIMARY KEY, email TEXT UNIQUE);
    CREATE TABLE invites (email TEXT REFERENCES users (email));
    CREATE INDEX users_email_idx ON users (email);
    """
    target = "CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE invites (email TEXT);"
    migration = plan(base, target)

    assert [(op.kind, op.name, op.risk) for op in migration.operations] == [
        ("drop_index", "users_email_idx", SAFE),
        ("drop_foreign_key", "invites_email_fkey", SAFE),
        ("drop_constraint", "users_email_key", SAFE),
        ("drop_column", "email", DESTRUCTIVE),
    ]
    assert migration.rollback_sql == (
        "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
        "ALTER TABLE invites ADD CONSTRAINT invites_email_fkey FOREIGN KEY (email) REFERENCES users (email);",
        "CREATE INDEX users_email_idx ON users (email);",
    )


def test_foreign_keys_between_dropped_tables_are_dropped_before_tables() -> None:
    migration = plan(BASE, "CREATE TABLE products (sku TEXT);")

    assert migration.forward_sql == (
        "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
        "CREATE TABLE products (sku TEXT);",
        "DROP TABLE orders;",
        "DROP TABLE users;",
    )
    assert migration.rollback_sql == ("DROP TABLE products;",)
    assert not migration.reversible


@pytest.mark.parametrize(
    ("old", "new", "risk", "rollback"),
    [
        ("SMALLINT", "INTEGER", LOCK_WARNING, "ALTER TABLE t ALTER COLUMN c TYPE SMALLINT;"),
        ("VARCHAR(10)", "VARCHAR(20)", LOCK_WARNING, "ALTER TABLE t ALTER COLUMN c TYPE VARCHAR(10);"),
        ("VARCHAR(10)", "TEXT", LOCK_WARNING, "ALTER TABLE t ALTER COLUMN c TYPE VARCHAR(10);"),
        ("REAL", "DOUBLE PRECISION", LOCK_WARNING, "ALTER TABLE t ALTER COLUMN c TYPE REAL;"),
        ("BIGINT", "INTEGER", DESTRUCTIVE, None),
        ("VARCHAR(20)", "VARCHAR(10)", DESTRUCTIVE, None),
        ("TEXT", "INTEGER", DESTRUCTIVE, None),
    ],
)
def test_type_changes_are_reversible_only_when_widening(old: str, new: str, risk: str, rollback) -> None:
    operation = only_operation(plan(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});"))

    assert operation.kind == "alter_column_type"
    assert operation.forward_sql == f"ALTER TABLE t ALTER COLUMN c TYPE {new};"
    assert operation.risk == risk
    assert operation.rollback_sql == rollback


def test_type_aliases_are_not_reported_as_changes() -> None:
    migration = plan("CREATE TABLE t (a INT, b BOOL, c DECIMAL(5,1));", "CREATE TABLE t (a integer, b boolean, c numeric(5, 1));")
    assert migration.operations == ()


# column attribute changes


def test_nullability_and_default_changes_have_inverse_rollbacks() -> None:
    migration = plan(
        "CREATE TABLE t (a INTEGER, b INTEGER NOT NULL DEFAULT 1, c TEXT);",
        "CREATE TABLE t (a INTEGER NOT NULL, b INTEGER, c TEXT DEFAULT 'x');",
    )

    assert [(op.kind, op.name, op.risk, op.forward_sql, op.rollback_sql) for op in migration.operations] == [
        (
            "alter_column_nullable",
            "a",
            LOCK_WARNING,
            "ALTER TABLE t ALTER COLUMN a SET NOT NULL;",
            "ALTER TABLE t ALTER COLUMN a DROP NOT NULL;",
        ),
        (
            "alter_column_nullable",
            "b",
            SAFE,
            "ALTER TABLE t ALTER COLUMN b DROP NOT NULL;",
            "ALTER TABLE t ALTER COLUMN b SET NOT NULL;",
        ),
        (
            "alter_column_default",
            "b",
            SAFE,
            "ALTER TABLE t ALTER COLUMN b DROP DEFAULT;",
            "ALTER TABLE t ALTER COLUMN b SET DEFAULT 1;",
        ),
        (
            "alter_column_default",
            "c",
            SAFE,
            "ALTER TABLE t ALTER COLUMN c SET DEFAULT 'x';",
            "ALTER TABLE t ALTER COLUMN c DROP DEFAULT;",
        ),
    ]
    assert migration.reversible


# index rebuilds


def test_changed_index_is_rebuilt_drop_then_create() -> None:
    base = "CREATE TABLE t (a INTEGER, b INTEGER); CREATE INDEX t_idx ON t (a);"
    target = "CREATE TABLE t (a INTEGER, b INTEGER); CREATE UNIQUE INDEX t_idx ON t (a, b);"
    changes = diff_schemas(parse_schema(base), parse_schema(target))
    migration = plan(base, target)

    assert [(change.kind, change.name) for change in changes] == [("change_index", "t_idx")]
    assert [(op.kind, op.risk) for op in migration.operations] == [
        ("drop_index", SAFE),
        ("create_index", LOCK_WARNING),
    ]
    assert all(op.reason.startswith("rebuild") for op in migration.operations)
    assert migration.forward_sql == ("DROP INDEX t_idx;", "CREATE UNIQUE INDEX t_idx ON t (a, b);")
    assert migration.rollback_sql == ("DROP INDEX t_idx;", "CREATE INDEX t_idx ON t (a);")


def test_dropped_index_rollback_recreates_it() -> None:
    operation = only_operation(
        plan("CREATE TABLE t (a INTEGER); CREATE UNIQUE INDEX t_a ON t (a);", "CREATE TABLE t (a INTEGER);")
    )

    assert (operation.kind, operation.risk) == ("drop_index", SAFE)
    assert operation.rollback_sql == "CREATE UNIQUE INDEX t_a ON t (a);"


def test_changed_constraint_is_rebuilt_drop_then_add() -> None:
    migration = plan(
        "CREATE TABLE t (a INTEGER, CONSTRAINT t_a_positive CHECK (a > 0));",
        "CREATE TABLE t (a INTEGER, CONSTRAINT t_a_positive CHECK (a >= 0));",
    )

    assert migration.forward_sql == (
        "ALTER TABLE t DROP CONSTRAINT t_a_positive;",
        "ALTER TABLE t ADD CONSTRAINT t_a_positive CHECK (a >= 0);",
    )
    assert migration.rollback_sql == (
        "ALTER TABLE t DROP CONSTRAINT t_a_positive;",
        "ALTER TABLE t ADD CONSTRAINT t_a_positive CHECK (a > 0);",
    )


# rollback generation


def test_rollback_reverses_forward_order_for_mixed_reversible_plan() -> None:
    base = """
    CREATE TABLE users (id INTEGER PRIMARY KEY, name VARCHAR(50));
    CREATE INDEX users_name_idx ON users (name);
    """
    target = """
    CREATE TABLE users (id BIGINT PRIMARY KEY, name VARCHAR(80), email TEXT);
    CREATE TABLE "Sessions" (token TEXT PRIMARY KEY, user_id BIGINT REFERENCES users);
    CREATE INDEX users_name_idx ON users (name, email);
    """
    migration = plan(base, target)

    assert migration.forward_sql == (
        "DROP INDEX users_name_idx;",
        'CREATE TABLE "Sessions" (token TEXT NOT NULL, user_id BIGINT, CONSTRAINT "Sessions_pkey" PRIMARY KEY (token));',
        "ALTER TABLE users ADD COLUMN email TEXT;",
        "ALTER TABLE users ALTER COLUMN id TYPE BIGINT;",
        "ALTER TABLE users ALTER COLUMN name TYPE VARCHAR(80);",
        'ALTER TABLE "Sessions" ADD CONSTRAINT "Sessions_user_id_fkey" FOREIGN KEY (user_id) REFERENCES users (id);',
        "CREATE INDEX users_name_idx ON users (name, email);",
    )
    assert migration.reversible
    assert migration.risk == LOCK_WARNING
    assert migration.rollback_sql == (
        "DROP INDEX users_name_idx;",
        'ALTER TABLE "Sessions" DROP CONSTRAINT "Sessions_user_id_fkey";',
        "ALTER TABLE users ALTER COLUMN name TYPE VARCHAR(50);",
        "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
        "ALTER TABLE users DROP COLUMN email;",
        'DROP TABLE "Sessions";',
        "CREATE INDEX users_name_idx ON users (name);",
    )


def test_plan_to_dict_reports_every_operation() -> None:
    migration = plan("CREATE TABLE t (a INTEGER);", "CREATE TABLE t (a INTEGER, b TEXT);")

    assert migration.to_dict() == {
        "risk": SAFE,
        "reversible": True,
        "operations": [
            {
                "kind": "add_column",
                "table": "t",
                "name": "b",
                "risk": SAFE,
                "forward_sql": "ALTER TABLE t ADD COLUMN b TEXT;",
                "rollback_sql": "ALTER TABLE t DROP COLUMN b;",
                "reason": "adds a nullable column",
            }
        ],
        "forward_sql": ["ALTER TABLE t ADD COLUMN b TEXT;"],
        "rollback_sql": ["ALTER TABLE t DROP COLUMN b;"],
    }
