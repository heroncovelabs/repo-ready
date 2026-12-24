import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    DDLParseError,
    Index,
    SchemaError,
    SchemaValidationError,
    Table,
    build_schema,
    parse_schema,
)

USERS = "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE);"


def operations(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(step.operation, step.table, step.name) for step in plan.steps]


class TestParser(unittest.TestCase):
    def test_parses_columns_and_normalizes_types(self) -> None:
        schema = parse_schema(
            """
            -- comment
            CREATE TABLE IF NOT EXISTS Items (
                id INT8 PRIMARY KEY,
                label CHARACTER VARYING(40) NOT NULL DEFAULT 'x',
                price DECIMAL(10,2) DEFAULT NULL, /* block comment */
                active BOOL DEFAULT TRUE,
                seen_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
            );
            """
        )
        table = schema.table("items")
        self.assertIsNotNone(table)
        self.assertEqual(
            table.columns,
            (
                Column("id", "BIGINT", nullable=False),
                Column("label", "VARCHAR(40)", nullable=False, default="'x'"),
                Column("price", "NUMERIC(10, 2)"),
                Column("active", "BOOLEAN", default="true"),
                Column("seen_at", "TIMESTAMP WITH TIME ZONE", default="now()"),
            ),
        )

    def test_names_constraints_and_resolves_foreign_key_to_primary_key(self) -> None:
        schema = parse_schema(
            USERS
            + """
            CREATE TABLE orders (
                id INTEGER,
                user_id INTEGER REFERENCES users ON DELETE CASCADE ON UPDATE NO ACTION,
                total NUMERIC CHECK (total >= 0),
                PRIMARY KEY (id)
            );
            """
        )
        orders = schema.table("orders")
        self.assertEqual(
            orders.constraints,
            (
                Constraint("orders_pkey", PRIMARY_KEY, ("id",)),
                Constraint("orders_total_check", CHECK, ("total",), expression="total >= 0"),
                Constraint("orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), on_delete="CASCADE"),
            ),
        )
        self.assertFalse(orders.column("id").nullable)
        self.assertEqual(schema.table("users").constraint("users_email_key"), Constraint("users_email_key", UNIQUE, ("email",)))

    def test_explicit_constraint_names_and_quoted_identifiers(self) -> None:
        schema = parse_schema('CREATE TABLE "Event Log" ("ID" INTEGER CONSTRAINT log_pk PRIMARY KEY);')
        table = schema.table("Event Log")
        self.assertEqual(table.column("ID").data_type, "INTEGER")
        self.assertEqual(table.primary_key.name, "log_pk")

    def test_parses_indexes_sorted_by_name(self) -> None:
        schema = parse_schema(
            USERS + "CREATE INDEX z_idx ON users (email); CREATE UNIQUE INDEX IF NOT EXISTS a_idx ON users (email, id);"
        )
        self.assertEqual(
            schema.indexes,
            (Index("a_idx", "users", ("email", "id"), unique=True), Index("z_idx", "users", ("email",))),
        )

    def test_equivalent_ddl_produces_equal_schemas(self) -> None:
        first = parse_schema("CREATE TABLE b (id int primary key); CREATE TABLE a (x bool, y int default null);")
        second = parse_schema("create table A (X BOOLEAN, Y INTEGER);\ncreate table B (ID INTEGER NOT NULL, PRIMARY KEY (ID))")
        self.assertEqual(first, second)

    def test_parse_errors(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INTEGER",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (name TEXT DEFAULT 'oops);",
            "CREATE TABLE t (id INTEGER CONSTRAINT c);",
            "CREATE TABLE t (id INTEGER) CREATE TABLE u (id INTEGER);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError):
                parse_schema(ddl)

    def test_parse_error_is_a_schema_error(self) -> None:
        self.assertTrue(issubclass(DDLParseError, SchemaError))
        self.assertTrue(issubclass(SchemaValidationError, SchemaError))


class TestValidation(unittest.TestCase):
    def assertInvalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assertInvalid(USERS + USERS, "duplicate_table")

    def test_duplicate_table_after_case_folding(self) -> None:
        self.assertInvalid("CREATE TABLE t (id INTEGER); CREATE TABLE T (id INTEGER);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assertInvalid("CREATE TABLE t (id INTEGER, ID TEXT);", "duplicate_column")

    def test_duplicate_constraint_and_index(self) -> None:
        self.assertInvalid("CREATE TABLE t (a INTEGER CONSTRAINT c UNIQUE, b INTEGER CONSTRAINT c UNIQUE);", "duplicate_constraint")
        self.assertInvalid(USERS + "CREATE INDEX i ON users (id); CREATE INDEX i ON users (email);", "duplicate_index")

    def test_multiple_primary_keys(self) -> None:
        self.assertInvalid("CREATE TABLE t (a INTEGER PRIMARY KEY, b INTEGER, PRIMARY KEY (b));", "multiple_primary_keys")

    def test_unknown_index_table_and_columns(self) -> None:
        self.assertInvalid("CREATE INDEX i ON missing (id);", "unknown_table")
        self.assertInvalid(USERS + "CREATE INDEX i ON users (missing);", "unknown_column")
        self.assertInvalid("CREATE TABLE t (a INTEGER, UNIQUE (b));", "unknown_column")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE o (u INTEGER REFERENCES missing (id));",
            "unknown column": USERS + "CREATE TABLE o (u INTEGER REFERENCES users (missing));",
            "no primary key": "CREATE TABLE p (id INTEGER); CREATE TABLE o (u INTEGER REFERENCES p);",
            "not unique": "CREATE TABLE p (id INTEGER, x INTEGER); CREATE TABLE o (u INTEGER REFERENCES p (x));",
            "arity": USERS + "CREATE TABLE o (a INTEGER, b TEXT, FOREIGN KEY (a, b) REFERENCES users (id));",
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assertInvalid(ddl, "invalid_foreign_key")

    def test_foreign_key_may_target_unique_index_and_be_declared_before_target(self) -> None:
        schema = parse_schema(
            "CREATE TABLE o (code TEXT REFERENCES p (code)); CREATE TABLE p (code TEXT); CREATE UNIQUE INDEX p_code ON p (code);"
        )
        self.assertEqual(schema.table("o").constraints[0].ref_columns, ("code",))

    def test_build_schema_validates_constructed_tables(self) -> None:
        table = Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))
        with self.assertRaises(SchemaValidationError) as caught:
            build_schema([table])
        self.assertEqual(caught.exception.code, "duplicate_column")

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(USERS, USERS + "CREATE TABLE o (u INTEGER REFERENCES ghosts (id));")
        self.assertEqual(caught.exception.code, "invalid_foreign_key")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(USERS, USERS)
        self.assertEqual(plan.steps, ())
        self.assertEqual(plan.risk, SAFE)
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.rollback_sql, ())

    def test_create_table_with_foreign_key_and_index(self) -> None:
        target = USERS + (
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users (id));"
            "CREATE INDEX orders_user_idx ON orders (user_id);"
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER NOT NULL, CONSTRAINT orders_pkey PRIMARY KEY (id));",
                "CREATE INDEX orders_user_idx ON orders (user_id);",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, SAFE, SAFE])

    def test_add_nullable_column_is_safe(self) -> None:
        target = "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, bio TEXT);"
        (step,) = diff_schemas(USERS, target)
        self.assertEqual((step.operation, step.risk), ("add_column", SAFE))
        self.assertEqual(step.forward_sql, "ALTER TABLE users ADD COLUMN bio TEXT;")
        self.assertEqual(step.rollback_sql, "ALTER TABLE users DROP COLUMN bio;")

    def test_add_not_null_column_without_default_warns(self) -> None:
        base = "CREATE TABLE t (id INTEGER);"
        (with_default,) = diff_schemas(base, "CREATE TABLE t (id INTEGER, n INTEGER NOT NULL DEFAULT 0);")
        (without_default,) = diff_schemas(base, "CREATE TABLE t (id INTEGER, n INTEGER NOT NULL);")
        self.assertEqual(with_default.risk, SAFE)
        self.assertEqual(with_default.forward_sql, "ALTER TABLE t ADD COLUMN n INTEGER DEFAULT 0 NOT NULL;")
        self.assertEqual(without_default.risk, LOCK_WARNING)

    def test_new_constraint_on_existing_table_warns(self) -> None:
        (step,) = diff_schemas("CREATE TABLE t (a INTEGER);", "CREATE TABLE t (a INTEGER UNIQUE);")
        self.assertEqual((step.operation, step.risk), ("add_constraint", LOCK_WARNING))
        self.assertEqual(step.forward_sql, "ALTER TABLE t ADD CONSTRAINT t_a_key UNIQUE (a);")
        self.assertEqual(step.rollback_sql, "ALTER TABLE t DROP CONSTRAINT t_a_key;")

    def test_quotes_identifiers_that_need_it(self) -> None:
        (step,) = diff_schemas("", 'CREATE TABLE "Order" ("Total" INTEGER);')
        self.assertEqual(step.forward_sql, 'CREATE TABLE "Order" ("Total" INTEGER);')


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(USERS, "CREATE TABLE users (id INTEGER PRIMARY KEY);")
        self.assertEqual(
            operations(plan),
            [("drop_constraint", "users", "users_email_key"), ("drop_column", "users", "email")],
        )
        drop = plan.steps[1]
        self.assertEqual(drop.risk, DESTRUCTIVE)
        self.assertEqual(drop.forward_sql, "ALTER TABLE users DROP COLUMN email;")
        self.assertIsNone(drop.rollback_sql)
        self.assertFalse(drop.reversible)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.irreversible_steps, (drop,))
        self.assertEqual(plan.rollback_sql, ())

    def test_drop_table_drops_its_foreign_keys_first(self) -> None:
        base = USERS + "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users);"
        plan = plan_migration(base, USERS)
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;", "DROP TABLE orders;"),
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, DESTRUCTIVE])

    def test_type_changes(self) -> None:
        cases = [
            ("VARCHAR(10)", "VARCHAR(20)", LOCK_WARNING),
            ("VARCHAR(10)", "TEXT", LOCK_WARNING),
            ("VARCHAR(10)", "VARCHAR", LOCK_WARNING),
            ("INTEGER", "BIGINT", LOCK_WARNING),
            ("REAL", "DOUBLE PRECISION", LOCK_WARNING),
            ("NUMERIC(10, 2)", "NUMERIC(12, 3)", LOCK_WARNING),
            ("VARCHAR(20)", "VARCHAR(10)", DESTRUCTIVE),
            ("BIGINT", "INTEGER", DESTRUCTIVE),
            ("NUMERIC(10, 2)", "NUMERIC(10, 3)", DESTRUCTIVE),
            ("NUMERIC", "NUMERIC(10, 2)", DESTRUCTIVE),
            ("TEXT", "INTEGER", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                (step,) = diff_schemas(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual((step.operation, step.risk), ("alter_column_type", risk))
                self.assertEqual(step.forward_sql, f"ALTER TABLE t ALTER COLUMN c TYPE {new};")
                expected_rollback = f"ALTER TABLE t ALTER COLUMN c TYPE {old};" if risk == LOCK_WARNING else None
                self.assertEqual(step.rollback_sql, expected_rollback)


class TestIndexChanges(unittest.TestCase):
    def test_redefined_index_is_rebuilt(self) -> None:
        base = USERS + "CREATE INDEX users_email_idx ON users (email);"
        target = USERS + "CREATE UNIQUE INDEX users_email_idx ON users (email, id);"
        plan = plan_migration(base, target)
        self.assertEqual(
            operations(plan),
            [("drop_index", "users", "users_email_idx"), ("create_index", "users", "users_email_idx")],
        )
        self.assertEqual([step.risk for step in plan.steps], [LOCK_WARNING, LOCK_WARNING])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX users_email_idx;", "CREATE UNIQUE INDEX users_email_idx ON users (email, id);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )

    def test_added_and_dropped_indexes(self) -> None:
        base = USERS + "CREATE INDEX old_idx ON users (email);"
        target = USERS + "CREATE INDEX new_idx ON users (id);"
        plan = plan_migration(base, target)
        self.assertEqual(operations(plan), [("drop_index", "users", "old_idx"), ("create_index", "users", "new_idx")])

    def test_indexes_of_dropped_table_go_with_the_table(self) -> None:
        base = USERS + "CREATE TABLE t (a INTEGER); CREATE INDEX t_a ON t (a);"
        self.assertEqual(operations(plan_migration(base, USERS)), [("drop_table", "t", "t")])


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_lossless_plan(self) -> None:
        base = "CREATE TABLE t (id INTEGER PRIMARY KEY, name VARCHAR(10), score INTEGER NOT NULL);"
        target = (
            "CREATE TABLE t (id INTEGER PRIMARY KEY, name VARCHAR(50) NOT NULL DEFAULT 'anon', score INTEGER, extra TEXT);"
            "CREATE INDEX t_name ON t (name);"
        )
        plan = plan_migration(base, target)
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.risk, LOCK_WARNING)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t ADD COLUMN extra TEXT;",
                "ALTER TABLE t ALTER COLUMN name TYPE VARCHAR(50);",
                "ALTER TABLE t ALTER COLUMN name SET DEFAULT 'anon';",
                "ALTER TABLE t ALTER COLUMN name SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN score DROP NOT NULL;",
                "CREATE INDEX t_name ON t (name);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX t_name;",
                "ALTER TABLE t ALTER COLUMN score SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN name DROP NOT NULL;",
                "ALTER TABLE t ALTER COLUMN name DROP DEFAULT;",
                "ALTER TABLE t ALTER COLUMN name TYPE VARCHAR(10);",
                "ALTER TABLE t DROP COLUMN extra;",
            ),
        )

    def test_rollback_of_new_table_drops_its_foreign_key_first(self) -> None:
        target = USERS + "CREATE TABLE tags (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users);"
        self.assertEqual(
            plan_migration(USERS, target).rollback_sql,
            ("ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;", "DROP TABLE tags;"),
        )

    def test_redefined_constraint_is_dropped_then_added(self) -> None:
        base = "CREATE TABLE t (a INTEGER, CONSTRAINT a_positive CHECK (a > 0));"
        target = "CREATE TABLE t (a INTEGER, CONSTRAINT a_positive CHECK (a >= 0));"
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT a_positive;",
                "ALTER TABLE t ADD CONSTRAINT a_positive CHECK (a >= 0);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT a_positive;",
                "ALTER TABLE t ADD CONSTRAINT a_positive CHECK (a > 0);",
            ),
        )

    def test_default_changes_restore_previous_default(self) -> None:
        (step,) = diff_schemas("CREATE TABLE t (a INTEGER DEFAULT 1);", "CREATE TABLE t (a INTEGER DEFAULT 2);")
        self.assertEqual((step.operation, step.risk), ("set_column_default", SAFE))
        self.assertEqual(step.rollback_sql, "ALTER TABLE t ALTER COLUMN a SET DEFAULT 1;")
        (step,) = diff_schemas("CREATE TABLE t (a INTEGER DEFAULT 1);", "CREATE TABLE t (a INTEGER);")
        self.assertEqual(step.operation, "drop_column_default")
        self.assertEqual(step.forward_sql, "ALTER TABLE t ALTER COLUMN a DROP DEFAULT;")


class TestDeterminism(unittest.TestCase):
    def test_declaration_order_does_not_change_plan(self) -> None:
        base = "CREATE TABLE b (id INTEGER); CREATE TABLE a (id INTEGER);"
        target_one = "CREATE TABLE d (id INTEGER); CREATE TABLE c (id INTEGER); CREATE INDEX y ON d (id); CREATE INDEX x ON c (id);"
        target_two = "CREATE INDEX x ON c (id); CREATE TABLE c (id INTEGER); CREATE INDEX y ON d (id); CREATE TABLE d (id INTEGER);"
        first = plan_migration(base, target_one)
        self.assertEqual(first, plan_migration(base, target_two))
        self.assertEqual(
            operations(first),
            [
                ("create_table", "c", "c"),
                ("create_table", "d", "d"),
                ("drop_table", "a", "a"),
                ("drop_table", "b", "b"),
                ("create_index", "c", "x"),
                ("create_index", "d", "y"),
            ],
        )

    def test_accepts_schema_objects(self) -> None:
        self.assertEqual(plan_migration(parse_schema(USERS), parse_schema("")).forward_sql, ("DROP TABLE users;",))

    def test_every_step_has_known_risk(self) -> None:
        base = USERS + "CREATE INDEX e ON users (email);"
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, note TEXT NOT NULL); CREATE TABLE z (id INTEGER);"
        for step in plan_migration(base, target).steps:
            self.assertIn(step.risk, RISK_LEVELS)


if __name__ == "__main__":
    unittest.main()
