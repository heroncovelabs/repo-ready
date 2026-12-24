import unittest

from repo_ready.migration_planner_l23_a02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    OPERATION_KINDS,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diffSchemas,
    planMigration,
)
from repo_ready.sql_schema_model_l23_a02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    VALIDATION_CODES,
    Column,
    Constraint,
    DdlParseError,
    Index,
    Schema,
    SchemaError,
    SchemaValidationError,
    Table,
    parseSchema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT
);
CREATE INDEX users_nickname_idx ON users (nickname);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(operation.kind, operation.table, operation.name) for operation in plan.operations]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self) -> None:
        schema = parseSchema(
            """
            -- comment
            create table Orders (
                ID bigint,
                user_id int4 REFERENCES users ON DELETE CASCADE ON UPDATE NO ACTION,
                total decimal(10, 2) default 0 not null,
                note varchar(20) DEFAULT 'it''s'::text,
                created_at timestamp with time zone default now(),
                "Label" text,
                CONSTRAINT orders_pk PRIMARY KEY (id)
            );
            /* users last: order of statements does not matter */
            CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY);
            """
        )
        self.assertEqual([table.name for table in schema.tables], ["orders", "users"])
        orders = schema.table("orders")
        self.assertEqual(
            orders.columns,
            (
                Column("id", "BIGINT", nullable=False),
                Column("user_id", "INTEGER"),
                Column("total", "NUMERIC(10, 2)", nullable=False, default="0"),
                Column("note", "VARCHAR(20)", default="'it''s'::TEXT"),
                Column("created_at", "TIMESTAMP WITH TIME ZONE", default="NOW()"),
                Column("Label", "TEXT"),
            ),
        )
        self.assertEqual(
            orders.constraints,
            (
                Constraint("orders_pk", PRIMARY_KEY, ("id",)),
                Constraint("orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), on_delete="CASCADE"),
            ),
        )
        self.assertEqual(schema.table("users").constraints, (Constraint("users_pkey", PRIMARY_KEY, ("id",)),))

    def test_parses_indexes_and_table_level_constraints(self) -> None:
        schema = parseSchema(
            """
            CREATE TABLE t (a INT NOT NULL, b INT NOT NULL, UNIQUE (a, b), CONSTRAINT t_b_check UNIQUE (b));
            CREATE UNIQUE INDEX IF NOT EXISTS t_ab_idx ON t (a DESC, b ASC);
            CREATE INDEX t_b_idx ON t (b);
            """
        )
        self.assertEqual(
            schema.table("t").constraints,
            (Constraint("t_a_b_key", UNIQUE, ("a", "b")), Constraint("t_b_check", UNIQUE, ("b",))),
        )
        self.assertEqual(
            schema.indexes,
            (Index("t_ab_idx", "t", ("a", "b"), unique=True, descending=("a",)), Index("t_b_idx", "t", ("b",))),
        )

    def test_rendered_sql_round_trips(self) -> None:
        schema = parseSchema(BASE + 'CREATE TABLE "Order" ("Id" INT PRIMARY KEY, "user" INT REFERENCES users (id));')
        rendered = "\n".join([table.to_sql() for table in schema.tables] + [index.to_sql() for index in schema.indexes])
        self.assertIn('CREATE TABLE "Order" ("Id" INTEGER NOT NULL, "user" INTEGER', rendered)
        self.assertEqual(parseSchema(rendered), schema)

    def test_rejects_unsupported_or_malformed_ddl(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (a INT CHECK (a > 0));",
            "CREATE TABLE t (a INT",
            "CREATE TABLE t ();",
            "CREATE TABLE t (a INT, PRIMARY KEY (a));\nCREATE INDEX ON t (a);",
            "CREATE TABLE t (a TEXT DEFAULT 'unterminated);",
            "CREATE TABLE t (a INT) extra;",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DdlParseError):
                parseSchema(ddl)

    def test_rejects_non_string_ddl(self) -> None:
        with self.assertRaises(TypeError):
            parseSchema(None)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parseSchema(ddl)
        self.assertEqual(caught.exception.code, code)
        self.assertIn(code, VALIDATION_CODES)
        self.assertIsInstance(caught.exception, SchemaError)

    def test_duplicate_table(self) -> None:
        self.assertCode("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, A TEXT);", "duplicate_column")

    def test_quoted_names_keep_case_and_do_not_collide(self) -> None:
        schema = parseSchema('CREATE TABLE t (a INT, "A" TEXT);')
        self.assertEqual(schema.table("t").column_names, ("a", "A"))

    def test_duplicate_constraint_and_primary_key(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, CONSTRAINT c UNIQUE (a), CONSTRAINT c UNIQUE (a));", "duplicate_constraint")
        self.assertCode("CREATE TABLE t (a INT PRIMARY KEY, b INT, CONSTRAINT p PRIMARY KEY (b));", "duplicate_primary_key")

    def test_duplicate_index(self) -> None:
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);", "duplicate_index")

    def test_unknown_index_targets(self) -> None:
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON missing (a);", "unknown_table")
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assertCode("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE o (u INT REFERENCES users (id));",
            "unknown column": "CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE o (u INT REFERENCES users (uid));",
            "no primary key": "CREATE TABLE users (id INT); CREATE TABLE o (u INT REFERENCES users);",
            "not unique": "CREATE TABLE users (id INT PRIMARY KEY, n INT); CREATE TABLE o (u INT REFERENCES users (n));",
            "arity": (
                "CREATE TABLE users (id INT PRIMARY KEY);"
                "CREATE TABLE o (a INT, b INT, FOREIGN KEY (a, b) REFERENCES users (id));"
            ),
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assertCode(ddl, "invalid_foreign_key")

    def test_foreign_key_may_target_unique_index(self) -> None:
        schema = parseSchema(
            "CREATE TABLE users (id INT, n INT); CREATE UNIQUE INDEX users_n ON users (n);"
            "CREATE TABLE o (u INT REFERENCES users (n));"
        )
        self.assertEqual(schema.table("o").constraints[0].ref_columns, ("n",))

    def test_planner_fails_closed_on_invalid_inputs(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            planMigration(BASE, "CREATE TABLE a (x INT); CREATE TABLE a (y INT);")
        self.assertEqual(caught.exception.code, "duplicate_table")
        built = Schema((Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as caught:
            planMigration(built, BASE)
        self.assertEqual(caught.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError) as caught:
            diffSchemas(BASE, BASE + "CREATE TABLE o (u INT REFERENCES ghosts (id));")
        self.assertEqual(caught.exception.code, "invalid_foreign_key")
        with self.assertRaises(TypeError):
            planMigration(BASE, 42)  # type: ignore[arg-type]


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = planMigration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.forward_sql, ())
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.risk, SAFE)

    def test_new_table_with_foreign_key_and_index(self) -> None:
        target = BASE + """
        CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL REFERENCES users (id));
        CREATE INDEX orders_user_idx ON orders (user_id);
        """
        plan = planMigration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "orders", "orders"),
                ("add_constraint", "orders", "orders_user_id_fkey"),
                ("create_index", "orders", "orders_user_idx"),
            ],
        )
        self.assertEqual({operation.risk for operation in plan.operations}, {SAFE})
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER NOT NULL, CONSTRAINT orders_pkey PRIMARY KEY (id));",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id);",
                "CREATE INDEX orders_user_idx ON orders (user_id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX orders_user_idx;",
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
                "DROP TABLE orders;",
            ),
        )

    def test_added_columns_are_classified_by_nullability(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT, active BOOLEAN NOT NULL DEFAULT TRUE")
        plan = planMigration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users", "active"), ("add_column", "users", "bio")])
        self.assertEqual([operation.risk for operation in plan.operations], [LOCK_WARNING, SAFE])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE users DROP COLUMN bio;", "ALTER TABLE users DROP COLUMN active;"),
        )

    def test_added_constraint_on_existing_table_warns(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT UNIQUE")
        (operation,) = diffSchemas(BASE, target)
        self.assertEqual((operation.kind, operation.risk), ("add_constraint", LOCK_WARNING))
        self.assertEqual(operation.forward, ("ALTER TABLE users ADD CONSTRAINT users_nickname_key UNIQUE (nickname);",))
        self.assertEqual(operation.rollback, ("ALTER TABLE users DROP CONSTRAINT users_nickname_key;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "").replace("CREATE INDEX users_nickname_idx ON users (nickname);", "")
        plan = planMigration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_index", "users", "users_nickname_idx"), ("drop_column", "users", "nickname")])
        self.assertEqual([operation.risk for operation in plan.operations], [SAFE, DESTRUCTIVE])
        self.assertEqual(plan.forward_sql, ("DROP INDEX users_nickname_idx;", "ALTER TABLE users DROP COLUMN nickname;"))
        self.assertIsNone(plan.operations[1].rollback)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertEqual(
            plan.summary(),
            {"operations": 2, SAFE: 1, LOCK_WARNING: 0, DESTRUCTIVE: 1, "risk": DESTRUCTIVE, "reversible": False},
        )

    def test_table_drop_removes_foreign_keys_first(self) -> None:
        base = BASE + """
        CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users);
        CREATE TABLE audit (id INT, order_id INT REFERENCES orders);
        """
        plan = planMigration(base, BASE)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "audit", "audit_order_id_fkey"),
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("drop_table", "audit", "audit"),
                ("drop_table", "orders", "orders"),
            ],
        )
        self.assertEqual([operation.risk for operation in plan.operations[2:]], [DESTRUCTIVE, DESTRUCTIVE])
        self.assertEqual(plan.forward_sql[-1], "DROP TABLE orders;")
        self.assertIsNone(plan.rollback_sql)

    def test_constraint_on_dropped_column_is_dropped_before_the_column(self) -> None:
        base = "CREATE TABLE t (a INT, b INT, CONSTRAINT t_key UNIQUE (a, b));"
        target = "CREATE TABLE t (a INT, CONSTRAINT t_key UNIQUE (a));"
        self.assertEqual(
            [(operation.kind, operation.name) for operation in diffSchemas(base, target)],
            [("drop_constraint", "t_key"), ("drop_column", "b"), ("add_constraint", "t_key")],
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("VARCHAR(100)", "VARCHAR(50)")
        (operation,) = diffSchemas(BASE, target)
        self.assertEqual((operation.kind, operation.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(operation.forward, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);",))
        self.assertIsNone(operation.rollback)

    def test_type_change_classification(self) -> None:
        cases = [
            ("INTEGER", "BIGINT", LOCK_WARNING),
            ("BIGINT", "INTEGER", DESTRUCTIVE),
            ("VARCHAR(10)", "VARCHAR(20)", LOCK_WARNING),
            ("VARCHAR(10)", "TEXT", LOCK_WARNING),
            ("VARCHAR(10)", "VARCHAR", LOCK_WARNING),
            ("TEXT", "VARCHAR(10)", DESTRUCTIVE),
            ("NUMERIC(10, 2)", "NUMERIC(12, 2)", LOCK_WARNING),
            ("NUMERIC(10, 2)", "NUMERIC(10, 4)", DESTRUCTIVE),
            ("NUMERIC(10, 2)", "NUMERIC", LOCK_WARNING),
            ("REAL", "DOUBLE PRECISION", LOCK_WARNING),
            ("TEXT", "INTEGER", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                (operation,) = diffSchemas(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual(operation.risk, risk)
                self.assertEqual(operation.reversible, risk == LOCK_WARNING)


class TestIndexChanges(unittest.TestCase):
    def test_changed_index_is_rebuilt(self) -> None:
        target = BASE.replace("ON users (nickname)", "ON users (nickname, email)")
        plan = planMigration(BASE, target)
        (operation,) = plan.operations
        self.assertEqual((operation.kind, operation.risk), ("rebuild_index", LOCK_WARNING))
        self.assertEqual(
            operation.forward,
            ("DROP INDEX users_nickname_idx;", "CREATE INDEX users_nickname_idx ON users (nickname, email);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_nickname_idx;", "CREATE INDEX users_nickname_idx ON users (nickname);"),
        )

    def test_uniqueness_and_sort_order_changes_trigger_rebuild(self) -> None:
        for replacement in ("CREATE UNIQUE INDEX users_nickname_idx ON users (nickname);",
                            "CREATE INDEX users_nickname_idx ON users (nickname DESC);"):
            with self.subTest(replacement):
                target = BASE.replace("CREATE INDEX users_nickname_idx ON users (nickname);", replacement)
                self.assertEqual([op.kind for op in diffSchemas(BASE, target)], ["rebuild_index"])

    def test_index_on_dropped_column_is_dropped_before_the_column(self) -> None:
        target = BASE.replace("nickname TEXT", "handle TEXT").replace("(nickname)", "(handle)")
        plan = planMigration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "users", "users_nickname_idx"),
                ("drop_column", "users", "nickname"),
                ("add_column", "users", "handle"),
                ("create_index", "users", "users_nickname_idx"),
            ],
        )

    def test_new_index_on_existing_table_warns_and_drop_is_reversible(self) -> None:
        target = BASE + "CREATE INDEX users_email_idx ON users (email);"
        (created,) = diffSchemas(BASE, target)
        self.assertEqual((created.kind, created.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(created.rollback, ("DROP INDEX users_email_idx;",))
        (dropped,) = diffSchemas(target, BASE)
        self.assertEqual((dropped.kind, dropped.risk), ("drop_index", SAFE))
        self.assertEqual(dropped.rollback, ("CREATE INDEX users_email_idx ON users (email);",))


class TestRollback(unittest.TestCase):
    def test_lossless_changes_roll_back_in_reverse_order(self) -> None:
        target = """
        CREATE TABLE users (
            id BIGINT PRIMARY KEY,
            email VARCHAR(200) UNIQUE,
            nickname TEXT DEFAULT 'anon' NOT NULL
        );
        CREATE INDEX users_nickname_idx ON users (nickname, id);
        """
        plan = planMigration(BASE, target)
        self.assertEqual(
            [(operation.kind, operation.name, operation.risk) for operation in plan.operations],
            [
                ("alter_column_type", "email", LOCK_WARNING),
                ("alter_column_nullability", "email", SAFE),
                ("alter_column_type", "id", LOCK_WARNING),
                ("alter_column_nullability", "nickname", LOCK_WARNING),
                ("alter_column_default", "nickname", SAFE),
                ("rebuild_index", "users_nickname_idx", LOCK_WARNING),
            ],
        )
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX users_nickname_idx;",
                "CREATE INDEX users_nickname_idx ON users (nickname);",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
            ),
        )

    def test_rollback_of_forward_plan_matches_reverse_plan_statements(self) -> None:
        target = BASE + "CREATE TABLE tags (id INT PRIMARY KEY, name TEXT); CREATE INDEX tags_name_idx ON tags (name);"
        forward = planMigration(BASE, target)
        backward = planMigration(target, BASE)
        self.assertEqual(forward.rollback_sql, ("DROP INDEX tags_name_idx;", "DROP TABLE tags;"))
        self.assertEqual(backward.forward_sql, ("DROP TABLE tags;",))
        self.assertIsNone(backward.rollback_sql)

    def test_replaced_constraint_rolls_back_to_old_definition(self) -> None:
        base = "CREATE TABLE t (a INT, b INT, CONSTRAINT t_key UNIQUE (a));"
        target = "CREATE TABLE t (a INT, b INT, CONSTRAINT t_key UNIQUE (a, b));"
        (operation,) = diffSchemas(base, target)
        self.assertEqual((operation.kind, operation.risk), ("replace_constraint", LOCK_WARNING))
        self.assertEqual(
            operation.forward,
            ("ALTER TABLE t DROP CONSTRAINT t_key;", "ALTER TABLE t ADD CONSTRAINT t_key UNIQUE (a, b);"),
        )
        self.assertEqual(
            operation.rollback,
            ("ALTER TABLE t DROP CONSTRAINT t_key;", "ALTER TABLE t ADD CONSTRAINT t_key UNIQUE (a);"),
        )


class TestDeterminism(unittest.TestCase):
    def test_statement_and_column_order_do_not_change_the_plan(self) -> None:
        target_a = BASE + "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b);"
        target_b = "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b); CREATE TABLE b (id INT PRIMARY KEY);" + BASE
        plan = planMigration(BASE, target_a)
        self.assertEqual(plan, planMigration(BASE, target_b))
        self.assertEqual(plan, planMigration(parseSchema(BASE), parseSchema(target_a)))
        self.assertEqual(
            kinds(plan),
            [("create_table", "a", "a"), ("create_table", "b", "b"), ("add_constraint", "a", "a_b_id_fkey")],
        )

    def test_every_operation_uses_known_kind_and_risk(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT, extra INT);
        CREATE TABLE posts (id INT PRIMARY KEY, user_id BIGINT REFERENCES users);
        CREATE INDEX posts_user_idx ON posts (user_id);
        """
        for operation in diffSchemas(BASE, target):
            with self.subTest(operation=operation.name):
                self.assertIn(operation.kind, OPERATION_KINDS)
                self.assertIn(operation.risk, RISK_LEVELS)
                self.assertTrue(operation.forward)
                self.assertEqual(operation.reversible, operation.risk != DESTRUCTIVE)


if __name__ == "__main__":
    unittest.main()
