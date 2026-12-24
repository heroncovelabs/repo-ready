import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    IrreversibleMigrationError,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaParseError,
    SchemaValidationError,
    Table,
    parse_schema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    nickname TEXT
);
CREATE INDEX idx_users_email ON users (email);
"""


def kinds(plan) -> list[tuple[str, str]]:
    return [(operation.kind, operation.target) for operation in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_indexes(self) -> None:
        schema = parse_schema(BASE)
        users = schema.table("users")
        self.assertEqual([column.name for column in users.columns], ["id", "email", "nickname"])
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(100)", nullable=False))
        self.assertEqual(users.constraints, (Constraint("pk_users", PRIMARY_KEY, ("id",)),))
        self.assertEqual(schema.indexes, (Index("idx_users_email", "users", ("email",)),))

    def test_normalizes_case_aliases_and_whitespace(self) -> None:
        loose = parse_schema(
            "create table IF NOT EXISTS Users (ID int4 primary key, EMAIL character varying ( 100 ) not null,"
            " nickname text); -- comment\n/* block */ create index IDX_USERS_EMAIL on USERS (Email)"
        )
        self.assertEqual(loose, parse_schema(BASE))

    def test_table_constraints_and_defaults(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE accounts (id BIGINT, code TEXT UNIQUE, PRIMARY KEY (id));
            CREATE TABLE orders (
                id BIGINT NOT NULL,
                account_id BIGINT REFERENCES accounts (id),
                total NUMERIC(10, 2) DEFAULT 0,
                delta INTEGER DEFAULT -1,
                created_at TIMESTAMP DEFAULT now(),
                note TEXT DEFAULT 'n/a',
                CONSTRAINT orders_pk PRIMARY KEY (id),
                CONSTRAINT orders_code_fk FOREIGN KEY (note) REFERENCES accounts (code)
            );
            CREATE UNIQUE INDEX idx_orders_account ON orders (account_id, created_at);
            """
        )
        orders = schema.table("orders")
        self.assertEqual(orders.column("total"), Column("total", "NUMERIC(10,2)", default="0"))
        self.assertEqual(orders.column("delta").default, "-1")
        self.assertEqual(orders.column("created_at").default, "NOW()")
        self.assertEqual(orders.column("note").default, "'n/a'")
        self.assertEqual(
            [(constraint.name, constraint.kind) for constraint in orders.constraints],
            [("fk_orders_account_id", FOREIGN_KEY), ("orders_pk", PRIMARY_KEY), ("orders_code_fk", FOREIGN_KEY)],
        )
        self.assertEqual(schema.table("accounts").constraints[0], Constraint("uq_accounts_code", UNIQUE, ("code",)))
        self.assertTrue(schema.indexes[0].unique)

    def test_quoted_identifiers_keep_case_and_render_quoted(self) -> None:
        table = parse_schema('CREATE TABLE "Order" ("Id" INTEGER)').table("Order")
        self.assertEqual(table.to_sql(), 'CREATE TABLE "Order" ("Id" INTEGER);')

    def test_rejects_unsupported_or_malformed_ddl(self) -> None:
        for sql in (
            "DROP TABLE users",
            "CREATE VIEW v AS SELECT 1",
            "CREATE TABLE t (id INTEGER CHECK (id > 0))",
            "CREATE TABLE t (id INTEGER",
            "CREATE TABLE t (id INTEGER) CREATE TABLE u (id INTEGER)",
            'CREATE TABLE "t (id INTEGER)',
        ):
            with self.subTest(sql=sql), self.assertRaises(SchemaParseError):
                parse_schema(sql)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, sql: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(sql)
        self.assertEqual(caught.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (id INTEGER); CREATE TABLE T (id INTEGER);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid("CREATE TABLE t (id INTEGER, ID TEXT);", "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assert_invalid(
            "CREATE TABLE t (a INTEGER, b INTEGER); CREATE INDEX i ON t (a); CREATE INDEX i ON t (b);",
            "duplicate_index",
        )

    def test_index_on_unknown_table_or_column(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INTEGER); CREATE INDEX i ON missing (a);", "unknown_table")
        self.assert_invalid("CREATE TABLE t (a INTEGER); CREATE INDEX i ON t (b);", "unknown_column")

    def test_constraint_on_unknown_column(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INTEGER, PRIMARY KEY (b));", "unknown_column")

    def test_multiple_primary_keys(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INTEGER PRIMARY KEY, b INTEGER, PRIMARY KEY (b));", "duplicate_constraint")
        self.assert_invalid(
            "CREATE TABLE t (a INTEGER PRIMARY KEY, b INTEGER, CONSTRAINT other PRIMARY KEY (b));",
            "multiple_primary_keys",
        )

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INTEGER REFERENCES missing (id));", "invalid_foreign_key")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_invalid(
            "CREATE TABLE p (id INTEGER PRIMARY KEY); CREATE TABLE c (pid INTEGER REFERENCES p (nope));",
            "invalid_foreign_key",
        )

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_invalid(
            "CREATE TABLE p (id INTEGER PRIMARY KEY); CREATE TABLE c (a INTEGER, FOREIGN KEY (a) REFERENCES p (id, id));",
            "invalid_foreign_key",
        )

    def test_foreign_key_must_target_a_key(self) -> None:
        self.assert_invalid(
            "CREATE TABLE p (id INTEGER PRIMARY KEY, name TEXT); CREATE TABLE c (n TEXT REFERENCES p (name));",
            "invalid_foreign_key",
        )

    def test_foreign_key_may_target_unique_index(self) -> None:
        schema = parse_schema(
            "CREATE TABLE p (name TEXT); CREATE UNIQUE INDEX p_name ON p (name);"
            " CREATE TABLE c (n TEXT REFERENCES p (name));"
        )
        self.assertIsNotNone(schema.table("c"))

    def test_programmatic_schema_is_validated(self) -> None:
        table = Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))
        with self.assertRaises(SchemaValidationError) as caught:
            Schema((table,))
        self.assertEqual(caught.exception.code, "duplicate_column")

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, BASE + "CREATE TABLE users (id INTEGER);")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.rollback_sql(), ())

    def test_add_table_and_nullable_column_are_safe(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT") + "CREATE TABLE tags (id INTEGER PRIMARY KEY);"
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users.bio"), ("create_table", "tags")])
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "CREATE TABLE tags (id INTEGER NOT NULL, CONSTRAINT pk_tags PRIMARY KEY (id));",
            ),
        )

    def test_not_null_column_is_a_lock_warning(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, active BOOLEAN NOT NULL DEFAULT TRUE")
        (operation,) = plan_migration(BASE, target).operations
        self.assertEqual(operation.risk, LOCK_WARNING)
        self.assertEqual(operation.forward_sql, "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;")

    def test_new_tables_are_created_in_foreign_key_order(self) -> None:
        target = BASE + (
            "CREATE TABLE comments (id INTEGER PRIMARY KEY, post_id INTEGER REFERENCES posts (id));"
            "CREATE TABLE posts (id INTEGER PRIMARY KEY, author_id INTEGER REFERENCES users (id));"
            "CREATE INDEX idx_comments_post ON comments (post_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("create_table", "posts"), ("create_table", "comments"), ("create_index", "idx_comments_post")],
        )
        self.assertEqual(plan.max_risk, SAFE)

    def test_foreign_key_cycle_between_new_tables_fails_closed(self) -> None:
        target = BASE + (
            "CREATE TABLE a (id INTEGER PRIMARY KEY, b_id INTEGER REFERENCES b (id));"
            "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a (id));"
        )
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, target)
        self.assertEqual(caught.exception.code, "foreign_key_cycle")

    def test_new_foreign_key_on_existing_table_follows_new_table(self) -> None:
        base = "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER);"
        target = (
            "CREATE TABLE users (id INTEGER PRIMARY KEY);"
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users (id));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(kinds(plan), [("create_table", "users"), ("add_constraint", "fk_orders_user_id")])
        self.assertEqual(
            plan.forward_sql[1],
            "ALTER TABLE orders ADD CONSTRAINT fk_orders_user_id FOREIGN KEY (user_id) REFERENCES users (id);",
        )
        self.assertEqual(plan.operations[1].risk, LOCK_WARNING)


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    nickname TEXT", ""))
        (operation,) = plan.operations
        self.assertEqual((operation.kind, operation.target, operation.risk), ("drop_column", "users.nickname", DESTRUCTIVE))
        self.assertEqual(operation.forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(operation.rollback_sql)
        self.assertFalse(plan.is_reversible)
        with self.assertRaises(IrreversibleMigrationError) as caught:
            plan.rollback_sql()
        self.assertEqual(caught.exception.operations, plan.operations)

    def test_table_drop_removes_referencing_foreign_keys_first(self) -> None:
        base = (
            "CREATE TABLE teams (id INTEGER PRIMARY KEY);"
            "CREATE TABLE members (id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams (id));"
            "CREATE TABLE badges (id INTEGER PRIMARY KEY, team_id INTEGER REFERENCES teams (id));"
        )
        target = "CREATE TABLE members (id INTEGER PRIMARY KEY, team_id INTEGER);"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [("drop_constraint", "fk_members_team_id"), ("drop_table", "badges"), ("drop_table", "teams")],
        )
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_type_widening_is_reversible_lock_warning(self) -> None:
        for old, new in (("INTEGER", "BIGINT"), ("VARCHAR(10)", "VARCHAR(20)"), ("VARCHAR(10)", "TEXT"),
                         ("NUMERIC(5,2)", "NUMERIC(8,3)"), ("REAL", "DOUBLE PRECISION")):
            with self.subTest(old=old, new=new):
                (operation,) = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});").operations
                self.assertEqual(operation.kind, "alter_column_type")
                self.assertEqual(operation.risk, LOCK_WARNING)
                self.assertEqual(operation.forward_sql, f"ALTER TABLE t ALTER COLUMN c TYPE {new};")
                self.assertEqual(operation.rollback_sql, f"ALTER TABLE t ALTER COLUMN c TYPE {old};")

    def test_type_narrowing_or_conversion_is_destructive(self) -> None:
        for old, new in (("BIGINT", "INTEGER"), ("VARCHAR(20)", "VARCHAR(10)"), ("TEXT", "VARCHAR(10)"),
                         ("NUMERIC(8,3)", "NUMERIC(8,2)"), ("TEXT", "INTEGER")):
            with self.subTest(old=old, new=new):
                (operation,) = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});").operations
                self.assertEqual(operation.risk, DESTRUCTIVE)
                self.assertIsNone(operation.rollback_sql)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = BASE.replace("ON users (email)", "ON users (email, nickname)").replace(
            "CREATE INDEX", "CREATE UNIQUE INDEX"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_index", "idx_users_email"), ("create_index", "idx_users_email")])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX idx_users_email;", "CREATE UNIQUE INDEX idx_users_email ON users (email, nickname);"),
        )
        self.assertEqual(plan.operations[1].risk, LOCK_WARNING)
        self.assertEqual(
            plan.rollback_sql(),
            ("DROP INDEX idx_users_email;", "CREATE INDEX idx_users_email ON users (email);"),
        )

    def test_rebuild_waits_for_new_column(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, tenant INTEGER").replace(
            "ON users (email)", "ON users (tenant, email)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "idx_users_email"), ("add_column", "users.tenant"), ("create_index", "idx_users_email")],
        )

    def test_index_drop_before_column_drop(self) -> None:
        base = BASE + "CREATE INDEX idx_users_nick ON users (nickname);"
        plan = plan_migration(base, BASE.replace(",\n    nickname TEXT", ""))
        self.assertEqual(kinds(plan), [("drop_index", "idx_users_nick"), ("drop_column", "users.nickname")])
        self.assertEqual(plan.operations[0].rollback_sql, "CREATE INDEX idx_users_nick ON users (nickname);")

    def test_indexes_of_dropped_tables_are_not_dropped_separately(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE other (id INTEGER);")
        self.assertEqual(kinds(plan), [("drop_table", "users"), ("create_table", "other")])


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_lossless_steps(self) -> None:
        target = (
            BASE.replace("nickname TEXT", "nickname TEXT NOT NULL DEFAULT 'anon', bio TEXT")
            .replace("VARCHAR(100)", "VARCHAR(255)")
            + "CREATE TABLE tags (id INTEGER PRIMARY KEY);"
            + "CREATE INDEX idx_users_bio ON users (bio);"
        )
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",
                "ALTER TABLE users ALTER COLUMN nickname SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",
                "CREATE INDEX idx_users_bio ON users (bio);",
                "CREATE TABLE tags (id INTEGER NOT NULL, CONSTRAINT pk_tags PRIMARY KEY (id));",
            ),
        )
        self.assertEqual(
            plan.rollback_sql(),
            (
                "DROP TABLE tags;",
                "DROP INDEX idx_users_bio;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN bio;",
            ),
        )
        self.assertEqual(
            [operation.risk for operation in plan.operations],
            [SAFE, LOCK_WARNING, LOCK_WARNING, SAFE, LOCK_WARNING, SAFE],
        )

    def test_rollback_of_plan_restores_base(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT UNIQUE") + "CREATE TABLE tags (id INTEGER);"
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql(), backward.forward_sql)

    def test_constraint_change_is_reversible(self) -> None:
        base = "CREATE TABLE t (a INTEGER, b INTEGER, CONSTRAINT t_key UNIQUE (a));"
        target = "CREATE TABLE t (a INTEGER, b INTEGER, CONSTRAINT t_key UNIQUE (a, b));"
        plan = plan_migration(base, target)
        self.assertEqual(kinds(plan), [("drop_constraint", "t_key"), ("add_constraint", "t_key")])
        self.assertEqual(
            plan.rollback_sql(),
            ("ALTER TABLE t DROP CONSTRAINT t_key;", "ALTER TABLE t ADD CONSTRAINT t_key UNIQUE (a);"),
        )


class TestDeterminism(unittest.TestCase):
    def test_plan_ignores_statement_order(self) -> None:
        base = "CREATE TABLE b (id INTEGER); CREATE TABLE a (id INTEGER); CREATE TABLE c (id INTEGER);"
        target_one = "CREATE TABLE z (id INTEGER); CREATE TABLE y (id INTEGER, x TEXT, w TEXT);"
        target_two = "CREATE TABLE y (id INTEGER, x TEXT, w TEXT); CREATE TABLE z (id INTEGER);"
        plan = plan_migration(base, target_one)
        self.assertEqual(plan, plan_migration(base, target_two))
        self.assertEqual(
            kinds(plan),
            [("drop_table", "a"), ("drop_table", "b"), ("drop_table", "c"), ("create_table", "y"), ("create_table", "z")],
        )

    def test_accepts_schema_objects(self) -> None:
        self.assertEqual(plan_migration(parse_schema(BASE), parse_schema(BASE)).operations, ())


if __name__ == "__main__":
    unittest.main()
