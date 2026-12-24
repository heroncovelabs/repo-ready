import unittest

from repo_ready.migration_planner_l23_a02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    MigrationPlan,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_a02 import (
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
)

BASE_DDL = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    nickname TEXT
);
CREATE INDEX users_email_idx ON users (email);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


class TestParseDDL(unittest.TestCase):
    def test_normalizes_identifiers_types_and_constraints(self) -> None:
        schema = parse_ddl(
            """
            -- comment
            CREATE TABLE IF NOT EXISTS "Accounts" (
                ID int,
                Balance decimal(12,2) default 0 /* inline */,
                status character varying ( 20 ) DEFAULT 'open',
                CONSTRAINT accounts_pk PRIMARY KEY (id)
            );
            """
        )
        table = schema.table("accounts")
        self.assertIsNotNone(table)
        self.assertEqual(
            table.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("balance", "NUMERIC(12, 2)", default="0"),
                Column("status", "VARCHAR(20)", default="'open'"),
            ),
        )
        self.assertEqual(table.constraints, (Constraint("accounts_pk", "primary_key", ("id",)),))

    def test_column_constraints_get_default_names(self) -> None:
        schema = parse_ddl(
            """
            CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT UNIQUE);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                user_id INTEGER REFERENCES users (id) ON DELETE CASCADE,
                total NUMERIC CHECK (TOTAL>=0),
                CHECK (id > 0)
            );
            """
        )
        self.assertEqual(
            schema.table("users").constraints,
            (
                Constraint("users_email_key", "unique", ("email",)),
                Constraint("users_pkey", "primary_key", ("id",)),
            ),
        )
        self.assertEqual(
            schema.table("orders").constraints,
            (
                Constraint("orders_check", "check", expression="id > 0"),
                Constraint("orders_pkey", "primary_key", ("id",)),
                Constraint("orders_total_check", "check", ("total",), expression="total >= 0"),
                Constraint(
                    "orders_user_id_fkey", "foreign_key", ("user_id",), "users", ("id",),
                    actions=("ON DELETE CASCADE",),
                ),
            ),
        )

    def test_parses_indexes_sorted_by_name(self) -> None:
        schema = parse_ddl(
            BASE_DDL + "CREATE UNIQUE INDEX IF NOT EXISTS a_idx ON users (nickname ASC, id DESC);"
        )
        self.assertEqual(
            schema.indexes,
            (
                Index("a_idx", "users", ("nickname", "id DESC"), unique=True),
                Index("users_email_idx", "users", ("email",)),
            ),
        )

    def test_statement_order_does_not_change_the_model(self) -> None:
        forward = parse_ddl("CREATE TABLE b (id INTEGER); CREATE TABLE a (id INTEGER);")
        backward = parse_ddl("CREATE TABLE a (id INTEGER); CREATE TABLE b (id INTEGER);")
        self.assertEqual(forward, backward)
        self.assertEqual([t.name for t in forward.tables], ["a", "b"])

    def test_syntax_errors_raise_parse_error(self) -> None:
        cases = {
            "DROP TABLE users;": "unsupported",
            "CREATE TABLE t (name TEXT DEFAULT 'oops);": "unterminated string",
            "CREATE TABLE t (id INTEGER REFERENCES users);": "target columns",
            "CREATE TABLE t (id INTEGER": "end of input",
            "CREATE TABLE t (id INTEGER BOGUS(1) extra stuff ,);": "expected identifier",
        }
        for ddl, fragment in cases.items():
            with self.subTest(ddl=ddl):
                with self.assertRaises(DDLParseError) as ctx:
                    parse_ddl(ddl)
                self.assertEqual(ctx.exception.code, "parse_error")
                self.assertIn(fragment, str(ctx.exception))


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (id INTEGER); CREATE TABLE T (id INTEGER);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid('CREATE TABLE t (id INTEGER, "ID" TEXT);', "duplicate_column")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (id INTEGER, u INTEGER REFERENCES users (id));", "invalid_foreign_key")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_invalid(
            "CREATE TABLE users (id INTEGER PRIMARY KEY);"
            "CREATE TABLE t (u INTEGER REFERENCES users (uid));",
            "invalid_foreign_key",
        )

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_invalid(
            "CREATE TABLE users (id INTEGER PRIMARY KEY);"
            "CREATE TABLE t (a INTEGER, b INTEGER, FOREIGN KEY (a, b) REFERENCES users (id));",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_non_unique_column(self) -> None:
        self.assert_invalid(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT);"
            "CREATE TABLE t (e TEXT REFERENCES users (email));",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_unique_index_is_valid(self) -> None:
        schema = parse_ddl(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT);"
            "CREATE UNIQUE INDEX users_email_uq ON users (email);"
            "CREATE TABLE t (e TEXT REFERENCES users (email));"
        )
        self.assertEqual(schema.table("t").constraints[0].ref_table, "users")

    def test_other_structural_errors(self) -> None:
        cases = {
            "CREATE TABLE t (id INTEGER); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);": "duplicate_index",
            "CREATE TABLE t (id INTEGER); CREATE INDEX i ON t (missing);": "invalid_index",
            "CREATE TABLE t (id INTEGER); CREATE INDEX i ON nowhere (id);": "invalid_index",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, PRIMARY KEY (id));": "duplicate_primary_key",
            "CREATE TABLE t (id INTEGER, UNIQUE (missing));": "invalid_constraint",
        }
        for ddl, code in cases.items():
            with self.subTest(ddl=ddl):
                self.assert_invalid(ddl, code)

    def test_model_constructors_fail_closed(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            Table("t", (Column("a", "TEXT"), Column("a", "TEXT")))
        self.assertEqual(ctx.exception.code, "duplicate_column")
        table = Table("t", (Column("a", "TEXT"),))
        with self.assertRaises(SchemaValidationError) as ctx:
            Schema(tables=(table, table))
        self.assertEqual(ctx.exception.code, "duplicate_table")

    def test_plan_migration_rejects_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE_DDL, "CREATE TABLE users (id INTEGER, id INTEGER);")
        self.assertEqual(ctx.exception.code, "duplicate_column")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE_DDL, BASE_DDL.lower())
        self.assertEqual(plan.operations, ())
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.max_risk, SAFE)

    def test_new_table_column_and_index(self) -> None:
        target = (
            BASE_DDL.replace("nickname TEXT", "nickname TEXT, bio TEXT DEFAULT ''")
            + "CREATE TABLE posts (id INTEGER PRIMARY KEY, author_id INTEGER NOT NULL REFERENCES users (id));"
            + "CREATE INDEX posts_author_idx ON posts (author_id);"
            + "CREATE INDEX users_nickname_idx ON users (nickname);"
        )
        plan = plan_migration(BASE_DDL, target)
        self.assertEqual(
            kinds(plan),
            [
                ("add_table", "posts", "posts"),
                ("add_column", "users", "bio"),
                ("add_index", "posts", "posts_author_idx"),
                ("add_index", "users", "users_nickname_idx"),
                ("add_constraint", "posts", "posts_author_id_fkey"),
            ],
        )
        self.assertEqual(
            [op.risk for op in plan.operations], [SAFE, SAFE, SAFE, LOCK_WARNING, SAFE]
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE posts (id INTEGER NOT NULL, author_id INTEGER NOT NULL, "
                "CONSTRAINT posts_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT DEFAULT '';",
                "CREATE INDEX posts_author_idx ON posts (author_id);",
                "CREATE INDEX users_nickname_idx ON users (nickname);",
                "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) "
                "REFERENCES users (id);",
            ),
        )
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(BASE_DDL, BASE_DDL.replace("nickname TEXT", "nickname TEXT, age INTEGER NOT NULL"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_column", LOCK_WARNING))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD COLUMN age INTEGER NOT NULL;",))

    def test_foreign_key_on_existing_table_follows_new_unique_key(self) -> None:
        base = "CREATE TABLE a (id INTEGER, code TEXT); CREATE TABLE b (code TEXT);"
        target = (
            "CREATE TABLE a (id INTEGER, code TEXT, CONSTRAINT a_code_uq UNIQUE (code));"
            "CREATE TABLE b (code TEXT, CONSTRAINT b_code_fk FOREIGN KEY (code) REFERENCES a (code));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [("add_constraint", "a", "a_code_uq"), ("add_constraint", "b", "b_code_fk")],
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})

    def test_cyclic_foreign_keys_between_new_tables(self) -> None:
        target = (
            "CREATE TABLE a (id INTEGER PRIMARY KEY, b_id INTEGER REFERENCES b (id));"
            "CREATE TABLE b (id INTEGER PRIMARY KEY, a_id INTEGER REFERENCES a (id));"
        )
        plan = plan_migration("", target)
        self.assertEqual(
            [op.kind for op in plan.operations], ["add_table", "add_table", "add_constraint", "add_constraint"]
        )
        self.assertNotIn("REFERENCES", plan.forward_sql[0] + plan.forward_sql[1])


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        plan = plan_migration(BASE_DDL, BASE_DDL.replace(",\n    nickname TEXT", ""))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.table, op.name, op.risk), ("drop_column", "users", "nickname", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_dropping_indexed_column_drops_index_first(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, nickname TEXT);"
        plan = plan_migration(BASE_DDL, target)
        self.assertEqual(
            kinds(plan), [("drop_index", "users", "users_email_idx"), ("drop_column", "users", "email")]
        )

    def test_dropping_referenced_table_drops_foreign_keys_first(self) -> None:
        base = BASE_DDL + "CREATE TABLE posts (id INTEGER, author_id INTEGER REFERENCES users (id));"
        plan = plan_migration(base, "CREATE TABLE posts (id INTEGER, author_id INTEGER);")
        self.assertEqual(
            kinds(plan),
            [("drop_constraint", "posts", "posts_author_id_fkey"), ("drop_table", "users", "users")],
        )
        self.assertEqual(plan.operations[-1].risk, DESTRUCTIVE)
        self.assertEqual(plan.forward_sql[-1], "DROP TABLE users;")

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE_DDL, BASE_DDL.replace("VARCHAR(100)", "VARCHAR(50)"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertIsNone(op.rollback_sql)

    def test_widening_type_changes_warn_and_are_reversible(self) -> None:
        cases = [
            ("VARCHAR(100)", "VARCHAR(255)"),
            ("VARCHAR(100)", "TEXT"),
            ("SMALLINT", "BIGINT"),
            ("NUMERIC(10, 2)", "NUMERIC(12, 2)"),
            ("REAL", "DOUBLE PRECISION"),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                plan = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                (op,) = plan.operations
                self.assertEqual((op.kind, op.risk), ("alter_column_type", LOCK_WARNING))
                self.assertEqual(op.rollback_sql, (f"ALTER TABLE t ALTER COLUMN c TYPE {old};",))

    def test_unrelated_type_change_is_destructive(self) -> None:
        cases = [("TEXT", "INTEGER"), ("BIGINT", "INTEGER"), ("NUMERIC(10, 2)", "NUMERIC(10, 1)")]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                (op,) = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});").operations
                self.assertEqual(op.risk, DESTRUCTIVE)


class TestIndexChanges(unittest.TestCase):
    def test_changed_index_is_rebuilt(self) -> None:
        target = BASE_DDL.replace(
            "CREATE INDEX users_email_idx ON users (email)",
            "CREATE UNIQUE INDEX users_email_idx ON users (email, nickname)",
        )
        plan = plan_migration(BASE_DDL, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.name, op.risk), ("rebuild_index", "users_email_idx", LOCK_WARNING))
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX users_email_idx;", "CREATE UNIQUE INDEX users_email_idx ON users (email, nickname);"),
        )
        self.assertEqual(
            op.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )

    def test_rebuild_runs_after_columns_it_needs_are_added(self) -> None:
        target = (
            "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL, nickname TEXT, org TEXT);"
            "CREATE INDEX users_email_idx ON users (org, email);"
        )
        plan = plan_migration(BASE_DDL, target)
        self.assertEqual(
            kinds(plan), [("add_column", "users", "org"), ("rebuild_index", "users", "users_email_idx")]
        )

    def test_dropped_index_is_safe_and_restorable(self) -> None:
        plan = plan_migration(BASE_DDL, "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL, nickname TEXT);")
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("drop_index", SAFE))
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX users_email_idx ON users (email);",))


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_operations_in_reverse_order(self) -> None:
        target = (
            "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(200), nickname TEXT DEFAULT 'anon');"
            "CREATE TABLE tags (id INTEGER PRIMARY KEY, owner_id INTEGER REFERENCES users (id));"
        )
        plan = plan_migration(BASE_DDL, target)
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX users_email_idx;",
                "CREATE TABLE tags (id INTEGER NOT NULL, owner_id INTEGER, CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(200);",
                "ALTER TABLE users ALTER COLUMN email DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",
                "ALTER TABLE tags ADD CONSTRAINT tags_owner_id_fkey FOREIGN KEY (owner_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_owner_id_fkey;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "DROP TABLE tags;",
                "CREATE INDEX users_email_idx ON users (email);",
            ),
        )

    def test_rollback_of_round_trip_matches_reverse_plan(self) -> None:
        target = BASE_DDL.replace("nickname TEXT", "nickname TEXT NOT NULL, bio TEXT")
        forward = plan_migration(BASE_DDL, target)
        self.assertEqual(
            [op.risk for op in forward.operations], [SAFE, LOCK_WARNING]
        )
        reverse = plan_migration(target, BASE_DDL)
        self.assertFalse(reverse.reversible)  # dropping bio loses data
        self.assertEqual(forward.rollback_sql, reverse.forward_sql)

    def test_changed_constraint_is_dropped_then_re_added(self) -> None:
        base = "CREATE TABLE t (n INTEGER, CONSTRAINT n_positive CHECK (n > 0));"
        target = "CREATE TABLE t (n INTEGER, CONSTRAINT n_positive CHECK (n >= 0));"
        plan = plan_migration(base, target)
        self.assertEqual([op.kind for op in plan.operations], ["drop_constraint", "add_constraint"])
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT n_positive;",
                "ALTER TABLE t ADD CONSTRAINT n_positive CHECK (n > 0);",
            ),
        )


class TestDeterminism(unittest.TestCase):
    def test_same_inputs_give_identical_plans(self) -> None:
        base = parse_ddl(BASE_DDL)
        target_a = parse_ddl(
            "CREATE TABLE z (id INTEGER); CREATE TABLE a (id INTEGER);" + BASE_DDL.replace("nickname TEXT", "x TEXT")
        )
        target_b = parse_ddl(
            BASE_DDL.replace("nickname TEXT", "x TEXT") + "CREATE TABLE a (id INTEGER); CREATE TABLE z (id INTEGER);"
        )
        self.assertEqual(diff_schemas(base, target_a), diff_schemas(base, target_b))
        self.assertEqual(
            [op.kind for op in diff_schemas(base, target_a)],
            ["add_table", "add_table", "add_column", "drop_column"],
        )


if __name__ == "__main__":
    unittest.main()
