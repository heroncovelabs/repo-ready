import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
)

BASE = """
CREATE TABLE users (
    id BIGINT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname VARCHAR(40),
    age INT
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    author_id BIGINT NOT NULL REFERENCES users (id),
    body TEXT
);
CREATE INDEX posts_author_idx ON posts (author_id);
"""


def kinds(plan):
    return [(op.kind, op.table, op.name) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_normalizes_identifiers_types_and_constraints(self) -> None:
        schema = parse_ddl(
            """
            -- comment
            CREATE TABLE "Accounts" (
                ID int NOT NULL,
                Name Character Varying ( 20 ) DEFAULT 'n/a',
                created_at timestamp DEFAULT NOW(),
                CONSTRAINT accounts_pk PRIMARY KEY (id),
                CHECK (id > 0)
            );
            create unique index Accounts_Name_Idx on accounts (name);
            """
        )
        table = schema.table("accounts")
        self.assertEqual(
            table.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("name", "VARCHAR(20)", default="'n/a'"),
                Column("created_at", "TIMESTAMP", default="now()"),
            ),
        )
        self.assertEqual(
            table.constraints,
            (
                Constraint("accounts_pk", "primary_key", columns=("id",)),
                Constraint("accounts_check", "check", expression="id > 0"),
            ),
        )
        self.assertEqual(schema.indexes, (Index("accounts_name_idx", "accounts", ("name",), True),))

    def test_inline_constraints_get_deterministic_names(self) -> None:
        posts = parse_ddl(BASE).table("posts")
        self.assertEqual(
            [c.name for c in posts.constraints], ["posts_pkey", "posts_author_id_fkey"]
        )
        self.assertEqual(posts.constraint("posts_author_id_fkey").ref_table, "users")
        self.assertFalse(posts.column("id").nullable)

    def test_formatting_differences_parse_equal(self) -> None:
        compact = "create table t(a int primary key,b varchar(5));"
        spaced = 'CREATE TABLE "T" (\n  A INTEGER,\n  B VARCHAR( 5 ),\n  PRIMARY KEY (a)\n);'
        self.assertEqual(parse_ddl(compact), parse_ddl(spaced))

    def test_unsupported_statement_fails_closed(self) -> None:
        with self.assertRaises(DDLParseError):
            parse_ddl("DROP TABLE users;")
        with self.assertRaises(DDLParseError):
            parse_ddl("CREATE TABLE t (a INT GENERATED ALWAYS);")


class TestValidation(unittest.TestCase):
    def assert_code(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(ddl)
        self.assertEqual(ctx.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assert_code("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_code('CREATE TABLE t (a INT, "A" TEXT);', "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assert_code(
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);",
            "duplicate_index",
        )

    def test_foreign_key_to_missing_table(self) -> None:
        self.assert_code("CREATE TABLE t (a INT REFERENCES ghost (id));", "invalid_foreign_key")

    def test_foreign_key_to_missing_column(self) -> None:
        self.assert_code(
            "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES u (nope));",
            "invalid_foreign_key",
        )

    def test_foreign_key_arity_mismatch(self) -> None:
        self.assert_code(
            "CREATE TABLE u (id INT, k INT, PRIMARY KEY (id, k));"
            "CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES u);",
            "invalid_foreign_key",
        )

    def test_foreign_key_without_columns_uses_primary_key(self) -> None:
        schema = parse_ddl("CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES u);")
        self.assertEqual(schema.table("t").constraints[0].ref_table, "u")

    def test_index_on_unknown_table_or_column(self) -> None:
        self.assert_code("CREATE INDEX i ON ghost (a);", "unknown_table")
        self.assert_code("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")

    def test_constraint_on_unknown_column(self) -> None:
        self.assert_code("CREATE TABLE t (a INT, UNIQUE (b));", "unknown_column")

    def test_planner_rejects_invalid_model_schemas(self) -> None:
        bad = Schema(tables=(Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            diff_schemas(Schema(), bad)
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, "CREATE TABLE t (a INT REFERENCES missing (id));")


class TestAdditiveChanges(unittest.TestCase):
    def test_new_tables_are_created_in_dependency_order(self) -> None:
        plan = plan_migration(
            "",
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));"
            "CREATE TABLE a (id INT PRIMARY KEY);"
            "CREATE INDEX b_a_idx ON b (a_id);",
        )
        self.assertEqual(
            kinds(plan),
            [("create_table", "a", "a"), ("create_table", "b", "b"), ("create_index", "b", "b_a_idx")],
        )
        self.assertEqual(
            plan.forward_sql[1],
            "CREATE TABLE b (id INTEGER NOT NULL, a_id INTEGER, CONSTRAINT b_pkey PRIMARY KEY (id), "
            "CONSTRAINT b_a_id_fkey FOREIGN KEY (a_id) REFERENCES a (id));",
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE, LOCK_WARNING])
        self.assertTrue(plan.is_reversible)

    def test_add_columns_classified_by_nullability(self) -> None:
        target = BASE.replace(
            "age INT", "age INT, bio TEXT, score INT NOT NULL DEFAULT 0"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users", "bio"), ("add_column", "users", "score")])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;",
            ),
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, LOCK_WARNING])
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.is_reversible)


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        plan = plan_migration(BASE, BASE.replace("nickname VARCHAR(40),\n", ""))
        self.assertEqual(kinds(plan), [("drop_column", "users", "nickname")])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.rollback_sql, ())

    def test_table_drops_run_referencing_tables_first(self) -> None:
        plan = plan_migration(BASE, "")
        self.assertEqual(kinds(plan), [("drop_table", "posts", "posts"), ("drop_table", "users", "users")])
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_type_changes_classified_by_widening(self) -> None:
        target = BASE.replace("age INT", "age BIGINT").replace("nickname VARCHAR(40)", "nickname VARCHAR(10)")
        plan = plan_migration(BASE, target)
        ops = {op.name: op for op in plan.operations}
        self.assertEqual(ops["age"].kind, "alter_column_type")
        self.assertEqual(ops["age"].risk, LOCK_WARNING)
        self.assertEqual(ops["age"].rollback_sql, "ALTER TABLE users ALTER COLUMN age TYPE INTEGER;")
        self.assertEqual(ops["nickname"].risk, DESTRUCTIVE)
        self.assertIsNone(ops["nickname"].rollback_sql)

    def test_widening_rules(self) -> None:
        cases = [
            ("VARCHAR(40)", "TEXT", LOCK_WARNING),
            ("VARCHAR(40)", "VARCHAR(80)", LOCK_WARNING),
            ("NUMERIC(10,2)", "NUMERIC(12,2)", LOCK_WARNING),
            ("NUMERIC(10,2)", "NUMERIC(10,4)", DESTRUCTIVE),
            ("REAL", "DOUBLE PRECISION", LOCK_WARNING),
            ("BIGINT", "SMALLINT", DESTRUCTIVE),
            ("TEXT", "INTEGER", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                plan = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual(plan.operations[0].risk, risk)


class TestIndexAndConstraintChanges(unittest.TestCase):
    def test_changed_index_is_rebuilt(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_author_idx ON posts (author_id);",
            "CREATE UNIQUE INDEX posts_author_idx ON posts (author_id, id);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "posts", "posts_author_idx"), ("create_index", "posts", "posts_author_idx")],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX posts_author_idx;",
                "CREATE UNIQUE INDEX posts_author_idx ON posts (author_id, id);",
            ),
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, LOCK_WARNING])
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX posts_author_idx;", "CREATE INDEX posts_author_idx ON posts (author_id);"),
        )

    def test_index_on_dropped_table_is_not_dropped_separately(self) -> None:
        target = BASE.split("CREATE TABLE posts")[0]
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_table", "posts", "posts")])

    def test_constraint_changes(self) -> None:
        target = BASE.replace("email VARCHAR(100) NOT NULL UNIQUE", "email VARCHAR(100) NOT NULL").replace(
            "age INT", "age INT CHECK (age >= 0)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_constraint", "users", "users_email_key"), ("add_constraint", "users", "users_check")],
        )
        self.assertEqual(plan.operations[0].risk, SAFE)
        self.assertEqual(
            plan.operations[0].rollback_sql,
            "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
        )
        self.assertEqual(plan.operations[1].risk, LOCK_WARNING)
        self.assertEqual(
            plan.operations[1].forward_sql,
            "ALTER TABLE users ADD CONSTRAINT users_check CHECK (age >= 0);",
        )


class TestRollbackAndOrdering(unittest.TestCase):
    def test_full_plan_order_and_rollback(self) -> None:
        target = """
        CREATE TABLE users (
            id BIGINT PRIMARY KEY,
            email VARCHAR(100) NOT NULL UNIQUE,
            nickname VARCHAR(40) NOT NULL DEFAULT 'anon',
            age BIGINT
        );
        CREATE TABLE tags (id INT PRIMARY KEY, owner_id BIGINT REFERENCES users (id));
        CREATE INDEX users_age_idx ON users (age);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "tags", "tags"),
                ("alter_column_nullability", "users", "nickname"),
                ("alter_column_default", "users", "nickname"),
                ("alter_column_type", "users", "age"),
                ("drop_table", "posts", "posts"),
                ("create_index", "users", "users_age_idx"),
            ],
        )
        self.assertEqual(
            [op.risk for op in plan.operations],
            [SAFE, LOCK_WARNING, SAFE, LOCK_WARNING, DESTRUCTIVE, LOCK_WARNING],
        )
        self.assertFalse(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX users_age_idx;",
                "ALTER TABLE users ALTER COLUMN age TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "DROP TABLE tags;",
            ),
        )

    def test_rollback_of_additive_plan_restores_base(self) -> None:
        target = BASE + "CREATE TABLE audit (id INT); CREATE INDEX users_age_idx ON users (age);"
        target = target.replace("age INT", "age INT, bio TEXT")
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX users_age_idx;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE audit;",
            ),
        )
        reverse = plan_migration(target, BASE)
        self.assertEqual(
            [op.forward_sql for op in reverse.operations if op.kind != "drop_column"],
            ["DROP INDEX users_age_idx;", "DROP TABLE audit;"],
        )

    def test_plans_are_deterministic(self) -> None:
        target = "CREATE TABLE z (id INT); CREATE TABLE a (id INT); CREATE TABLE m (id INT);"
        first = plan_migration(BASE, target)
        self.assertEqual(first, plan_migration(BASE, target))
        self.assertEqual([op.name for op in first.operations if op.kind == "create_table"], ["a", "m", "z"])
        for op in first.operations:
            self.assertIn(op.risk, RISK_LEVELS)

    def test_foreign_key_cycle_between_new_tables_fails_closed(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(
                "",
                "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));"
                "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));",
            )


if __name__ == "__main__":
    unittest.main()
