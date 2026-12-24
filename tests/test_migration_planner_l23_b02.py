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
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaError,
    SchemaValidationError,
    Table,
    parse_schema,
)

BASE_DDL = """
-- core tables
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    nickname character varying(20),
    created_at TIMESTAMP DEFAULT now()
);
CREATE TABLE posts (
    id BIGINT,
    user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
    body TEXT,
    CONSTRAINT posts_pk PRIMARY KEY (id)
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def plan(base_ddl: str, target_ddl: str) -> MigrationPlan:
    return plan_migration(parse_schema(base_ddl), parse_schema(target_ddl))


def kinds(migration: MigrationPlan) -> list[str]:
    return [step.change.kind for step in migration.steps]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE_DDL)
        self.assertEqual([t.name for t in schema.tables], ["posts", "users"])
        users = schema.table("users")
        assert users is not None
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(255)", nullable=False),
                Column("nickname", "VARCHAR(20)"),
                Column("created_at", "TIMESTAMP", default="NOW()"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_email_key", UNIQUE, ("email",)),
                Constraint("users_pkey", PRIMARY_KEY, ("id",)),
            ),
        )

    def test_foreign_key_defaults_to_target_primary_key(self) -> None:
        posts = parse_schema(BASE_DDL).table("posts")
        assert posts is not None
        self.assertIn(
            Constraint("posts_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), on_delete="CASCADE"),
            posts.constraints,
        )
        # Table-level primary keys force NOT NULL on their columns.
        self.assertFalse(posts.columns[0].nullable)

    def test_indexes_and_quoted_identifiers(self) -> None:
        schema = parse_schema(
            'CREATE TABLE "Mixed" ("Key" int, val numeric(10, 2));\n'
            'CREATE UNIQUE INDEX IF NOT EXISTS mixed_key ON "Mixed" ("Key", val);'
        )
        self.assertEqual(schema.indexes, (Index("mixed_key", "Mixed", ("Key", "val"), unique=True),))
        table = schema.table("Mixed")
        assert table is not None
        self.assertEqual(table.columns[1].data_type, "NUMERIC(10,2)")

    def test_unsupported_ddl_fails_closed(self) -> None:
        for ddl in (
            "ALTER TABLE t ADD COLUMN x INT;",
            "CREATE TABLE t (x INT CHECK (x > 0));",
            "CREATE TABLE t (x INT, CHECK (x > 0));",
            "CREATE TABLE t (x INT,);",
            "CREATE TABLE t (x 'oops');",
            "CREATE TABLE t (x TEXT DEFAULT 'unterminated);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError):
                parse_schema(ddl)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, SchemaError)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT); CREATE TABLE A (id INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assert_invalid(
            "CREATE TABLE a (id INT); CREATE INDEX a_idx ON a (id); CREATE INDEX a_idx ON a (id);",
            "duplicate_index",
        )

    def test_unknown_index_target(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON b (id);", "unknown_table")
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);", "unknown_column")

    def test_multiple_primary_keys(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT PRIMARY KEY, k INT, PRIMARY KEY (k));", "duplicate_constraint")
        self.assert_invalid(
            "CREATE TABLE a (id INT PRIMARY KEY, k INT, CONSTRAINT a_pk2 PRIMARY KEY (k));", "multiple_primary_keys"
        )

    def test_invalid_foreign_key_targets(self) -> None:
        for ddl in (
            "CREATE TABLE a (b_id INT REFERENCES b (id));",
            "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);",
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b (missing));",
            "CREATE TABLE b (id INT, code TEXT, PRIMARY KEY (id)); CREATE TABLE a (b_id INT REFERENCES b (code));",
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (x INT, y INT, FOREIGN KEY (x, y) REFERENCES b (id));",
        ):
            with self.subTest(ddl=ddl):
                self.assert_invalid(ddl, "invalid_foreign_key")

    def test_unique_index_is_a_valid_foreign_key_target(self) -> None:
        parse_schema(
            "CREATE TABLE b (code TEXT); CREATE UNIQUE INDEX b_code ON b (code);"
            "CREATE TABLE a (code TEXT REFERENCES b (code));"
        )

    def test_planner_rejects_hand_built_invalid_schema(self) -> None:
        table = Table("t", (Column("id", "INTEGER"), Column("id", "TEXT")))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), Schema(tables=(table,)))
        self.assertEqual(ctx.exception.code, "duplicate_column")


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_with_foreign_key_and_index(self) -> None:
        migration = plan(
            BASE_DDL,
            BASE_DDL
            + """
            CREATE TABLE comments (
                id INT PRIMARY KEY,
                post_id BIGINT NOT NULL REFERENCES posts (id)
            );
            CREATE INDEX comments_post_idx ON comments (post_id);
            """,
        )
        self.assertEqual(kinds(migration), ["add_table", "add_index", "add_constraint"])
        self.assertTrue(all(step.risk == SAFE for step in migration.steps))
        self.assertEqual(
            migration.forward_sql,
            (
                "CREATE TABLE comments (id INTEGER NOT NULL, post_id BIGINT NOT NULL, "
                "CONSTRAINT comments_pkey PRIMARY KEY (id));",
                "CREATE INDEX comments_post_idx ON comments (post_id);",
                "ALTER TABLE comments ADD CONSTRAINT comments_post_id_fkey FOREIGN KEY (post_id) REFERENCES posts (id);",
            ),
        )

    def test_add_columns_risk_depends_on_nullability(self) -> None:
        migration = plan(
            "CREATE TABLE t (id INT);",
            "CREATE TABLE t (id INT, a TEXT, b INT NOT NULL DEFAULT 0, c INT NOT NULL);",
        )
        self.assertEqual(
            [(s.change.name, s.risk) for s in migration.steps],
            [("a", SAFE), ("b", SAFE), ("c", LOCK_WARNING)],
        )
        self.assertEqual(migration.steps[1].forward_sql, ("ALTER TABLE t ADD COLUMN b INTEGER NOT NULL DEFAULT 0;",))
        self.assertEqual(migration.max_risk, LOCK_WARNING)

    def test_index_on_existing_table_warns_about_locks(self) -> None:
        migration = plan("CREATE TABLE t (id INT);", "CREATE TABLE t (id INT); CREATE UNIQUE INDEX t_id ON t (id);")
        (step,) = migration.steps
        self.assertEqual(step.risk, LOCK_WARNING)
        self.assertEqual(step.forward_sql, ("CREATE UNIQUE INDEX t_id ON t (id);",))

    def test_identical_schemas_produce_empty_plan(self) -> None:
        migration = plan(BASE_DDL, BASE_DDL)
        self.assertEqual(migration.steps, ())
        self.assertEqual(migration.rollback_sql, ())
        self.assertEqual(migration.max_risk, SAFE)


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        migration = plan(
            "CREATE TABLE t (id INT, legacy TEXT); CREATE INDEX t_legacy ON t (legacy);",
            "CREATE TABLE t (id INT);",
        )
        self.assertEqual(kinds(migration), ["drop_index", "drop_column"])
        drop = migration.steps[-1]
        self.assertEqual(drop.risk, DESTRUCTIVE)
        self.assertEqual(drop.forward_sql, ("ALTER TABLE t DROP COLUMN legacy;",))
        self.assertIsNone(drop.rollback_sql)
        self.assertFalse(migration.is_reversible)
        self.assertIsNone(migration.rollback_sql)

    def test_drop_table_releases_foreign_keys_first(self) -> None:
        users_only = BASE_DDL.split("CREATE TABLE posts")[0]
        migration = plan(BASE_DDL, users_only)
        self.assertEqual(kinds(migration), ["drop_constraint", "drop_table"])
        self.assertEqual(
            migration.forward_sql,
            ("ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;", "DROP TABLE posts;"),
        )
        self.assertEqual(migration.steps[-1].risk, DESTRUCTIVE)

    def test_type_changes_split_on_widening(self) -> None:
        migration = plan(
            "CREATE TABLE t (a INT, b VARCHAR(10), c BIGINT, d VARCHAR(10), e TEXT);",
            "CREATE TABLE t (a BIGINT, b VARCHAR(40), c INT, d TEXT, e INT);",
        )
        self.assertEqual(
            [(s.change.name, s.risk, s.reversible) for s in migration.steps],
            [
                ("a", LOCK_WARNING, True),
                ("b", LOCK_WARNING, True),
                ("c", DESTRUCTIVE, False),
                ("d", LOCK_WARNING, True),
                ("e", DESTRUCTIVE, False),
            ],
        )
        self.assertEqual(migration.steps[0].rollback_sql, ("ALTER TABLE t ALTER COLUMN a TYPE INTEGER;",))


class TestIndexRebuild(unittest.TestCase):
    def test_changed_index_is_rebuilt(self) -> None:
        migration = plan(
            "CREATE TABLE t (a INT, b INT); CREATE INDEX t_idx ON t (a);",
            "CREATE TABLE t (a INT, b INT); CREATE UNIQUE INDEX t_idx ON t (a, b);",
        )
        (step,) = migration.steps
        self.assertEqual(step.change.kind, "rebuild_index")
        self.assertEqual(step.risk, LOCK_WARNING)
        self.assertEqual(step.forward_sql, ("DROP INDEX t_idx;", "CREATE UNIQUE INDEX t_idx ON t (a, b);"))
        self.assertEqual(step.rollback_sql, ("DROP INDEX t_idx;", "CREATE INDEX t_idx ON t (a);"))

    def test_rebuild_runs_after_column_changes(self) -> None:
        migration = plan(
            "CREATE TABLE t (a INT); CREATE INDEX t_idx ON t (a);",
            "CREATE TABLE t (a INT, b INT); CREATE INDEX t_idx ON t (b);",
        )
        self.assertEqual(kinds(migration), ["add_column", "rebuild_index"])


class TestRollback(unittest.TestCase):
    def test_lossless_plan_rolls_back_in_reverse_order(self) -> None:
        migration = plan(
            "CREATE TABLE t (id INT PRIMARY KEY, name TEXT NOT NULL DEFAULT 'x');",
            """
            CREATE TABLE t (id INT PRIMARY KEY, name TEXT DEFAULT 'y', extra INT);
            CREATE TABLE u (id INT PRIMARY KEY, t_id INT REFERENCES t);
            CREATE INDEX t_name ON t (name);
            """,
        )
        self.assertTrue(migration.is_reversible)
        self.assertEqual(
            migration.forward_sql,
            (
                "CREATE TABLE u (id INTEGER NOT NULL, t_id INTEGER, CONSTRAINT u_pkey PRIMARY KEY (id));",
                "ALTER TABLE t ADD COLUMN extra INTEGER;",
                "ALTER TABLE t ALTER COLUMN name DROP NOT NULL;",
                "ALTER TABLE t ALTER COLUMN name SET DEFAULT 'y';",
                "CREATE INDEX t_name ON t (name);",
                "ALTER TABLE u ADD CONSTRAINT u_t_id_fkey FOREIGN KEY (t_id) REFERENCES t (id);",
            ),
        )
        self.assertEqual(
            migration.rollback_sql,
            (
                "ALTER TABLE u DROP CONSTRAINT u_t_id_fkey;",
                "DROP INDEX t_name;",
                "ALTER TABLE t ALTER COLUMN name SET DEFAULT 'x';",
                "ALTER TABLE t ALTER COLUMN name SET NOT NULL;",
                "ALTER TABLE t DROP COLUMN extra;",
                "DROP TABLE u;",
            ),
        )

    def test_rollback_restores_dropped_constraints_and_indexes(self) -> None:
        migration = plan(
            "CREATE TABLE t (id INT, code TEXT, CONSTRAINT t_code UNIQUE (code)); CREATE INDEX t_id ON t (id);",
            "CREATE TABLE t (id INT, code TEXT);",
        )
        self.assertEqual([s.risk for s in migration.steps], [SAFE, LOCK_WARNING])
        self.assertEqual(
            migration.rollback_sql,
            ("CREATE INDEX t_id ON t (id);", "ALTER TABLE t ADD CONSTRAINT t_code UNIQUE (code);"),
        )

    def test_dropping_default_rolls_back_to_previous_value(self) -> None:
        migration = plan("CREATE TABLE t (n INT DEFAULT 1);", "CREATE TABLE t (n INT);")
        (step,) = migration.steps
        self.assertEqual(step.forward_sql, ("ALTER TABLE t ALTER COLUMN n DROP DEFAULT;",))
        self.assertEqual(step.rollback_sql, ("ALTER TABLE t ALTER COLUMN n SET DEFAULT 1;",))


class TestDeterminism(unittest.TestCase):
    def test_plans_are_independent_of_declaration_order(self) -> None:
        target_a = BASE_DDL + "CREATE TABLE z (id INT); CREATE TABLE y (id INT); CREATE INDEX z_id ON z (id);"
        target_b = "CREATE TABLE y (id INT); CREATE TABLE z (id INT); CREATE INDEX z_id ON z (id);" + BASE_DDL
        empty = parse_schema("")
        self.assertEqual(diff_schemas(empty, parse_schema(target_a)), diff_schemas(empty, parse_schema(target_b)))
        self.assertEqual(plan("", target_a), plan("", target_b))

    def test_every_step_has_a_known_risk(self) -> None:
        migration = plan(BASE_DDL, "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT);")
        self.assertTrue(migration.steps)
        for step in migration.steps:
            self.assertIn(step.risk, RISK_LEVELS)
            self.assertTrue(step.forward_sql)
            self.assertTrue(step.reason)


if __name__ == "__main__":
    unittest.main()
