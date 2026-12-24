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
    ERROR_CODES,
    Column,
    Constraint,
    Index,
    SchemaValidationError,
    Table,
    build_schema,
    parse_schema,
)

BASE = """
-- users and their posts
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT
);
CREATE TABLE posts (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,
    title VARCHAR(200) DEFAULT 'untitled',
    CONSTRAINT posts_pk PRIMARY KEY (id)
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str | None]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual([t.name for t in schema.tables], ["posts", "users"])
        users = schema.table("users")
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("nickname", "TEXT"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_email_key", "unique", ("email",)),
                Constraint("users_pkey", "primary_key", ("id",)),
            ),
        )
        posts = schema.table("posts")
        self.assertEqual(posts.column("title").default, "'untitled'")
        self.assertEqual(
            posts.constraints,
            (
                Constraint("posts_pk", "primary_key", ("id",)),
                Constraint("posts_user_id_fkey", "foreign_key", ("user_id",), "users", ("id",), on_delete="CASCADE"),
            ),
        )
        self.assertEqual(schema.indexes, (Index("posts_user_idx", "posts", ("user_id",)),))

    def test_identifiers_types_and_defaults(self) -> None:
        schema = parse_schema(
            'CREATE TABLE IF NOT EXISTS "Mixed" (Amount decimal(10, 2) DEFAULT -1, '
            "seen_at TIMESTAMP DEFAULT now(), flag BOOL DEFAULT NULL, "
            "label CHARACTER VARYING(5) CHECK (length(label) > 0));"
            'CREATE UNIQUE INDEX IF NOT EXISTS mixed_label ON "Mixed" (label)'
        )
        table = schema.table("Mixed")
        self.assertEqual(
            table.columns,
            (
                Column("amount", "NUMERIC(10,2)", default="-1"),
                Column("seen_at", "TIMESTAMP", default="now()"),
                Column("flag", "BOOLEAN"),
                Column("label", "VARCHAR(5)"),
            ),
        )
        self.assertEqual(table.constraints[0].expression, "length(label) > 0")
        self.assertEqual(table.constraints[0].name, "Mixed_label_check")
        self.assertTrue(schema.indexes[0].unique)

    def test_build_schema_matches_parsed_model(self) -> None:
        parsed = parse_schema("CREATE TABLE t (id INTEGER NOT NULL, CONSTRAINT t_pkey PRIMARY KEY (id))")
        built = build_schema([Table("t", (Column("id", "INTEGER", False),), (Constraint("t_pkey", "primary_key", ("id",)),))])
        self.assertEqual(parsed, built)


class TestValidationErrors(unittest.TestCase):
    def assert_code(self, code: str, ddl: str) -> None:
        self.assertIn(code, ERROR_CODES)
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_code("duplicate_table", "CREATE TABLE a (id INT); CREATE TABLE a (id INT);")

    def test_duplicate_table_is_case_insensitive_when_unquoted(self) -> None:
        self.assert_code("duplicate_table", "CREATE TABLE a (id INT); CREATE TABLE A (id INT);")

    def test_duplicate_column(self) -> None:
        self.assert_code("duplicate_column", "CREATE TABLE a (id INT, ID TEXT);")

    def test_duplicate_index(self) -> None:
        self.assert_code("duplicate_index", "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);")

    def test_duplicate_constraint(self) -> None:
        self.assert_code("duplicate_constraint", "CREATE TABLE a (id INT CONSTRAINT c UNIQUE, CONSTRAINT c CHECK (id > 0));")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_code("invalid_foreign_key", "CREATE TABLE a (id INT, b_id INT REFERENCES b (id));")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_code(
            "invalid_foreign_key", "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b (nope));"
        )

    def test_foreign_key_to_non_unique_column(self) -> None:
        self.assert_code(
            "invalid_foreign_key",
            "CREATE TABLE b (id INT PRIMARY KEY, code TEXT); CREATE TABLE a (code TEXT REFERENCES b (code));",
        )

    def test_foreign_key_without_target_primary_key(self) -> None:
        self.assert_code("invalid_foreign_key", "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);")

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_code(
            "invalid_foreign_key",
            "CREATE TABLE b (x INT, y INT, PRIMARY KEY (x, y)); "
            "CREATE TABLE a (x INT, FOREIGN KEY (x) REFERENCES b (x, y));",
        )

    def test_foreign_key_to_unique_index_is_valid(self) -> None:
        schema = parse_schema(
            "CREATE TABLE b (code TEXT); CREATE UNIQUE INDEX b_code ON b (code); "
            "CREATE TABLE a (code TEXT REFERENCES b (code));"
        )
        self.assertEqual(schema.table("a").constraints[0].ref_columns, ("code",))

    def test_index_on_unknown_table_or_column(self) -> None:
        self.assert_code("unknown_table", "CREATE INDEX i ON missing (id);")
        self.assert_code("unknown_column", "CREATE TABLE a (id INT); CREATE INDEX i ON a (other);")

    def test_constraint_on_unknown_column(self) -> None:
        self.assert_code("unknown_column", "CREATE TABLE a (id INT, PRIMARY KEY (other));")

    def test_two_primary_keys(self) -> None:
        self.assert_code("invalid_constraint", "CREATE TABLE a (id INT PRIMARY KEY, x INT, PRIMARY KEY (x));")

    def test_unsupported_statements_fail_closed(self) -> None:
        self.assert_code("parse_error", "DROP TABLE a;")
        self.assert_code("parse_error", "CREATE TABLE a (id INT AUTO_MAGIC);")
        self.assert_code("parse_error", "CREATE TABLE a (id INT")
        self.assert_code("parse_error", "CREATE TABLE a (id INT) CREATE TABLE b (id INT)")

    def test_build_schema_rejects_duplicate_columns(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            build_schema([Table("t", (Column("a", "TEXT"), Column("a", "TEXT")))])
        self.assertEqual(caught.exception.code, "duplicate_column")

    def test_plan_migration_validates_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, BASE + "CREATE TABLE users (id INT);")
        self.assertEqual(caught.exception.code, "duplicate_table")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.risk, SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_new_table_with_foreign_key_and_index(self) -> None:
        target = BASE + (
            "CREATE TABLE comments (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts (id), body TEXT NOT NULL);"
            "CREATE INDEX comments_post_idx ON comments (post_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "comments", None),
                ("add_constraint", "comments", "comments_post_id_fkey"),
                ("add_index", "comments", "comments_post_idx"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE comments (id INTEGER NOT NULL, post_id BIGINT, body TEXT NOT NULL, "
                "CONSTRAINT comments_pkey PRIMARY KEY (id));",
                "ALTER TABLE comments ADD CONSTRAINT comments_post_id_fkey FOREIGN KEY (post_id) REFERENCES posts (id);",
                "CREATE INDEX comments_post_idx ON comments (post_id);",
            ),
        )

    def test_nullable_column_is_safe(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT,\n    bio TEXT DEFAULT ''")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_column", SAFE))
        self.assertEqual(op.forward, ("ALTER TABLE users ADD COLUMN bio TEXT DEFAULT '';",))
        self.assertEqual(op.rollback, ("ALTER TABLE users DROP COLUMN bio;",))

    def test_not_null_column_without_default_warns(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, age INT NOT NULL")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("add_column", LOCK_WARNING))

    def test_new_index_on_existing_table_warns(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE INDEX users_nick_idx ON users (nickname);")
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_index", LOCK_WARNING))
        self.assertEqual(op.rollback, ("DROP INDEX users_nick_idx;",))

    def test_new_constraint_on_existing_table_warns(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT CHECK (nickname <> '')")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("add_constraint", LOCK_WARNING))
        self.assertEqual(
            op.forward, ("ALTER TABLE users ADD CONSTRAINT users_nickname_check CHECK (nickname <> '');",)
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk, op.name), ("drop_column", DESTRUCTIVE, "nickname"))
        self.assertEqual(op.forward, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertFalse(plan.is_reversible)
        self.assertIsNone(plan.rollback_sql)

    def test_dropping_indexed_column_drops_index_first(self) -> None:
        target = BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", "").replace(
            "    user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,\n", ""
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "posts", "posts_user_id_fkey"),
                ("drop_index", "posts", "posts_user_idx"),
                ("drop_column", "posts", "user_id"),
            ],
        )

    def test_drop_table_releases_foreign_keys_and_comes_last(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT, extra TEXT);"
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "posts", "posts_user_id_fkey"),
                ("add_column", "users", "extra"),
                ("drop_table", "posts", None),
            ],
        )
        self.assertEqual(plan.operations[-1].risk, DESTRUCTIVE)
        self.assertIsNone(plan.rollback_sql)

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(50)")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(op.forward, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);",))
        self.assertIsNone(op.rollback)

    def test_incompatible_type_change_is_destructive(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname INTEGER")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual(op.risk, DESTRUCTIVE)


class TestLockWarningChanges(unittest.TestCase):
    def test_widening_type_changes_are_reversible(self) -> None:
        for old, new in [
            ("INT", "BIGINT"),
            ("VARCHAR(10)", "VARCHAR(20)"),
            ("VARCHAR(10)", "TEXT"),
            ("NUMERIC(8,2)", "NUMERIC(12,2)"),
            ("REAL", "DOUBLE PRECISION"),
        ]:
            with self.subTest(old=old, new=new):
                (op,) = plan_migration(f"CREATE TABLE t (c {old})", f"CREATE TABLE t (c {new})").operations
                self.assertEqual((op.kind, op.risk), ("alter_column_type", LOCK_WARNING))
                self.assertIsNotNone(op.rollback)

    def test_numeric_scale_change_is_destructive(self) -> None:
        (op,) = plan_migration("CREATE TABLE t (c NUMERIC(8,2))", "CREATE TABLE t (c NUMERIC(12,4))").operations
        self.assertEqual(op.risk, DESTRUCTIVE)

    def test_nullability_and_default_changes(self) -> None:
        plan = plan_migration("CREATE TABLE t (c TEXT DEFAULT 'a')", "CREATE TABLE t (c TEXT NOT NULL)")
        self.assertEqual(
            [(op.kind, op.risk) for op in plan.operations],
            [("alter_column_nullability", LOCK_WARNING), ("alter_column_default", SAFE)],
        )
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE t ALTER COLUMN c SET NOT NULL;", "ALTER TABLE t ALTER COLUMN c DROP DEFAULT;"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE t ALTER COLUMN c SET DEFAULT 'a';", "ALTER TABLE t ALTER COLUMN c DROP NOT NULL;"),
        )

    def test_relaxing_not_null_is_safe(self) -> None:
        (op,) = plan_migration("CREATE TABLE t (c TEXT NOT NULL)", "CREATE TABLE t (c TEXT)").operations
        self.assertEqual((op.kind, op.risk), ("alter_column_nullability", SAFE))


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_columns_rebuild(self) -> None:
        target = BASE.replace("posts_user_idx ON posts (user_id)", "posts_user_idx ON posts (user_id, title)")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk, op.name), ("rebuild_index", LOCK_WARNING, "posts_user_idx"))
        self.assertEqual(
            op.forward,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id, title);"),
        )
        self.assertEqual(
            op.rollback,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )

    def test_making_index_unique_rebuilds(self) -> None:
        target = BASE.replace("CREATE INDEX posts_user_idx", "CREATE UNIQUE INDEX posts_user_idx")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual(op.kind, "rebuild_index")
        self.assertEqual(op.forward[1], "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id);")

    def test_dropped_index_can_be_recreated(self) -> None:
        target = BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", "")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("drop_index", LOCK_WARNING))
        self.assertEqual(op.rollback, ("CREATE INDEX posts_user_idx ON posts (user_id);",))

    def test_index_rebuild_runs_after_new_column(self) -> None:
        target = BASE.replace("DEFAULT 'untitled'", "DEFAULT 'untitled', slug TEXT").replace(
            "posts (user_id)", "posts (user_id, slug)"
        )
        self.assertEqual(
            kinds(plan_migration(BASE, target)),
            [("add_column", "posts", "slug"), ("rebuild_index", "posts", "posts_user_idx")],
        )

    def test_changed_constraint_rebuilds(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE SET NULL").replace("user_id INT NOT NULL", "user_id INT")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.risk) for op in plan.operations],
            [("alter_column_nullability", SAFE), ("rebuild_constraint", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.operations[1].forward[1],
            "ALTER TABLE posts ADD CONSTRAINT posts_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id) "
            "ON DELETE SET NULL;",
        )


class TestRollbackGeneration(unittest.TestCase):
    def test_rollback_reverses_operations(self) -> None:
        target = (
            BASE.replace("email VARCHAR(100)", "email VARCHAR(255)").replace("nickname TEXT", "nickname TEXT, bio TEXT")
            + "CREATE TABLE tags (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts);"
            "CREATE INDEX tags_post_idx ON tags (post_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (id INTEGER NOT NULL, post_id BIGINT, CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",
                "ALTER TABLE tags ADD CONSTRAINT tags_post_id_fkey FOREIGN KEY (post_id) REFERENCES posts (id);",
                "CREATE INDEX tags_post_idx ON tags (post_id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX tags_post_idx;",
                "ALTER TABLE tags DROP CONSTRAINT tags_post_id_fkey;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )

    def test_rollback_round_trip_plans_inverse_operations(self) -> None:
        target = BASE + "CREATE INDEX users_nick_idx ON users (nickname);"
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql, backward.forward_sql)

    def test_quoted_identifiers_are_rendered_safely(self) -> None:
        plan = plan_migration('CREATE TABLE "My Table" (id INT)', 'CREATE TABLE "My Table" (id INT, "Note" TEXT)')
        self.assertEqual(plan.forward_sql, ('ALTER TABLE "My Table" ADD COLUMN "Note" TEXT;',))


class TestDeterminism(unittest.TestCase):
    def test_statement_order_does_not_change_plan(self) -> None:
        reordered = (
            "CREATE TABLE posts (id BIGINT, user_id INT NOT NULL REFERENCES users ON DELETE CASCADE, "
            "title VARCHAR(200) DEFAULT 'untitled', CONSTRAINT posts_pk PRIMARY KEY (id));"
            "CREATE INDEX posts_user_idx ON posts (user_id);"
            "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT);"
        )
        self.assertEqual(parse_schema(BASE), parse_schema(reordered))
        self.assertEqual(plan_migration(BASE, reordered).operations, ())

    def test_repeated_diffs_are_identical(self) -> None:
        base, target = parse_schema(BASE), parse_schema("CREATE TABLE z (id INT); CREATE TABLE a (id INT);")
        self.assertEqual(diff_schemas(base, target), diff_schemas(base, target))

    def test_every_operation_has_known_risk(self) -> None:
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT, other INT NOT NULL);"
        for op in plan_migration(BASE, target).operations:
            self.assertIn(op.risk, RISK_LEVELS)


if __name__ == "__main__":
    unittest.main()
