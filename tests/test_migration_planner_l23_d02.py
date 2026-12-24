import unittest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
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
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
)

BASE = """
-- base schema
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT,
    age SMALLINT
);
CREATE TABLE posts (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users,
    title VARCHAR(200),
    CONSTRAINT posts_pk PRIMARY KEY (id)
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.target) for op in plan.operations]


def op_for(plan: MigrationPlan, kind: str, target: str):
    matches = [op for op in plan.operations if op.kind == kind and op.target == target]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} {target}, got {kinds(plan)}")
    return matches[0]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE)
        users = schema.table("users")
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("nickname", "TEXT"),
                Column("age", "SMALLINT"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_pkey", PRIMARY_KEY, ("id",)),
                Constraint("users_email_key", UNIQUE, ("email",)),
            ),
        )
        posts = schema.table("posts")
        self.assertFalse(posts.column("id").nullable)
        self.assertEqual(
            posts.constraint("posts_user_id_fkey"),
            Constraint("posts_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",)),
        )
        self.assertEqual(schema.indexes, (Index("posts_user_idx", "posts", ("user_id",)),))

    def test_equivalent_ddl_parses_to_equal_models(self) -> None:
        first = parse_schema(
            'CREATE TABLE "Audit" (Id int4, note character   varying ( 20 ) '
            "DEFAULT 'n/a', CHECK (id > 0));"
        )
        second = parse_schema(
            "create table \"Audit\" (\n id INTEGER, /* c */ NOTE VARCHAR(20) "
            "default 'n/a',\n check ( ID > 0 )\n)"
        )
        self.assertEqual(first, second)
        table = first.table("Audit")
        self.assertEqual(table.column("note"), Column("note", "VARCHAR(20)", default="'n/a'"))
        self.assertEqual(table.constraints, (Constraint("Audit_check", CHECK, expression="id > 0"),))

    def test_defaults_and_function_calls(self) -> None:
        table = parse_schema(
            "CREATE TABLE t (a INT DEFAULT -1, b TIMESTAMP DEFAULT now(), "
            "c BOOL DEFAULT true, d NUMERIC(10, 2) DEFAULT (0));"
        ).table("t")
        self.assertEqual(
            [(c.data_type, c.default) for c in table.columns],
            [("INTEGER", "-1"), ("TIMESTAMP", "now()"), ("BOOLEAN", "TRUE"), ("NUMERIC(10,2)", "(0)")],
        )

    def test_unsupported_syntax_fails_closed(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INT PRIMARY KEY ON CONFLICT);",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT) /* unterminated",
            "CREATE TABLE t (id);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError) as ctx:
                parse_schema(ddl)
            self.assertEqual(ctx.exception.code, "parse_error")


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT, ID BIGINT);", "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_invalid(
            "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);",
            "duplicate_index",
        )
        self.assert_invalid(
            "CREATE TABLE a (id INT, CONSTRAINT c UNIQUE (id), CONSTRAINT c CHECK (id > 0));",
            "duplicate_constraint",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT, PRIMARY KEY (nope));", "unknown_column")
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON b (id);", "unknown_table")
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON a (x);", "unknown_column")
        self.assert_invalid("CREATE TABLE a (id INT PRIMARY KEY, PRIMARY KEY (id));", "multiple_primary_keys")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE a (b_id INT REFERENCES b (id));",
            "unknown column": "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b (nope));",
            "no primary key": "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);",
            "not unique": "CREATE TABLE b (id INT PRIMARY KEY, code INT); CREATE TABLE a (c INT REFERENCES b (code));",
            "arity": (
                "CREATE TABLE b (x INT, y INT, PRIMARY KEY (x, y));"
                "CREATE TABLE a (x INT, FOREIGN KEY (x) REFERENCES b (x, y));"
            ),
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assert_invalid(ddl, "invalid_foreign_key")

    def test_unique_index_is_a_valid_foreign_key_target(self) -> None:
        schema = parse_schema(
            "CREATE TABLE b (id INT, code INT); CREATE UNIQUE INDEX b_code ON b (code);"
            "CREATE TABLE a (c INT REFERENCES b (code));"
        )
        self.assertEqual(schema.table("a").constraints[0].ref_columns, ("code",))

    def test_planner_validates_model_objects(self) -> None:
        duplicate = Schema(tables=(Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), duplicate)
        self.assertEqual(ctx.exception.code, "duplicate_table")

        dangling = Schema(
            tables=(
                Table(
                    "t",
                    (Column("a", "INTEGER"),),
                    (Constraint("t_fk", FOREIGN_KEY, ("a",), "missing", ("id",)),),
                ),
            )
        )
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(dangling, Schema())
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.highest_risk, SAFE)

    def test_new_table_with_foreign_key_and_index(self) -> None:
        target = BASE + """
        CREATE TABLE comments (
            id INT PRIMARY KEY,
            post_id BIGINT NOT NULL REFERENCES posts (id),
            body TEXT
        );
        CREATE INDEX comments_post_idx ON comments (post_id);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "comments", "comments"),
                ("create_index", "comments", "comments_post_idx"),
                ("add_constraint", "comments", "comments_post_id_fkey"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE comments (id INTEGER NOT NULL, post_id BIGINT NOT NULL, body TEXT, "
                "CONSTRAINT comments_pkey PRIMARY KEY (id));",
                "CREATE INDEX comments_post_idx ON comments (post_id);",
                "ALTER TABLE comments ADD CONSTRAINT comments_post_id_fkey "
                "FOREIGN KEY (post_id) REFERENCES posts (id);",
            ),
        )

    def test_add_columns_classified_by_nullability(self) -> None:
        target = BASE.replace(
            "age SMALLINT",
            "age SMALLINT, bio TEXT, active BOOLEAN NOT NULL DEFAULT TRUE, tier INT NOT NULL",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.target for op in plan.operations], ["bio", "active", "tier"])
        self.assertEqual(op_for(plan, "add_column", "bio").risk, SAFE)
        self.assertEqual(op_for(plan, "add_column", "active").risk, SAFE)
        self.assertEqual(op_for(plan, "add_column", "tier").risk, LOCK_WARNING)
        self.assertEqual(
            op_for(plan, "add_column", "active").forward_sql,
            ("ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;",),
        )

    def test_widening_type_change_is_reversible_lock_warning(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(255)").replace(
            "age SMALLINT", "age BIGINT"
        )
        plan = plan_migration(BASE, target)
        email = op_for(plan, "alter_column_type", "email")
        self.assertEqual(email.risk, LOCK_WARNING)
        self.assertEqual(email.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",))
        self.assertEqual(email.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))
        self.assertEqual(op_for(plan, "alter_column_type", "age").risk, LOCK_WARNING)


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self) -> None:
        target = BASE.replace("    nickname TEXT,\n", "")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_column", "users", "nickname")])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(op.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.highest_risk, DESTRUCTIVE)

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(50)").replace(
            "nickname TEXT", "nickname INT"
        )
        plan = plan_migration(BASE, target)
        for column in ("email", "nickname"):
            op = op_for(plan, "alter_column_type", column)
            self.assertEqual(op.risk, DESTRUCTIVE)
            self.assertIsNone(op.rollback_sql)

    def test_drop_referenced_table_drops_foreign_keys_first(self) -> None:
        base = BASE + "CREATE TABLE tags (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts);"
        target = "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT, age SMALLINT);"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "posts", "posts_user_id_fkey"),
                ("drop_constraint", "tags", "tags_post_id_fkey"),
                ("drop_table", "posts", "posts"),
                ("drop_table", "tags", "tags"),
            ],
        )
        self.assertEqual(op_for(plan, "drop_table", "posts").risk, DESTRUCTIVE)
        self.assertEqual(plan.forward_sql[2], "DROP TABLE posts;")
        self.assertIsNone(plan.rollback_sql)


class TestIndexChanges(unittest.TestCase):
    def test_index_rebuild_drops_then_recreates(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);",
            "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "posts", "posts_user_idx"), ("create_index", "posts", "posts_user_idx")],
        )
        drop, create = plan.operations
        self.assertEqual(drop.risk, SAFE)
        self.assertEqual(create.risk, LOCK_WARNING)
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX posts_user_idx;",
                "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX posts_user_idx;",
                "CREATE INDEX posts_user_idx ON posts (user_id);",
            ),
        )

    def test_rebuild_around_dropped_column(self) -> None:
        target = BASE.replace("    title VARCHAR(200),\n", "    slug TEXT,\n").replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);", ""
        )
        base = BASE + "CREATE INDEX posts_title_idx ON posts (title);"
        target += "CREATE INDEX posts_title_idx ON posts (slug);"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "posts", "posts_title_idx"),
                ("drop_index", "posts", "posts_user_idx"),
                ("drop_column", "posts", "title"),
                ("add_column", "posts", "slug"),
                ("create_index", "posts", "posts_title_idx"),
            ],
        )

    def test_index_add_and_drop_are_reversible(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);",
            "CREATE INDEX users_age_idx ON users (age);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX users_age_idx ON users (age);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_age_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )


class TestRollbackAndDeterminism(unittest.TestCase):
    def test_column_alterations_roll_back_in_reverse_order(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT NOT NULL DEFAULT 'anon'").replace(
            "email VARCHAR(100) NOT NULL UNIQUE", "email VARCHAR(100) UNIQUE"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.target, op.risk) for op in plan.operations],
            [
                ("drop_not_null", "email", SAFE),
                ("set_not_null", "nickname", LOCK_WARNING),
                ("alter_column_default", "nickname", SAFE),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
            ),
        )

    def test_constraint_changes_are_reversible(self) -> None:
        target = BASE.replace("age SMALLINT", "age SMALLINT CHECK (age >= 0)")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_constraint", LOCK_WARNING))
        self.assertEqual(
            op.forward_sql,
            ("ALTER TABLE users ADD CONSTRAINT users_age_check CHECK (age >= 0);",),
        )
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users DROP CONSTRAINT users_age_check;",))
        reverse = plan_migration(target, BASE)
        self.assertEqual(reverse.forward_sql, plan.rollback_sql)

    def test_full_create_plan_rolls_back_to_empty(self) -> None:
        plan = plan_migration("", BASE)
        self.assertEqual(plan.rollback_sql[-2:], ("DROP TABLE users;", "DROP TABLE posts;"))
        self.assertEqual(plan.rollback_sql[0], "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;")

    def test_every_operation_has_known_risk_and_output_is_deterministic(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT, created TIMESTAMP);
        CREATE TABLE audit (id INT PRIMARY KEY, user_id BIGINT REFERENCES users);
        CREATE UNIQUE INDEX users_email_idx ON users (email);
        """
        first = diff_schemas(BASE, target)
        self.assertEqual(first, diff_schemas(parse_schema(BASE), parse_schema(target)))
        self.assertTrue(first)
        for op in first:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
        self.assertEqual(
            [op.kind for op in first],
            [
                "drop_constraint",
                "drop_constraint",
                "drop_table",
                "create_table",
                "drop_column",
                "drop_column",
                "add_column",
                "alter_column_type",
                "alter_column_type",
                "drop_not_null",
                "create_index",
                "add_constraint",
            ],
        )


if __name__ == "__main__":
    unittest.main()
