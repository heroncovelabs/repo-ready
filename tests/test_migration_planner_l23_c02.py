import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening_type_change,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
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
    render_create_index,
    render_create_table,
)

USERS = """
CREATE TABLE users (
    id int PRIMARY KEY,
    email varchar(100) NOT NULL UNIQUE,
    name text
);
CREATE INDEX users_email_idx ON users (email);
"""


def ops(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.name, op.risk) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_and_normalizes_tables(self) -> None:
        schema = parse_schema(
            """
            -- users table
            create table Users (
                ID Int4 primary key,
                Email Character Varying( 255 ) not null,
                score decimal(10, 2) default 0,
                created timestamp with time zone default NOW(),
                /* quoted names keep their case */
                "Nick" text
            );
            """
        )
        users = schema.table("users")
        self.assertIsNotNone(users)
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(255)", nullable=False),
                Column("score", "NUMERIC(10,2)", default="0"),
                Column("created", "TIMESTAMPTZ", default="now()"),
                Column("Nick", "TEXT"),
            ),
        )
        self.assertEqual(users.constraints, (Constraint("users_pkey", PRIMARY_KEY, ("id",)),))

    def test_inline_and_table_constraints_get_deterministic_names(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE orgs (id INTEGER PRIMARY KEY);
            CREATE TABLE members (
                org_id INTEGER REFERENCES orgs ON DELETE CASCADE,
                email TEXT UNIQUE,
                age INTEGER CHECK (age >= 0),
                CONSTRAINT members_pk PRIMARY KEY (org_id, email),
                CHECK (length(email) > 3)
            );
            """
        )
        members = schema.table("members")
        self.assertEqual(
            members.constraints,
            (
                Constraint("members_check", CHECK, expression="age >= 0"),
                Constraint("members_check1", CHECK, expression="length(email) > 3"),
                Constraint("members_email_key", UNIQUE, ("email",)),
                Constraint(
                    "members_org_id_fkey", FOREIGN_KEY, ("org_id",), "orgs", ("id",),
                    on_delete="CASCADE",
                ),
                Constraint("members_pk", PRIMARY_KEY, ("org_id", "email")),
            ),
        )
        self.assertFalse(members.column("org_id").nullable)

    def test_indexes_are_parsed(self) -> None:
        schema = parse_schema(USERS + "CREATE UNIQUE INDEX IF NOT EXISTS users_name_uq ON users (name, id);")
        self.assertEqual(
            schema.indexes,
            (
                Index("users_email_idx", "users", ("email",)),
                Index("users_name_uq", "users", ("name", "id"), unique=True),
            ),
        )

    def test_statement_order_does_not_matter(self) -> None:
        first = parse_schema("CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b);")
        second = parse_schema("CREATE TABLE a (b_id INT REFERENCES b); CREATE TABLE b (id INT PRIMARY KEY);")
        self.assertEqual(first, second)
        self.assertEqual([t.name for t in first.tables], ["a", "b"])

    def test_rendered_ddl_round_trips(self) -> None:
        schema = parse_schema(
            USERS
            + """
            CREATE TABLE "Posts" (
                id BIGINT PRIMARY KEY,
                author INTEGER NOT NULL REFERENCES users (id) ON UPDATE SET NULL,
                "check" TEXT DEFAULT 'x''y',
                CHECK (id > 0)
            );
            """
        )
        ddl = ";\n".join(
            [render_create_table(t) for t in schema.tables]
            + [render_create_index(i) for i in schema.indexes]
        )
        self.assertEqual(parse_schema(ddl), schema)

    def test_unsupported_statement_fails_closed(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(USERS + "ALTER TABLE users ADD COLUMN x INT;")
        self.assertEqual(ctx.exception.code, "unsupported_statement")

    def test_syntax_errors_fail_closed(self) -> None:
        for ddl in (
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT COLLATE c)",
            "CREATE TABLE t (id VARCHAR(abc))",
            "CREATE TABLE t (id INT) extra",
            "CREATE TABLE t (id INT DEFAULT 'unterminated)",
            "CREATE INDEX ON t (id)",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(SchemaValidationError) as ctx:
                parse_schema(ddl)
            self.assertEqual(ctx.exception.code, "syntax_error")


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (id INT); CREATE TABLE T (x INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid('CREATE TABLE t (id INT, "id" TEXT);', "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assert_invalid(
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);",
            "duplicate_index",
        )

    def test_duplicate_constraint_and_primary_key(self) -> None:
        self.assert_invalid(
            "CREATE TABLE t (a INT CONSTRAINT k UNIQUE, b INT CONSTRAINT k UNIQUE);",
            "duplicate_constraint",
        )
        self.assert_invalid("CREATE TABLE t (a INT PRIMARY KEY, b INT PRIMARY KEY);", "duplicate_constraint")

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")
        self.assert_invalid("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assert_invalid("CREATE TABLE t (a INT); CREATE INDEX i ON u (a);", "unknown_table")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE a (x INT REFERENCES missing (id));",
            "unknown column": "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (x INT REFERENCES b (nope));",
            "no primary key": "CREATE TABLE b (id INT); CREATE TABLE a (x INT REFERENCES b);",
            "not unique": "CREATE TABLE b (id INT PRIMARY KEY, n INT); CREATE TABLE a (x INT REFERENCES b (n));",
            "arity": (
                "CREATE TABLE b (id INT PRIMARY KEY, n INT, UNIQUE (id, n));"
                "CREATE TABLE a (x INT, FOREIGN KEY (x) REFERENCES b (id, n));"
            ),
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assert_invalid(ddl, "invalid_foreign_key")

    def test_unique_index_is_a_valid_foreign_key_target(self) -> None:
        schema = parse_schema(
            "CREATE TABLE b (n INT); CREATE UNIQUE INDEX b_n ON b (n);"
            "CREATE TABLE a (x INT REFERENCES b (n));"
        )
        self.assertEqual(len(schema.tables), 2)

    def test_directly_built_schema_is_validated(self) -> None:
        table = Table("t", (Column("id", "INTEGER"),))
        with self.assertRaises(SchemaValidationError) as ctx:
            Schema((table, table))
        self.assertEqual(ctx.exception.code, "duplicate_table")

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(USERS, USERS + "CREATE TABLE p (u INT REFERENCES ghosts);")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")


class TestDiff(unittest.TestCase):
    def test_identical_schemas_have_no_changes(self) -> None:
        self.assertEqual(diff_schemas(parse_schema(USERS), parse_schema(USERS)), ())
        plan = plan_migration(USERS, USERS)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.risk, SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_equivalent_spellings_have_no_changes(self) -> None:
        other = """
        CREATE INDEX users_email_idx ON USERS (EMAIL);
        CREATE TABLE users (ID INTEGER NOT NULL, email CHARACTER VARYING(100) NOT NULL,
                            name TEXT, PRIMARY KEY (id), UNIQUE (email));
        """
        self.assertEqual(plan_migration(USERS, other).operations, ())

    def test_detects_every_change_kind(self) -> None:
        target = """
        CREATE TABLE users (id bigint PRIMARY KEY, email varchar(100) NOT NULL UNIQUE,
                            nickname text);
        CREATE INDEX users_email_idx ON users (email, id);
        CREATE TABLE posts (id int PRIMARY KEY);
        """
        changes = diff_schemas(parse_schema(USERS), parse_schema(target))
        self.assertEqual(
            [(c.kind, c.table, c.name) for c in changes],
            [
                ("add_table", "posts", "posts"),
                ("drop_column", "users", "name"),
                ("alter_column_type", "users", "id"),
                ("add_column", "users", "nickname"),
                ("rebuild_index", "users", "users_email_idx"),
            ],
        )
        self.assertEqual(changes[2].before.data_type, "INTEGER")
        self.assertEqual(changes[2].after.data_type, "BIGINT")

    def test_detects_table_drop(self) -> None:
        changes = diff_schemas(parse_schema(USERS + "CREATE TABLE old (id INT);"), parse_schema(USERS))
        self.assertEqual([(c.kind, c.name) for c in changes], [("drop_table", "old")])


class TestPlanner(unittest.TestCase):
    def test_additive_changes_are_safe_and_reversible(self) -> None:
        target = USERS.replace("name text", "name text, bio text") + """
        CREATE TABLE posts (id INT PRIMARY KEY, author_id INT NOT NULL REFERENCES users (id));
        CREATE INDEX posts_author_idx ON posts (author_id);
        """
        plan = plan_migration(USERS, target)
        self.assertEqual(
            ops(plan),
            [
                ("add_table", "posts", SAFE),
                ("add_column", "bio", SAFE),
                ("add_index", "posts_author_idx", SAFE),
                ("add_constraint", "posts_author_id_fkey", SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE posts (id INTEGER NOT NULL, author_id INTEGER NOT NULL, "
                "CONSTRAINT posts_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "CREATE INDEX posts_author_idx ON posts (author_id);",
                "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey "
                "FOREIGN KEY (author_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual(plan.risk, SAFE)
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_author_id_fkey;",
                "DROP INDEX posts_author_idx;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE posts;",
            ),
        )

    def test_not_null_column_addition_warns_about_locks(self) -> None:
        target = USERS.replace("name text", "name text, active boolean NOT NULL DEFAULT true")
        (operation,) = plan_migration(USERS, target).operations
        self.assertEqual(operation.risk, LOCK_WARNING)
        self.assertEqual(
            operation.forward_sql,
            "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT true;",
        )
        self.assertEqual(operation.rollback_sql, "ALTER TABLE users DROP COLUMN active;")

    def test_destructive_column_drop_has_no_rollback(self) -> None:
        plan = plan_migration(USERS, USERS.replace(",\n    name text", ""))
        (operation,) = plan.operations
        self.assertEqual((operation.kind, operation.risk), ("drop_column", DESTRUCTIVE))
        self.assertEqual(operation.forward_sql, "ALTER TABLE users DROP COLUMN name;")
        self.assertIsNone(operation.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertEqual(plan.irreversible_operations, (operation,))

    def test_dropping_an_indexed_column_drops_the_index_first(self) -> None:
        target = USERS.replace("email varchar(100) NOT NULL UNIQUE,", "").replace(
            "CREATE INDEX users_email_idx ON users (email);", ""
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            ops(plan),
            [
                ("drop_constraint", "users_email_key", SAFE),
                ("drop_index", "users_email_idx", LOCK_WARNING),
                ("drop_column", "email", DESTRUCTIVE),
            ],
        )

    def test_table_drop_removes_foreign_keys_before_tables(self) -> None:
        base = USERS + """
        CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users);
        CREATE TABLE comments (post_id INT REFERENCES posts);
        """
        plan = plan_migration(base, USERS)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE comments DROP CONSTRAINT comments_post_id_fkey;",
                "ALTER TABLE posts DROP CONSTRAINT posts_author_id_fkey;",
                "DROP TABLE comments;",
                "DROP TABLE posts;",
            ),
        )
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertIsNone(plan.rollback_sql)

    def test_index_rebuild_drops_then_recreates(self) -> None:
        target = USERS.replace(
            "CREATE INDEX users_email_idx ON users (email);",
            "CREATE UNIQUE INDEX users_email_idx ON users (email, name);",
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            ops(plan),
            [("drop_index", "users_email_idx", LOCK_WARNING), ("add_index", "users_email_idx", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX users_email_idx;",
                "CREATE UNIQUE INDEX users_email_idx ON users (email, name);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )

    def test_index_on_existing_table_warns_about_locks(self) -> None:
        plan = plan_migration(USERS, USERS + "CREATE INDEX users_name_idx ON users (name);")
        self.assertEqual(ops(plan), [("add_index", "users_name_idx", LOCK_WARNING)])
        self.assertEqual(plan.rollback_sql, ("DROP INDEX users_name_idx;",))

    def test_type_widening_is_reversible_and_narrowing_is_destructive(self) -> None:
        widened = plan_migration(USERS, USERS.replace("varchar(100)", "varchar(255)"))
        (operation,) = widened.operations
        self.assertEqual(operation.risk, LOCK_WARNING)
        self.assertEqual(operation.forward_sql, "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);")
        self.assertEqual(operation.rollback_sql, "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);")

        narrowed = plan_migration(USERS, USERS.replace("varchar(100)", "varchar(20)"))
        (operation,) = narrowed.operations
        self.assertEqual(operation.risk, DESTRUCTIVE)
        self.assertIsNone(operation.rollback_sql)

    def test_nullability_and_default_changes_roll_back(self) -> None:
        target = USERS.replace("name text", "name text NOT NULL DEFAULT 'anon'")
        plan = plan_migration(USERS, target)
        self.assertEqual(
            ops(plan),
            [("alter_column_default", "name", SAFE), ("alter_column_nullability", "name", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ALTER COLUMN name SET DEFAULT 'anon';",
                "ALTER TABLE users ALTER COLUMN name SET NOT NULL;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN name DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN name DROP DEFAULT;",
            ),
        )
        reverse = plan_migration(target, USERS)
        self.assertEqual([op.risk for op in reverse.operations], [SAFE, SAFE])

    def test_constraint_on_existing_table_is_rebuilt_and_reversible(self) -> None:
        base = USERS + "CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users);"
        target = base.replace("REFERENCES users", "REFERENCES users ON DELETE CASCADE")
        plan = plan_migration(base, target)
        self.assertEqual(
            ops(plan),
            [
                ("drop_constraint", "posts_author_id_fkey", SAFE),
                ("add_constraint", "posts_author_id_fkey", LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_author_id_fkey;",
                "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey "
                "FOREIGN KEY (author_id) REFERENCES users (id);",
            ),
        )

    def test_mixed_plan_is_phase_ordered_and_deterministic(self) -> None:
        target = """
        CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users);
        CREATE INDEX users_name_idx ON users (name);
        CREATE TABLE users (id bigint PRIMARY KEY, name text, joined date);
        """
        plan = plan_migration(USERS, target)
        self.assertEqual(
            [op.kind for op in plan.operations],
            [
                "drop_constraint",
                "drop_index",
                "drop_column",
                "add_table",
                "add_column",
                "alter_column_type",
                "add_index",
                "add_constraint",
            ],
        )
        self.assertTrue(all(op.risk in RISK_LEVELS for op in plan.operations))
        self.assertTrue(all(op.reason for op in plan.operations))
        self.assertEqual(plan, plan_migration(parse_schema(USERS), parse_schema(target)))


class TestTypeWidening(unittest.TestCase):
    def test_widening_rules(self) -> None:
        cases = [
            ("SMALLINT", "INTEGER", True),
            ("INTEGER", "BIGINT", True),
            ("BIGINT", "INTEGER", False),
            ("REAL", "DOUBLE PRECISION", True),
            ("VARCHAR(10)", "VARCHAR(20)", True),
            ("VARCHAR(10)", "VARCHAR", True),
            ("VARCHAR(10)", "TEXT", True),
            ("VARCHAR", "VARCHAR(10)", False),
            ("TEXT", "VARCHAR(10)", False),
            ("CHAR(2)", "CHAR(4)", True),
            ("NUMERIC(5,2)", "NUMERIC(7,2)", True),
            ("NUMERIC(5,2)", "NUMERIC(5,3)", False),
            ("NUMERIC(5)", "NUMERIC(6,1)", True),
            ("NUMERIC(5,2)", "NUMERIC", True),
            ("INTEGER", "TEXT", False),
        ]
        for old, new, expected in cases:
            with self.subTest(old=old, new=new):
                self.assertIs(is_widening_type_change(old, new), expected)


if __name__ == "__main__":
    unittest.main()
