import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    diff_schemas,
    plan_migration,
    plan_migration_from_ddl,
)
from repo_ready.sql_schema_model_l23_b02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    DDLParseError,
    Index,
    SchemaValidationError,
    Table,
    build_schema,
    parse_schema,
    split_type,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname VARCHAR(50)
);
CREATE INDEX users_nickname_idx ON users (nickname);
"""


def kinds(plan) -> list[str]:
    return [op.kind for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_normalized_table_model(self) -> None:
        schema = parse_schema(
            """
            -- users table
            CREATE TABLE IF NOT EXISTS "Users" (
                id int4 PRIMARY KEY,
                Email character varying ( 100 ) NOT NULL,
                score decimal(10, 2) DEFAULT 0,
                active bool DEFAULT true,
                created_at TIMESTAMP DEFAULT now(),
                /* table constraint */
                CONSTRAINT users_email_uq UNIQUE (email)
            );
            """
        )
        users = schema.table("users")
        assert users is not None
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("score", "NUMERIC(10,2)", default="0"),
                Column("active", "BOOLEAN", default="TRUE"),
                Column("created_at", "TIMESTAMP", default="NOW()"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_email_uq", UNIQUE, ("email",)),
                Constraint("users_pkey", PRIMARY_KEY, ("id",)),
            ),
        )

    def test_inline_and_table_foreign_keys_get_default_names(self) -> None:
        schema = parse_schema(
            BASE
            + """
            CREATE TABLE orders (
                id BIGINT,
                user_id INT REFERENCES users (id),
                buyer_id INT,
                PRIMARY KEY (id),
                FOREIGN KEY (buyer_id) REFERENCES users (id)
            );
            """
        )
        orders = schema.table("orders")
        assert orders is not None
        self.assertEqual(
            orders.constraints,
            (
                Constraint("orders_buyer_id_fkey", FOREIGN_KEY, ("buyer_id",), "users", ("id",)),
                Constraint("orders_pkey", PRIMARY_KEY, ("id",)),
                Constraint("orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",)),
            ),
        )
        self.assertFalse(orders.columns[0].nullable)

    def test_indexes_and_tables_are_sorted(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE b (x INT);
            CREATE TABLE a (y INT);
            CREATE UNIQUE INDEX z_idx ON a (y);
            CREATE INDEX IF NOT EXISTS m_idx ON b (x)
            """
        )
        self.assertEqual([t.name for t in schema.tables], ["a", "b"])
        self.assertEqual(schema.indexes, (Index("m_idx", "b", ("x",)), Index("z_idx", "a", ("y",), unique=True)))

    def test_default_null_and_string_defaults(self) -> None:
        table = parse_schema("CREATE TABLE t (a TEXT DEFAULT NULL, b TEXT DEFAULT 'it''s' NOT NULL, c INT DEFAULT -1)")
        self.assertEqual(
            table.tables[0].columns,
            (
                Column("a", "TEXT", default="NULL"),
                Column("b", "TEXT", nullable=False, default="'it''s'"),
                Column("c", "INTEGER", default="-1"),
            ),
        )

    def test_unsupported_syntax_fails_closed(self) -> None:
        for ddl in (
            "CREATE VIEW v AS SELECT 1",
            "CREATE TABLE t (a INT CHECK (a > 0))",
            "CREATE TABLE t (a INT",
            "CREATE TABLE t (a INT REFERENCES u)",
            "CREATE TABLE t (a VARCHAR(x))",
            "CREATE TABLE t (a INT) garbage",
            "CREATE TABLE t (a TEXT DEFAULT 'unterminated)",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError):
                parse_schema(ddl)

    def test_round_trip_through_rendered_sql(self) -> None:
        schema = parse_schema(BASE)
        users = schema.table("users")
        assert users is not None
        rendered = users.to_sql() + "\n" + "\n".join(index.to_sql() for index in schema.indexes)
        self.assertEqual(parse_schema(rendered), schema)

    def test_split_type(self) -> None:
        self.assertEqual(split_type("NUMERIC(10,2)"), ("NUMERIC", (10, 2)))
        self.assertEqual(split_type("TEXT"), ("TEXT", ()))


class TestValidation(unittest.TestCase):
    def assert_code(self, code: str, ddl: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assert_code("duplicate_table", "CREATE TABLE t (a INT); CREATE TABLE T (b INT);")

    def test_duplicate_column(self) -> None:
        self.assert_code("duplicate_column", 'CREATE TABLE t (a INT, "A" TEXT)')

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_code("invalid_foreign_key", "CREATE TABLE t (a INT REFERENCES missing (id))")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_code(
            "invalid_foreign_key", "CREATE TABLE u (id INT); CREATE TABLE t (a INT REFERENCES u (nope))"
        )

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_code(
            "invalid_foreign_key",
            "CREATE TABLE u (id INT, k INT); CREATE TABLE t (a INT, FOREIGN KEY (a) REFERENCES u (id, k))",
        )

    def test_other_structural_errors(self) -> None:
        self.assert_code("unknown_column", "CREATE TABLE t (a INT, UNIQUE (b))")
        self.assert_code("multiple_primary_keys", "CREATE TABLE t (a INT PRIMARY KEY, b INT, CONSTRAINT p PRIMARY KEY (b))")
        self.assert_code("duplicate_constraint", "CREATE TABLE t (a INT CONSTRAINT c UNIQUE, b INT CONSTRAINT c UNIQUE)")
        self.assert_code("duplicate_index", "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a)")
        self.assert_code("unknown_table", "CREATE TABLE t (a INT); CREATE INDEX i ON u (a)")
        self.assert_code("unknown_column", "CREATE TABLE t (a INT); CREATE INDEX i ON t (b)")

    def test_build_schema_validates_programmatic_models(self) -> None:
        table = Table("t", (Column("a", "INTEGER"),))
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([table, table])
        self.assertEqual(ctx.exception.code, "duplicate_table")
        self.assertIsInstance(ctx.exception, ValueError)


class TestDiff(unittest.TestCase):
    def test_detects_every_change_kind_in_stable_order(self) -> None:
        base = parse_schema(BASE + "CREATE TABLE legacy (id INT);")
        target = parse_schema(
            """
            CREATE TABLE users (
                id BIGINT PRIMARY KEY,
                email VARCHAR(100) NOT NULL UNIQUE,
                bio TEXT
            );
            CREATE TABLE posts (id INT PRIMARY KEY);
            CREATE INDEX users_bio_idx ON users (bio);
            """
        )
        changes = diff_schemas(base, target)
        self.assertEqual(
            [(c.kind, c.table, c.name) for c in changes],
            [
                ("drop_table", "legacy", "legacy"),
                ("add_table", "posts", "posts"),
                ("add_column", "users", "bio"),
                ("alter_column_type", "users", "id"),
                ("drop_column", "users", "nickname"),
                ("add_index", "users", "users_bio_idx"),
                ("drop_index", "users", "users_nickname_idx"),
            ],
        )
        self.assertEqual(changes, diff_schemas(base, target))

    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration_from_ddl(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_column_order_and_spelling_are_ignored(self) -> None:
        reordered = """
            create table USERS (nickname varchar(50), email character varying(100) unique not null, id integer,
                                constraint users_pkey primary key (id));
            create index users_nickname_idx on users (nickname);
        """
        self.assertEqual(diff_schemas(parse_schema(BASE), parse_schema(reordered)), ())


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_and_nullable_column_are_reversible(self) -> None:
        target = BASE.replace("nickname VARCHAR(50)", "nickname VARCHAR(50),\n    bio TEXT") + """
            CREATE TABLE posts (id INT PRIMARY KEY, author_id INT NOT NULL REFERENCES users (id));
            CREATE INDEX posts_author_idx ON posts (author_id);
        """
        plan = plan_migration_from_ddl(BASE, target)
        self.assertEqual(kinds(plan), ["add_table", "add_column", "add_index", "add_foreign_key"])
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE posts (id INTEGER NOT NULL, author_id INTEGER NOT NULL, "
                "CONSTRAINT posts_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "CREATE INDEX posts_author_idx ON posts (author_id);",
                "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_author_id_fkey;",
                "DROP INDEX posts_author_idx;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE posts;",
            ),
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE, LOCK_WARNING, LOCK_WARNING])
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration_from_ddl("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT, b INT NOT NULL)")
        self.assertEqual(plan.operations[0].risk, LOCK_WARNING)
        with_default = plan_migration_from_ddl("CREATE TABLE t (a INT)", "CREATE TABLE t (a INT, b INT NOT NULL DEFAULT 0)")
        self.assertEqual(with_default.operations[0].risk, SAFE)
        self.assertEqual(with_default.forward_sql, ("ALTER TABLE t ADD COLUMN b INTEGER NOT NULL DEFAULT 0;",))

    def test_mutually_referencing_new_tables_add_foreign_keys_last(self) -> None:
        plan = plan_migration_from_ddl(
            "",
            """
            CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));
            CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
            """,
        )
        self.assertEqual(kinds(plan), ["add_table", "add_table", "add_foreign_key", "add_foreign_key"])
        self.assertTrue(plan.reversible)


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    nickname VARCHAR(50)", "").replace(
            "CREATE INDEX users_nickname_idx ON users (nickname);", ""
        )
        plan = plan_migration_from_ddl(BASE, target)
        self.assertEqual(kinds(plan), ["drop_index", "drop_column"])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX users_nickname_idx;", "ALTER TABLE users DROP COLUMN nickname;"),
        )
        drop = plan.operations[1]
        self.assertEqual(drop.risk, DESTRUCTIVE)
        self.assertIsNone(drop.rollback_sql)
        self.assertEqual(plan.irreversible_operations(), (drop,))
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_table_drop_removes_foreign_keys_first(self) -> None:
        base = BASE + "CREATE TABLE posts (id INT, author_id INT REFERENCES users (id));"
        plan = plan_migration_from_ddl(base, BASE)
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE posts DROP CONSTRAINT posts_author_id_fkey;", "DROP TABLE posts;"),
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, DESTRUCTIVE])
        self.assertIsNone(plan.rollback_sql)

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration_from_ddl(BASE, BASE.replace("VARCHAR(50)", "VARCHAR(10)"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk, op.rollback_sql), ("alter_column_type", DESTRUCTIVE, None))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(10);",))


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_and_recreated(self) -> None:
        target = BASE.replace(
            "CREATE INDEX users_nickname_idx ON users (nickname);",
            "CREATE UNIQUE INDEX users_nickname_idx ON users (nickname, email);",
        )
        changes = diff_schemas(parse_schema(BASE), parse_schema(target))
        self.assertEqual([c.kind for c in changes], ["change_index"])
        plan = plan_migration_from_ddl(BASE, target)
        self.assertEqual(kinds(plan), ["drop_index", "add_index"])
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX users_nickname_idx;",
                "CREATE UNIQUE INDEX users_nickname_idx ON users (nickname, email);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_nickname_idx;", "CREATE INDEX users_nickname_idx ON users (nickname);"),
        )
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_rebuild_straddles_column_changes(self) -> None:
        target = BASE.replace("nickname VARCHAR(50)", "handle TEXT").replace(
            "users_nickname_idx ON users (nickname)", "users_nickname_idx ON users (handle)"
        )
        plan = plan_migration_from_ddl(BASE, target)
        self.assertEqual(kinds(plan), ["drop_index", "drop_column", "add_column", "add_index"])

    def test_changed_constraint_is_rebuilt(self) -> None:
        plan = plan_migration_from_ddl(
            "CREATE TABLE t (a INT, b INT, CONSTRAINT t_uq UNIQUE (a))",
            "CREATE TABLE t (a INT, b INT, CONSTRAINT t_uq UNIQUE (a, b))",
        )
        self.assertEqual(kinds(plan), ["drop_constraint", "add_constraint"])
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE t DROP CONSTRAINT t_uq;", "ALTER TABLE t ADD CONSTRAINT t_uq UNIQUE (a);"),
        )


class TestRollbackGeneration(unittest.TestCase):
    def test_widening_type_change_is_reversible(self) -> None:
        cases = [
            ("INT", "BIGINT"),
            ("REAL", "DOUBLE PRECISION"),
            ("VARCHAR(10)", "VARCHAR(20)"),
            ("VARCHAR(10)", "TEXT"),
            ("NUMERIC(5,2)", "NUMERIC(8,3)"),
        ]
        for old, new in cases:
            with self.subTest(old=old, new=new):
                plan = plan_migration_from_ddl(f"CREATE TABLE t (a {old})", f"CREATE TABLE t (a {new})")
                (op,) = plan.operations
                self.assertEqual(op.risk, LOCK_WARNING)
                self.assertEqual(plan.rollback_sql, (f"ALTER TABLE t ALTER COLUMN a TYPE {normalized_type(old)};",))

    def test_lossy_type_changes_have_no_rollback(self) -> None:
        for old, new in [("BIGINT", "INT"), ("TEXT", "INT"), ("NUMERIC(8,3)", "NUMERIC(8,2)"), ("TEXT", "VARCHAR(5)")]:
            with self.subTest(old=old, new=new):
                plan = plan_migration_from_ddl(f"CREATE TABLE t (a {old})", f"CREATE TABLE t (a {new})")
                self.assertEqual(plan.max_risk, DESTRUCTIVE)
                self.assertIsNone(plan.rollback_sql)

    def test_nullability_and_default_changes_round_trip(self) -> None:
        plan = plan_migration_from_ddl(
            "CREATE TABLE t (a INT, b INT NOT NULL DEFAULT 1)",
            "CREATE TABLE t (a INT NOT NULL DEFAULT 0, b INT)",
        )
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                ("alter_column_nullability", "a", LOCK_WARNING),
                ("alter_column_default", "a", SAFE),
                ("alter_column_nullability", "b", SAFE),
                ("alter_column_default", "b", SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t ALTER COLUMN a SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN a SET DEFAULT 0;",
                "ALTER TABLE t ALTER COLUMN b DROP NOT NULL;",
                "ALTER TABLE t ALTER COLUMN b DROP DEFAULT;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t ALTER COLUMN b SET DEFAULT 1;",
                "ALTER TABLE t ALTER COLUMN b SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN a DROP DEFAULT;",
                "ALTER TABLE t ALTER COLUMN a DROP NOT NULL;",
            ),
        )

    def test_applying_rollback_restores_base_schema(self) -> None:
        base = parse_schema(BASE)
        target = parse_schema(BASE.replace("CREATE INDEX users_nickname_idx", "CREATE UNIQUE INDEX users_nickname_idx"))
        forward = plan_migration(base, target)
        backward = plan_migration(target, base)
        self.assertEqual(forward.rollback_sql, backward.forward_sql)

    def test_every_operation_has_a_known_risk(self) -> None:
        plan = plan_migration_from_ddl(BASE + "CREATE TABLE old (id INT);", "CREATE TABLE users (id TEXT)")
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.risk, (SAFE, LOCK_WARNING, DESTRUCTIVE))
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.reason)


def normalized_type(type_name: str) -> str:
    return {"INT": "INTEGER"}.get(type_name, type_name)


if __name__ == "__main__":
    unittest.main()
