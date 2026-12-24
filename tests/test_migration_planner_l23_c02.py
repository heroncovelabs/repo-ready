import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    Operation,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Index,
    SchemaValidationError,
    Table,
    build_schema,
    parse_ddl,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT,
    age SMALLINT
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    user_id INT REFERENCES users (id) ON DELETE CASCADE,
    body TEXT
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def kinds(operations: tuple[Operation, ...] | MigrationPlan) -> list[str]:
    if isinstance(operations, MigrationPlan):
        operations = operations.operations
    return [operation.kind for operation in operations]


def find(plan: MigrationPlan, kind: str, name: str) -> Operation:
    return next(op for op in plan.operations if op.kind == kind and op.name == name)


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_indexes(self) -> None:
        schema = parse_ddl(BASE)
        self.assertEqual([table.name for table in schema.tables], ["posts", "users"])
        users = schema.table("users")
        assert users is not None
        self.assertEqual(users.column_names, ("id", "email", "nickname", "age"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(100)", nullable=False))
        self.assertEqual(schema.indexes, (Index("posts_user_idx", "posts", ("user_id",)),))

    def test_column_constraints_become_named_table_constraints(self) -> None:
        schema = parse_ddl(BASE)
        users, posts = schema.table("users"), schema.table("posts")
        assert users is not None and posts is not None
        self.assertEqual(
            [(c.name, c.kind, c.columns) for c in users.constraints],
            [("users_pkey", PRIMARY_KEY, ("id",)), ("users_email_key", UNIQUE, ("email",))],
        )
        fk = posts.constraints[1]
        self.assertEqual((fk.name, fk.kind, fk.ref_table, fk.ref_columns), ("posts_user_id_fkey", FOREIGN_KEY, "users", ("id",)))
        self.assertEqual(fk.actions, ("ON DELETE CASCADE",))

    def test_normalizes_case_aliases_comments_and_quotes(self) -> None:
        schema = parse_ddl(
            """
            /* block comment */
            create table if not exists Accounts (  -- trailing comment
                ID integer constraint acct_pk primary key,
                "DisplayName" character varying(40) default 'anon',
                active bool not null default TRUE,
                balance decimal(10,2) check (balance >= 0),
                created timestamp with time zone default now(),
                CONSTRAINT acct_name_uq UNIQUE ("DisplayName")
            );
            create unique index if not exists acct_active_idx on accounts (active, id);
            """
        )
        table = schema.table("accounts")
        assert table is not None
        self.assertEqual(
            table.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("DisplayName", "VARCHAR(40)", default="'anon'"),
                Column("active", "BOOLEAN", nullable=False, default="TRUE"),
                Column("balance", "NUMERIC(10, 2)"),
                Column("created", "TIMESTAMP WITH TIME ZONE", default="NOW()"),
            ),
        )
        self.assertEqual(
            [(c.name, c.kind) for c in table.constraints],
            [("acct_pk", PRIMARY_KEY), ("accounts_balance_check", CHECK), ("acct_name_uq", UNIQUE)],
        )
        self.assertEqual(table.constraints[1].expression, "BALANCE >= 0")
        self.assertEqual(schema.indexes, (Index("acct_active_idx", "accounts", ("active", "id"), unique=True),))

    def test_table_level_primary_key_forces_not_null(self) -> None:
        table = parse_ddl("CREATE TABLE t (a INT, b INT, PRIMARY KEY (a, b));").table("t")
        assert table is not None
        self.assertFalse(any(column.nullable for column in table.columns))

    def test_table_sql_round_trips(self) -> None:
        schema = parse_ddl(BASE)
        regenerated = "\n".join(
            [table.to_sql() for table in reversed(schema.tables)] + [index.to_sql() for index in schema.indexes]
        )
        self.assertEqual(parse_ddl(regenerated), schema)

    def test_unsupported_and_malformed_statements_fail_closed(self) -> None:
        cases = {
            "DROP TABLE users;": "unsupported_statement",
            "CREATE VIEW v AS SELECT 1;": "unsupported_statement",
            "CREATE TABLE t (id INT;": "syntax_error",
            "CREATE TABLE t (id INT NOT);": "syntax_error",
            "CREATE TABLE t (id);": "syntax_error",
            "CREATE TABLE t (id INT) extra;": "syntax_error",
            "CREATE TABLE t (id INT ? 1);": "syntax_error",
            "CREATE TABLE a (id INT); CREATE TABLE b (a_id INT REFERENCES a);": "syntax_error",
        }
        for sql, code in cases.items():
            with self.subTest(sql=sql):
                with self.assertRaises(SchemaValidationError) as caught:
                    parse_ddl(sql)
                self.assertEqual(caught.exception.code, code)


class TestValidation(unittest.TestCase):
    def assert_code(self, sql: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_ddl(sql)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_code("CREATE TABLE t (id INT); CREATE TABLE T (id INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, ID BIGINT);", "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_code(
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);", "duplicate_index"
        )
        self.assert_code(
            "CREATE TABLE t (id INT CONSTRAINT k UNIQUE, v INT CONSTRAINT k UNIQUE);", "duplicate_constraint"
        )

    def test_multiple_primary_keys(self) -> None:
        self.assert_code("CREATE TABLE t (a INT PRIMARY KEY, b INT PRIMARY KEY);", "multiple_primary_keys")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, o INT REFERENCES missing (id));", "invalid_foreign_key")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_code(
            "CREATE TABLE a (id INT); CREATE TABLE b (a_id INT REFERENCES a (nope));", "invalid_foreign_key"
        )

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_code(
            "CREATE TABLE a (x INT, y INT); CREATE TABLE b (x INT, FOREIGN KEY (x) REFERENCES a (x, y));",
            "invalid_foreign_key",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, UNIQUE (nope));", "unknown_column")
        self.assert_code("CREATE TABLE t (id INT); CREATE INDEX i ON t (nope);", "unknown_column")
        self.assert_code("CREATE INDEX i ON missing (id);", "unknown_table")

    def test_build_schema_validates_programmatic_models(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            build_schema([Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))])
        self.assertEqual(caught.exception.code, "duplicate_table")

    def test_planner_rejects_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, "CREATE TABLE users (id INT, id INT);")
        self.assertEqual(caught.exception.code, "duplicate_column")

    def test_foreign_key_cycle_between_new_tables(self) -> None:
        target = (
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));"
        )
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration("", target)
        self.assertEqual(caught.exception.code, "foreign_key_cycle")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.reversible)

    def test_new_tables_are_created_in_dependency_order(self) -> None:
        target = (
            "CREATE TABLE comments (id INT PRIMARY KEY, author_id INT REFERENCES authors (id));"
            "CREATE TABLE authors (id INT PRIMARY KEY);"
            "CREATE INDEX comments_author_idx ON comments (author_id);"
        )
        plan = plan_migration("", target)
        self.assertEqual(kinds(plan), ["add_table", "add_table", "add_index"])
        self.assertEqual([op.name for op in plan.operations], ["authors", "comments", "comments_author_idx"])
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql[1],
            "CREATE TABLE comments (id INTEGER NOT NULL, author_id INTEGER, "
            "CONSTRAINT comments_pkey PRIMARY KEY (id), "
            "CONSTRAINT comments_author_id_fkey FOREIGN KEY (author_id) REFERENCES authors (id));",
        )

    def test_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace("age SMALLINT", "age SMALLINT, bio TEXT, score INT NOT NULL DEFAULT 0")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), ["add_column", "add_column"])
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;",
            ),
        )

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(BASE, BASE.replace("age SMALLINT", "age SMALLINT, tier INT NOT NULL"))
        self.assertEqual(find(plan, "add_column", "tier").risk, LOCK_WARNING)

    def test_index_on_existing_table_warns(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE INDEX users_age_idx ON users (age);")
        op = find(plan, "add_index", "users_age_idx")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("CREATE INDEX users_age_idx ON users (age);",))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        plan = plan_migration(BASE, BASE.replace("    nickname TEXT,\n", ""))
        self.assertEqual(kinds(plan), ["drop_column"])
        op = plan.operations[0]
        self.assertEqual((op.table, op.name, op.risk), ("users", "nickname", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_dropping_foreign_key_column_drops_constraint_first(self) -> None:
        target = BASE.replace("    user_id INT REFERENCES users (id) ON DELETE CASCADE,\n", "").replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);", ""
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), ["drop_constraint", "drop_index", "drop_column"])
        self.assertEqual(plan.forward_sql[0], "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;")

    def test_dropped_tables_go_last_dependents_first(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE audit (id INT);")
        self.assertEqual(kinds(plan), ["add_table", "drop_table", "drop_table"])
        self.assertEqual(plan.forward_sql[1:], ("DROP TABLE posts;", "DROP TABLE users;"))
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations[1:]))

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(20)"))
        op = find(plan, "alter_column_type", "email")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertIsNone(op.rollback_sql)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_columns_rebuild(self) -> None:
        target = BASE.replace("ON posts (user_id)", "ON posts (user_id, id)")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), ["rebuild_index"])
        op = plan.operations[0]
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id, id);"),
        )
        self.assertEqual(
            op.rollback_sql,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )

    def test_uniqueness_change_rebuilds(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX", "CREATE UNIQUE INDEX"))
        op = find(plan, "rebuild_index", "posts_user_idx")
        self.assertEqual(op.forward_sql[1], "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id);")

    def test_rebuild_runs_after_column_added_for_it(self) -> None:
        target = BASE.replace("body TEXT", "body TEXT, rank INT").replace("ON posts (user_id)", "ON posts (rank)")
        self.assertEqual(kinds(diff_schemas(BASE, target)), ["add_column", "rebuild_index"])

    def test_dropped_index_is_recreated_on_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", ""))
        op = find(plan, "drop_index", "posts_user_idx")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("CREATE INDEX posts_user_idx ON posts (user_id);",))

    def test_indexes_of_dropped_tables_are_not_dropped_separately(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT, age SMALLINT);"
        self.assertEqual(kinds(plan_migration(BASE, target)), ["drop_table"])


class TestRollback(unittest.TestCase):
    def test_lossless_plan_rolls_back_in_reverse_order(self) -> None:
        target = (
            BASE.replace("VARCHAR(100)", "VARCHAR(255)")
            .replace("age SMALLINT", "age INTEGER, bio TEXT DEFAULT 'n/a'")
            .replace("body TEXT", "body TEXT NOT NULL")
            + "CREATE TABLE tags (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts (id));"
            + "CREATE INDEX tags_post_idx ON tags (post_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            ["add_column", "alter_column_nullability", "alter_column_type", "alter_column_type", "add_table", "add_index"],
        )
        self.assertEqual(plan.max_risk, LOCK_WARNING)
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX tags_post_idx;",
                "DROP TABLE tags;",
                "ALTER TABLE users ALTER COLUMN age TYPE SMALLINT;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE posts ALTER COLUMN body DROP NOT NULL;",
                "ALTER TABLE users DROP COLUMN bio;",
            ),
        )

    def test_rollback_restores_base_schema(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT DEFAULT 'x'") + "CREATE INDEX users_age_idx ON users (age);"
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql, backward.forward_sql)

    def test_constraint_changes_are_reversible(self) -> None:
        target = BASE.replace(" ON DELETE CASCADE", "").replace("age SMALLINT", "age SMALLINT CHECK (age > 0)")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                ("drop_constraint", "posts_user_id_fkey", SAFE),
                ("add_constraint", "users_age_check", LOCK_WARNING),
                ("add_constraint", "posts_user_id_fkey", LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;",
                "ALTER TABLE users DROP CONSTRAINT users_age_check;",
                "ALTER TABLE posts ADD CONSTRAINT posts_user_id_fkey FOREIGN KEY (user_id) "
                "REFERENCES users (id) ON DELETE CASCADE;",
            ),
        )

    def test_widening_rules(self) -> None:
        cases = [
            ("INT", "BIGINT", LOCK_WARNING),
            ("BIGINT", "INT", DESTRUCTIVE),
            ("VARCHAR(10)", "TEXT", LOCK_WARNING),
            ("VARCHAR(10)", "VARCHAR", LOCK_WARNING),
            ("NUMERIC(10,2)", "NUMERIC(12,3)", LOCK_WARNING),
            ("NUMERIC(10,2)", "NUMERIC(10,3)", DESTRUCTIVE),
            ("REAL", "DOUBLE PRECISION", LOCK_WARNING),
            ("TEXT", "INT", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                plan = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                (op,) = plan.operations
                self.assertEqual(op.risk, risk)
                self.assertEqual(op.reversible, risk == LOCK_WARNING)


class TestDeterminism(unittest.TestCase):
    def test_plan_independent_of_statement_order(self) -> None:
        statements = [s for s in BASE.split(";") if s.strip()]
        reordered = ";".join(reversed(statements)) + ";"
        target = BASE.replace("nickname TEXT", "nickname VARCHAR(50)") + "CREATE TABLE z (id INT); CREATE TABLE a (id INT);"
        self.assertEqual(plan_migration(BASE, target), plan_migration(reordered, target))
        self.assertEqual(plan_migration(BASE, target).to_dict(), plan_migration(BASE, target).to_dict())

    def test_every_operation_has_a_known_risk(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT);")
        self.assertTrue(plan.operations)
        self.assertTrue(all(op.risk in RISK_LEVELS for op in plan.operations))
        self.assertEqual(plan.to_dict()["max_risk"], DESTRUCTIVE)


if __name__ == "__main__":
    unittest.main()
