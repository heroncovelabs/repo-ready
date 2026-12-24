import random
import unittest

from repo_ready.migration_planner_l23_c02 import (
    CHANGE_KINDS,
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_schema,
    render_create_table,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title VARCHAR(200)
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def plan(base: str, target: str) -> MigrationPlan:
    return plan_migration(base, target)


def kinds(result: MigrationPlan) -> list[str]:
    return [step.kind for step in result.steps]


def step_for(result: MigrationPlan, kind: str, name: str):
    return next(s for s in result.steps if s.kind == kind and s.name == name)


class TestParser(unittest.TestCase):
    def test_normalizes_identifiers_types_and_inline_constraints(self) -> None:
        schema = parse_schema(
            """
            -- leading comment
            create table "Users" (
                ID int4 primary key,
                Email character varying(50) not null unique,
                active bool default true,
                score decimal(10, 2) default -1 check (score >= 0) /* block */
            );
            """
        )
        users = schema.table("users")
        self.assertIsNotNone(users)
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(50)", nullable=False),
                Column("active", "BOOLEAN", default="TRUE"),
                Column("score", "NUMERIC(10,2)", default="-1"),
            ),
        )
        self.assertEqual(
            [(c.name, c.kind, c.columns) for c in users.constraints],
            [
                ("users_check", "check", ("score",)),
                ("users_email_key", "unique", ("email",)),
                ("users_pkey", "primary_key", ("id",)),
            ],
        )
        self.assertEqual(users.constraints[0].expression, "SCORE >= 0")

    def test_table_level_constraints_and_indexes(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE orgs (id INT, code TEXT, PRIMARY KEY (id), CONSTRAINT orgs_code UNIQUE (code));
            CREATE TABLE IF NOT EXISTS members (
                org_id INT,
                login TEXT,
                CONSTRAINT members_org_fk FOREIGN KEY (org_id) REFERENCES orgs (id)
                    ON DELETE SET NULL ON UPDATE NO ACTION
            );
            CREATE UNIQUE INDEX members_login_idx ON members (org_id, login);
            """
        )
        fk = schema.table("members").constraints[0]
        self.assertEqual(
            fk,
            Constraint(
                "members_org_fk",
                "foreign_key",
                ("org_id",),
                ref_table="orgs",
                ref_columns=("id",),
                on_delete="SET NULL",
                on_update="NO ACTION",
            ),
        )
        self.assertFalse(schema.table("orgs").column("id").nullable)
        self.assertEqual(
            schema.indexes, (Index("members_login_idx", "members", ("org_id", "login"), True),)
        )

    def test_equivalent_spellings_compare_equal(self) -> None:
        a = parse_schema("CREATE TABLE t (id INT PRIMARY KEY, name VARCHAR(10));")
        b = parse_schema('create table T ("ID" integer, NAME varchar ( 10 ), primary key (id))')
        self.assertEqual(a, b)

    def test_render_round_trips(self) -> None:
        schema = parse_schema(BASE)
        ddl = "\n".join(render_create_table(t) for t in schema.tables)
        ddl += "\nCREATE INDEX posts_user_idx ON posts (user_id);"
        self.assertEqual(parse_schema(ddl), schema)

    def test_rejects_malformed_or_unsupported_ddl(self) -> None:
        for ddl in (
            "CREATE VIEW v AS SELECT 1;",
            "DROP TABLE users;",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (id VARCHAR(abc));",
            "CREATE TABLE t (id INT) CREATE TABLE u (id INT);",
            "CREATE INDEX i ON t (lower(name));",
            "CREATE TABLE t (id INT REFERENCES u (id) ON DELETE EXPLODE);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError):
                parse_schema(ddl)


class TestValidation(unittest.TestCase):
    def assert_code(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_code("CREATE TABLE t (id INT); CREATE TABLE T (x INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, ID BIGINT);", "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_code(
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);",
            "duplicate_index",
        )
        self.assert_code(
            "CREATE TABLE t (a INT, CONSTRAINT c UNIQUE (a));"
            "CREATE TABLE u (a INT, CONSTRAINT c UNIQUE (a));",
            "duplicate_constraint",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, PRIMARY KEY (nope));", "unknown_column")
        self.assert_code("CREATE TABLE t (id INT); CREATE INDEX i ON t (nope);", "unknown_column")
        self.assert_code("CREATE TABLE t (id INT); CREATE INDEX i ON u (id);", "unknown_table")
        self.assert_code(
            "CREATE TABLE t (id INT PRIMARY KEY, other INT, PRIMARY KEY (other));",
            "multiple_primary_keys",
        )

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "missing table": "CREATE TABLE t (u INT REFERENCES users (id));",
            "missing column": (
                "CREATE TABLE users (id INT PRIMARY KEY);"
                "CREATE TABLE t (u INT REFERENCES users (uid));"
            ),
            "arity mismatch": (
                "CREATE TABLE users (id INT, org INT, PRIMARY KEY (id, org));"
                "CREATE TABLE t (u INT, FOREIGN KEY (u) REFERENCES users (id, org));"
            ),
            "not a key": (
                "CREATE TABLE users (id INT PRIMARY KEY, name TEXT);"
                "CREATE TABLE t (n TEXT REFERENCES users (name));"
            ),
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assert_code(ddl, "invalid_foreign_key")

    def test_unique_index_is_a_valid_foreign_key_target(self) -> None:
        schema = parse_schema(
            "CREATE TABLE users (id INT, name TEXT);"
            "CREATE UNIQUE INDEX users_name_idx ON users (name);"
            "CREATE TABLE t (n TEXT REFERENCES users (name));"
        )
        self.assertEqual(len(schema.tables), 2)

    def test_programmatic_schema_is_validated_before_planning(self) -> None:
        bad = Schema(tables=(Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), bad)
        self.assertEqual(ctx.exception.code, "duplicate_column")

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan(BASE, BASE + "CREATE TABLE posts (id INT);")
        self.assertEqual(ctx.exception.code, "duplicate_table")


class TestAdditiveChanges(unittest.TestCase):
    def test_no_changes_gives_empty_reversible_plan(self) -> None:
        result = plan(BASE, BASE)
        self.assertEqual(result.steps, ())
        self.assertEqual(result.rollback_sql, ())
        self.assertEqual(result.max_risk, SAFE)

    def test_add_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace(
            "nickname TEXT", "nickname TEXT, bio TEXT, karma INT NOT NULL DEFAULT 0"
        )
        result = plan(BASE, target)
        self.assertEqual(kinds(result), ["add_column", "add_column"])
        self.assertEqual({s.risk for s in result.steps}, {SAFE})
        self.assertEqual(
            result.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ADD COLUMN karma INTEGER NOT NULL DEFAULT 0;",
            ),
        )
        self.assertEqual(
            result.rollback_sql,
            (
                "ALTER TABLE users DROP COLUMN karma;",
                "ALTER TABLE users DROP COLUMN bio;",
            ),
        )

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        result = plan(BASE, BASE.replace("nickname TEXT", "nickname TEXT, karma INT NOT NULL"))
        self.assertEqual(result.steps[0].risk, LOCK_WARNING)
        self.assertTrue(result.is_reversible)

    def test_new_tables_are_created_before_foreign_keys(self) -> None:
        target = BASE + (
            "CREATE TABLE comments (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts (id),"
            " tag_id INT REFERENCES tags (id));"
            "CREATE TABLE tags (id INT PRIMARY KEY, label TEXT);"
            "CREATE INDEX comments_post_idx ON comments (post_id);"
        )
        result = plan(BASE, target)
        self.assertEqual(
            [(s.kind, s.name) for s in result.steps],
            [
                ("add_table", "comments"),
                ("add_table", "tags"),
                ("add_index", "comments_post_idx"),
                ("add_constraint", "comments_post_id_fkey"),
                ("add_constraint", "comments_tag_id_fkey"),
            ],
        )
        self.assertNotIn("REFERENCES", result.steps[0].forward_sql[0])
        self.assertEqual(result.steps[0].risk, SAFE)
        self.assertEqual(
            result.steps[3].forward_sql,
            (
                "ALTER TABLE comments ADD CONSTRAINT comments_post_id_fkey "
                "FOREIGN KEY (post_id) REFERENCES posts (id);",
            ),
        )
        self.assertEqual(
            result.rollback_sql[-2:], ("DROP TABLE tags;", "DROP TABLE comments;")
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        result = plan(BASE, BASE.replace(",\n    nickname TEXT", ""))
        self.assertEqual(kinds(result), ["drop_column"])
        step = result.steps[0]
        self.assertEqual(step.risk, DESTRUCTIVE)
        self.assertEqual(step.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(step.rollback_sql)
        self.assertFalse(result.is_reversible)
        self.assertIsNone(result.rollback_sql)
        self.assertEqual(result.max_risk, DESTRUCTIVE)

    def test_dropping_indexed_column_drops_index_first(self) -> None:
        target = BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", "").replace(
            ",\n    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE", ""
        )
        result = plan(BASE, target)
        self.assertEqual(
            [(s.kind, s.name) for s in result.steps],
            [
                ("drop_constraint", "posts_user_id_fkey"),
                ("drop_index", "posts_user_idx"),
                ("drop_column", "user_id"),
            ],
        )
        self.assertEqual(
            [s.risk for s in result.steps], [SAFE, SAFE, DESTRUCTIVE]
        )

    def test_table_drop_removes_inbound_foreign_keys_first(self) -> None:
        target = "CREATE TABLE posts (id BIGINT PRIMARY KEY, title VARCHAR(200));"
        result = plan(BASE, target)
        self.assertEqual(
            [(s.kind, s.name) for s in result.steps],
            [
                ("drop_constraint", "posts_user_id_fkey"),
                ("drop_index", "posts_user_idx"),
                ("drop_column", "user_id"),
                ("drop_table", "users"),
            ],
        )
        self.assertEqual(result.steps[-1].forward_sql, ("DROP TABLE users;",))
        self.assertIsNone(result.steps[-1].rollback_sql)

    def test_dropping_related_tables_drops_their_foreign_keys(self) -> None:
        result = plan(BASE, "CREATE TABLE other (id INT);")
        self.assertEqual(
            [(s.kind, s.name) for s in result.steps],
            [
                ("drop_constraint", "posts_user_id_fkey"),
                ("add_table", "other"),
                ("drop_table", "posts"),
                ("drop_table", "users"),
            ],
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        result = plan(BASE, BASE.replace("title VARCHAR(200)", "title VARCHAR(20)"))
        step = result.steps[0]
        self.assertEqual((step.kind, step.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(step.forward_sql, ("ALTER TABLE posts ALTER COLUMN title TYPE VARCHAR(20);",))
        self.assertIsNone(step.rollback_sql)

    def test_incompatible_type_change_is_destructive(self) -> None:
        result = plan(BASE, BASE.replace("nickname TEXT", "nickname INT"))
        self.assertEqual(result.steps[0].risk, DESTRUCTIVE)


class TestTypeAndColumnChanges(unittest.TestCase):
    def test_widening_type_changes_are_reversible_lock_warnings(self) -> None:
        for old, new in (
            ("INTEGER", "BIGINT"),
            ("SMALLINT", "INTEGER"),
            ("VARCHAR(10)", "VARCHAR(20)"),
            ("VARCHAR(10)", "TEXT"),
            ("VARCHAR(10)", "VARCHAR"),
            ("NUMERIC(5,2)", "NUMERIC(8,3)"),
            ("REAL", "DOUBLE PRECISION"),
        ):
            with self.subTest(old=old, new=new):
                result = plan(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                step = result.steps[0]
                self.assertEqual((step.kind, step.risk), ("alter_column_type", LOCK_WARNING))
                self.assertEqual(step.rollback_sql, (f"ALTER TABLE t ALTER COLUMN c TYPE {old};",))

    def test_non_widening_numeric_change_is_destructive(self) -> None:
        for old, new in (("BIGINT", "INT"), ("NUMERIC(8,3)", "NUMERIC(8,2)"), ("VARCHAR", "VARCHAR(5)")):
            with self.subTest(old=old, new=new):
                result = plan(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual(result.steps[0].risk, DESTRUCTIVE)

    def test_nullability_and_default_changes(self) -> None:
        result = plan(
            "CREATE TABLE t (a INT, b INT NOT NULL, c INT DEFAULT 1);",
            "CREATE TABLE t (a INT NOT NULL, b INT, c INT DEFAULT 2);",
        )
        by_name = {s.name: s for s in result.steps}
        self.assertEqual(by_name["a"].risk, LOCK_WARNING)
        self.assertEqual(by_name["a"].forward_sql, ("ALTER TABLE t ALTER COLUMN a SET NOT NULL;",))
        self.assertEqual(by_name["a"].rollback_sql, ("ALTER TABLE t ALTER COLUMN a DROP NOT NULL;",))
        self.assertEqual(by_name["b"].risk, SAFE)
        self.assertEqual(by_name["b"].forward_sql, ("ALTER TABLE t ALTER COLUMN b DROP NOT NULL;",))
        self.assertEqual(by_name["c"].risk, SAFE)
        self.assertEqual(by_name["c"].forward_sql, ("ALTER TABLE t ALTER COLUMN c SET DEFAULT 2;",))
        self.assertEqual(by_name["c"].rollback_sql, ("ALTER TABLE t ALTER COLUMN c SET DEFAULT 1;",))

    def test_removed_default_rolls_back_to_old_default(self) -> None:
        result = plan("CREATE TABLE t (c INT DEFAULT 1);", "CREATE TABLE t (c INT);")
        self.assertEqual(result.forward_sql, ("ALTER TABLE t ALTER COLUMN c DROP DEFAULT;",))
        self.assertEqual(result.rollback_sql, ("ALTER TABLE t ALTER COLUMN c SET DEFAULT 1;",))

    def test_column_rename_is_drop_plus_add(self) -> None:
        result = plan(BASE, BASE.replace("nickname TEXT", "handle TEXT"))
        self.assertEqual(kinds(result), ["add_column", "drop_column"])
        self.assertEqual(result.max_risk, DESTRUCTIVE)


class TestIndexChanges(unittest.TestCase):
    def test_add_index_is_lock_warning_with_drop_rollback(self) -> None:
        result = plan(BASE, BASE + "CREATE UNIQUE INDEX posts_title_idx ON posts (title);")
        step = result.steps[0]
        self.assertEqual((step.kind, step.risk), ("add_index", LOCK_WARNING))
        self.assertEqual(step.forward_sql, ("CREATE UNIQUE INDEX posts_title_idx ON posts (title);",))
        self.assertEqual(step.rollback_sql, ("DROP INDEX posts_title_idx;",))

    def test_drop_index_is_safe_and_recreated_on_rollback(self) -> None:
        result = plan(BASE, BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", ""))
        step = result.steps[0]
        self.assertEqual((step.kind, step.risk), ("drop_index", SAFE))
        self.assertEqual(step.rollback_sql, ("CREATE INDEX posts_user_idx ON posts (user_id);",))

    def test_changed_index_definition_is_rebuilt(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);",
            "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);",
        )
        result = plan(BASE, target)
        self.assertEqual(kinds(result), ["rebuild_index"])
        step = result.steps[0]
        self.assertEqual(step.risk, LOCK_WARNING)
        self.assertEqual(
            step.forward_sql,
            (
                "DROP INDEX posts_user_idx;",
                "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);",
            ),
        )
        self.assertEqual(
            step.rollback_sql,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )

    def test_rebuild_runs_after_columns_it_needs_are_added(self) -> None:
        target = BASE.replace("title VARCHAR(200)", "title VARCHAR(200), slug TEXT").replace(
            "posts (user_id);", "posts (user_id, slug);"
        )
        result = plan(BASE, target)
        self.assertEqual(kinds(result), ["add_column", "rebuild_index"])

    def test_dropped_table_indexes_are_not_dropped_separately(self) -> None:
        result = plan(BASE, "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, nickname TEXT);")
        self.assertNotIn("drop_index", kinds(result))


class TestConstraintChanges(unittest.TestCase):
    def test_changed_constraint_is_dropped_then_added(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE RESTRICT")
        result = plan(BASE, target)
        self.assertEqual(kinds(result), ["drop_constraint", "add_constraint"])
        self.assertEqual([s.risk for s in result.steps], [SAFE, LOCK_WARNING])
        self.assertTrue(result.forward_sql[1].endswith("ON DELETE RESTRICT;"))
        self.assertTrue(result.rollback_sql[1].endswith("ON DELETE CASCADE;"))

    def test_new_unique_key_added_before_foreign_key_using_it(self) -> None:
        base = "CREATE TABLE a (id INT, code TEXT); CREATE TABLE b (code TEXT);"
        target = (
            "CREATE TABLE a (id INT, code TEXT UNIQUE);"
            "CREATE TABLE b (code TEXT REFERENCES a (code));"
        )
        result = plan(base, target)
        self.assertEqual(
            [s.name for s in result.steps], ["a_code_key", "b_code_fkey"]
        )


class TestRollbackAndDeterminism(unittest.TestCase):
    TARGET = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT").replace(
        "id INT PRIMARY KEY", "id BIGINT PRIMARY KEY"
    ).replace("user_id INT", "user_id BIGINT") + "CREATE INDEX users_bio_idx ON users (bio);"

    def test_rollback_reverses_forward_steps(self) -> None:
        result = plan(BASE, self.TARGET)
        self.assertTrue(result.is_reversible)
        self.assertEqual(result.max_risk, LOCK_WARNING)
        expected = tuple(
            sql for step in reversed(result.steps) for sql in step.rollback_sql
        )
        self.assertEqual(result.rollback_sql, expected)
        round_trip = plan(self.TARGET, BASE)
        self.assertEqual(
            [s.kind for s in round_trip.steps],
            ["drop_index", "alter_column_type", "alter_column_type", "drop_column"],
        )

    def test_steps_are_numbered_and_follow_phase_order(self) -> None:
        result = plan(BASE, self.TARGET)
        self.assertEqual([s.order for s in result.steps], list(range(1, len(result.steps) + 1)))
        phases = [CHANGE_KINDS.index(s.kind) for s in result.steps]
        self.assertEqual(phases, sorted(phases))
        self.assertTrue(all(s.risk in RISK_LEVELS for s in result.steps))
        self.assertTrue(all(s.reason for s in result.steps))

    def test_statement_order_does_not_affect_plan(self) -> None:
        statements = [s for s in self.TARGET.split(";") if s.strip()]
        expected = plan(BASE, self.TARGET)
        rng = random.Random(23)
        for _ in range(5):
            rng.shuffle(statements)
            self.assertEqual(plan(BASE, ";".join(statements)), expected)

    def test_diff_accepts_parsed_schemas(self) -> None:
        changes = diff_schemas(parse_schema(BASE), parse_schema(self.TARGET))
        self.assertEqual(
            [(c.kind, c.table, c.name) for c in changes],
            [
                ("add_column", "users", "bio"),
                ("alter_column_type", "posts", "user_id"),
                ("alter_column_type", "users", "id"),
                ("add_index", "users", "users_bio_idx"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
