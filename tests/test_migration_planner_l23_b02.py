import unittest

from repo_ready.migration_planner_l23_b02 import (
    ADD_COLUMN,
    ADD_CONSTRAINT,
    ALTER_COLUMN_DEFAULT,
    ALTER_COLUMN_NULLABILITY,
    ALTER_COLUMN_TYPE,
    CREATE_INDEX,
    CREATE_TABLE,
    DESTRUCTIVE,
    DROP_COLUMN,
    DROP_CONSTRAINT,
    DROP_INDEX,
    DROP_TABLE,
    LOCK_WARNING,
    OPERATION_KINDS,
    REBUILD_INDEX,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    DUPLICATE_COLUMN,
    DUPLICATE_CONSTRAINT,
    DUPLICATE_INDEX,
    DUPLICATE_TABLE,
    FOREIGN_KEY,
    INVALID_FOREIGN_KEY,
    MULTIPLE_PRIMARY_KEYS,
    PARSE_ERROR,
    PRIMARY_KEY,
    UNIQUE,
    UNKNOWN_COLUMN,
    UNKNOWN_TABLE,
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_schema,
)

BASE = """
-- application schema
CREATE TABLE users (
    id INT PRIMARY KEY,
    email varchar(100) NOT NULL UNIQUE,
    nickname TEXT DEFAULT 'anon'
);
CREATE TABLE posts (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users (id) ON DELETE CASCADE,
    body TEXT
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str | None]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


def only(plan: MigrationPlan, kind: str):
    matches = [op for op in plan.operations if op.kind == kind]
    assert len(matches) == 1, matches
    return matches[0]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual([t.name for t in schema.tables], ["posts", "users"])
        users = schema.table("users")
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("nickname", "TEXT", default="'anon'"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_email_key", UNIQUE, ("email",)),
                Constraint("users_pkey", PRIMARY_KEY, ("id",)),
            ),
        )
        fk = schema.table("posts").constraints[1]
        self.assertEqual(fk.kind, FOREIGN_KEY)
        self.assertEqual((fk.name, fk.ref_table, fk.ref_columns), ("posts_user_id_fkey", "users", ("id",)))
        self.assertEqual(fk.on_delete, "CASCADE")
        self.assertEqual(schema.indexes, (Index("posts_user_idx", "posts", ("user_id",)),))

    def test_normalizes_identifiers_types_and_expressions(self) -> None:
        schema = parse_schema(
            'CREATE TABLE IF NOT EXISTS "Orders" ([Id] int4 NOT NULL, `Total` decimal( 10 , 2 ) '
            "DEFAULT 0, placed timestamp default now(), CONSTRAINT positive CHECK (total > 0), "
            "CHECK (id > 0)); create unique index on orders (total)"
        )
        orders = schema.table("orders")
        self.assertEqual([c.name for c in orders.columns], ["id", "total", "placed"])
        self.assertEqual([c.data_type for c in orders.columns], ["INTEGER", "NUMERIC(10,2)", "TIMESTAMP"])
        self.assertEqual(orders.column("placed").default, "NOW()")
        checks = {c.name: c.expression for c in orders.constraints if c.kind == CHECK}
        self.assertEqual(checks, {"orders_check2": "ID > 0", "positive": "TOTAL > 0"})
        self.assertEqual(schema.indexes, (Index("orders_total_idx", "orders", ("total",), unique=True),))

    def test_type_aliases(self) -> None:
        self.assertEqual(normalize_type("character  varying(20)"), "VARCHAR(20)")
        self.assertEqual(normalize_type("float8"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("timestamp(3) with time zone"), "TIMESTAMP(3) WITH TIME ZONE")

    def test_rendered_ddl_round_trips(self) -> None:
        schema = parse_schema(BASE)
        ddl = "\n".join([t.create_sql() for t in schema.tables] + [i.create_sql() for i in schema.indexes])
        self.assertEqual(parse_schema(ddl), schema)

    def test_spelling_differences_produce_no_operations(self) -> None:
        respelled = BASE.upper().replace("'ANON'", "'anon'")
        self.assertEqual(diff_schemas(BASE, respelled), ())


class TestValidation(unittest.TestCase):
    def assertCode(self, code: str, ddl: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assertCode(DUPLICATE_TABLE, "CREATE TABLE a (id INT); CREATE TABLE A (x INT);")

    def test_duplicate_column(self) -> None:
        self.assertCode(DUPLICATE_COLUMN, 'CREATE TABLE a (id INT, "ID" TEXT);')

    def test_duplicate_index_and_constraint(self) -> None:
        self.assertCode(DUPLICATE_INDEX, "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);")
        self.assertCode(DUPLICATE_CONSTRAINT, "CREATE TABLE a (id INT UNIQUE, UNIQUE (id));")
        self.assertCode(MULTIPLE_PRIMARY_KEYS, "CREATE TABLE a (id INT PRIMARY KEY, x INT, CONSTRAINT k PRIMARY KEY (x));")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assertCode(INVALID_FOREIGN_KEY, "CREATE TABLE a (id INT, b_id INT REFERENCES b (id));")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assertCode(INVALID_FOREIGN_KEY, "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b (uuid));")

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assertCode(
            INVALID_FOREIGN_KEY,
            "CREATE TABLE b (id INT, k INT); CREATE TABLE a (x INT, FOREIGN KEY (x) REFERENCES b (id, k));",
        )

    def test_unknown_index_and_constraint_targets(self) -> None:
        self.assertCode(UNKNOWN_TABLE, "CREATE INDEX i ON missing (id);")
        self.assertCode(UNKNOWN_COLUMN, "CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);")
        self.assertCode(UNKNOWN_COLUMN, "CREATE TABLE a (id INT, PRIMARY KEY (nope));")

    def test_malformed_ddl_raises_parse_error(self) -> None:
        for ddl in ("CREATE TABLE a (id);", "DROP TABLE a;", "CREATE TABLE a (id INT", "/* open", "CREATE TABLE a (id INT) x;"):
            with self.subTest(ddl=ddl), self.assertRaises(DDLParseError) as caught:
                parse_schema(ddl)
            self.assertEqual(caught.exception.code, PARSE_ERROR)

    def test_planner_fails_closed_on_invalid_inputs(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, BASE + "CREATE TABLE users (id INT);")
        self.assertEqual(caught.exception.code, DUPLICATE_TABLE)
        duplicated = Schema((Table("a", (Column("id", "INT"), Column("id", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(duplicated, BASE)
        self.assertEqual(caught.exception.code, DUPLICATE_COLUMN)


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_column_index_and_foreign_key(self) -> None:
        target = BASE.replace("body TEXT", "body TEXT, title TEXT, views INT NOT NULL DEFAULT 0") + """
            CREATE TABLE tags (id INT PRIMARY KEY, post_id INT REFERENCES posts (id));
            CREATE INDEX tags_post_idx ON tags (post_id);
            CREATE INDEX posts_title_idx ON posts (title);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                (CREATE_TABLE, "tags", None),
                (ADD_COLUMN, "posts", "title"),
                (ADD_COLUMN, "posts", "views"),
                (ADD_CONSTRAINT, "tags", "tags_post_id_fkey"),
                (CREATE_INDEX, "posts", "posts_title_idx"),
                (CREATE_INDEX, "tags", "tags_post_idx"),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (id INTEGER NOT NULL, post_id INTEGER, CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "ALTER TABLE posts ADD COLUMN title TEXT;",
                "ALTER TABLE posts ADD COLUMN views INTEGER NOT NULL DEFAULT 0;",
                "ALTER TABLE tags ADD CONSTRAINT tags_post_id_fkey FOREIGN KEY (post_id) REFERENCES posts (id);",
                "CREATE INDEX posts_title_idx ON posts (title);",
                "CREATE INDEX tags_post_idx ON tags (post_id);",
            ),
        )
        risks = {(op.kind, op.name): op.risk for op in plan.operations}
        self.assertEqual(risks[(CREATE_TABLE, None)], SAFE)
        self.assertEqual(risks[(ADD_CONSTRAINT, "tags_post_id_fkey")], SAFE)
        self.assertEqual(risks[(CREATE_INDEX, "tags_post_idx")], SAFE)
        self.assertEqual(risks[(CREATE_INDEX, "posts_title_idx")], LOCK_WARNING)
        self.assertEqual(plan.risk, LOCK_WARNING)
        self.assertTrue(plan.reversible)

    def test_not_null_column_without_default_is_a_lock_warning(self) -> None:
        plan = plan_migration(BASE, BASE.replace("body TEXT", "body TEXT, slug TEXT NOT NULL"))
        self.assertEqual(only(plan, ADD_COLUMN).risk, LOCK_WARNING)

    def test_constraint_on_existing_table_is_a_lock_warning(self) -> None:
        plan = plan_migration(BASE, BASE.replace("body TEXT", "body TEXT CHECK (body <> '')"))
        op = only(plan, ADD_CONSTRAINT)
        self.assertEqual((op.name, op.risk), ("posts_body_check", LOCK_WARNING))
        self.assertEqual(op.forward, ("ALTER TABLE posts ADD CONSTRAINT posts_body_check CHECK (BODY <> '');",))

    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual((plan.risk, plan.rollback_sql), (SAFE, ()))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    nickname TEXT DEFAULT 'anon'", ""))
        op = only(plan, DROP_COLUMN)
        self.assertEqual((op.table, op.name, op.risk), ("users", "nickname", DESTRUCTIVE))
        self.assertEqual(op.forward, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.irreversible, (op,))

    def test_dropping_a_column_drops_its_index_and_constraints_first(self) -> None:
        target = """
            CREATE TABLE users (id INT PRIMARY KEY, email varchar(100) NOT NULL UNIQUE, nickname TEXT DEFAULT 'anon');
            CREATE TABLE posts (id INTEGER PRIMARY KEY, body TEXT);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                (DROP_INDEX, "posts", "posts_user_idx"),
                (DROP_CONSTRAINT, "posts", "posts_user_id_fkey"),
                (DROP_COLUMN, "posts", "user_id"),
            ],
        )

    def test_table_drop_removes_foreign_keys_before_tables(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE accounts (id INT);")
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;",
                "CREATE TABLE accounts (id INTEGER);",
                "DROP TABLE posts;",
                "DROP TABLE users;",
            ),
        )
        self.assertEqual({op.risk for op in plan.operations if op.kind == DROP_TABLE}, {DESTRUCTIVE})
        self.assertNotIn(DROP_INDEX, [op.kind for op in plan.operations])

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE, BASE.replace("varchar(100)", "varchar(20)"))
        op = only(plan, ALTER_COLUMN_TYPE)
        self.assertEqual(op.forward, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(20);",))
        self.assertEqual((op.risk, op.rollback), (DESTRUCTIVE, None))

    def test_widening_type_change_is_reversible_lock_warning(self) -> None:
        plan = plan_migration(BASE, BASE.replace("varchar(100)", "text"))
        op = only(plan, ALTER_COLUMN_TYPE)
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))

    def test_is_widening(self) -> None:
        self.assertTrue(is_widening("INTEGER", "BIGINT"))
        self.assertFalse(is_widening("BIGINT", "SMALLINT"))
        self.assertTrue(is_widening("VARCHAR(10)", "VARCHAR"))
        self.assertFalse(is_widening("VARCHAR", "VARCHAR(10)"))
        self.assertTrue(is_widening("NUMERIC(10,2)", "NUMERIC(12,3)"))
        self.assertFalse(is_widening("NUMERIC(10,2)", "NUMERIC(10,4)"))
        self.assertTrue(is_widening("REAL", "DOUBLE PRECISION"))
        self.assertFalse(is_widening("TEXT", "INTEGER"))


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_definition_is_rebuilt(self) -> None:
        target = BASE.replace("ON posts (user_id)", "ON posts (user_id, id)")
        plan = plan_migration(BASE, target)
        op = only(plan, REBUILD_INDEX)
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id, id);"),
        )
        self.assertEqual(
            op.rollback,
            ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )

    def test_uniqueness_change_triggers_rebuild(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX", "CREATE UNIQUE INDEX"))
        self.assertEqual(kinds(plan), [(REBUILD_INDEX, "posts", "posts_user_idx")])
        self.assertIn("CREATE UNIQUE INDEX posts_user_idx ON posts (user_id);", plan.forward_sql)

    def test_rebuild_on_new_column_runs_after_column_is_added(self) -> None:
        target = BASE.replace("body TEXT", "body TEXT, lang TEXT").replace("(user_id);", "(lang);")
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], [ADD_COLUMN, REBUILD_INDEX])

    def test_dropped_index_is_lock_warning_with_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", ""))
        op = only(plan, DROP_INDEX)
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback, ("CREATE INDEX posts_user_idx ON posts (user_id);",))


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_forward_steps(self) -> None:
        target = (
            BASE.replace("varchar(100)", "varchar(200)")
            .replace("DEFAULT 'anon'", "DEFAULT 'guest' NOT NULL")
            .replace("ON posts (user_id)", "ON posts (body)")
            + "CREATE TABLE tags (id INT PRIMARY KEY, post_id INT REFERENCES posts (id));"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                (CREATE_TABLE, "tags", None),
                (ALTER_COLUMN_TYPE, "users", "email"),
                (ALTER_COLUMN_NULLABILITY, "users", "nickname"),
                (ALTER_COLUMN_DEFAULT, "users", "nickname"),
                (REBUILD_INDEX, "posts", "posts_user_idx"),
                (ADD_CONSTRAINT, "tags", "tags_post_id_fkey"),
            ],
        )
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_post_id_fkey;",
                "DROP INDEX posts_user_idx;",
                "CREATE INDEX posts_user_idx ON posts (user_id);",
                "ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "DROP TABLE tags;",
            ),
        )
        self.assertEqual(only(plan, ALTER_COLUMN_NULLABILITY).risk, LOCK_WARNING)
        self.assertEqual(only(plan, ALTER_COLUMN_DEFAULT).risk, SAFE)

    def test_rollback_restores_base_schema(self) -> None:
        target = BASE.replace("body TEXT", "body TEXT NOT NULL, lang TEXT UNIQUE") + "CREATE INDEX lang_idx ON posts (lang);"
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.reversible)
        reverse = plan_migration(target, BASE)
        self.assertEqual(
            [sql for sql in plan.rollback_sql if "DROP COLUMN" not in sql],
            [sql for sql in reverse.forward_sql if "DROP COLUMN" not in sql],
        )

    def test_dropping_default_rolls_back_to_previous_default(self) -> None:
        plan = plan_migration(BASE, BASE.replace(" DEFAULT 'anon'", ""))
        op = only(plan, ALTER_COLUMN_DEFAULT)
        self.assertEqual(op.forward, ("ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",))
        self.assertEqual(op.rollback, ("ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",))


class TestDeterminismAndClassification(unittest.TestCase):
    TARGET = """
        CREATE TABLE zeta (id INT PRIMARY KEY);
        CREATE TABLE alpha (id INT PRIMARY KEY, zeta_id INT REFERENCES zeta (id));
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT NOT NULL);
        CREATE INDEX alpha_zeta_idx ON alpha (zeta_id);
    """

    def test_plan_is_identical_regardless_of_statement_order(self) -> None:
        statements = [s for s in self.TARGET.split(";") if s.strip()]
        shuffled = ";".join(reversed(statements))
        self.assertEqual(plan_migration(BASE, self.TARGET), plan_migration(BASE, shuffled))
        self.assertEqual(plan_migration(BASE, self.TARGET), plan_migration(parse_schema(BASE), parse_schema(self.TARGET)))

    def test_every_operation_is_classified(self) -> None:
        plan = plan_migration(BASE, self.TARGET)
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.kind, OPERATION_KINDS)
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward)
            self.assertTrue(op.reason)
            self.assertEqual(op.reversible, op.rollback is not None)
        order = [OPERATION_KINDS.index(op.kind) for op in plan.operations]
        self.assertEqual(order, sorted(order))


if __name__ == "__main__":
    unittest.main()
