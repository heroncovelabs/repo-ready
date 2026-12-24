import json
import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    classifyTypeChange,
    diffSchemas,
    planMigration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    DdlParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    buildSchema,
    normalizeType,
    parseDdl,
    renderCreateIndex,
    renderCreateTable,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    legacy_flag BOOLEAN DEFAULT false
);
CREATE INDEX users_email_idx ON users (email);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str | None]]:
    return [(op.kind, op.table, op.subject) for op in plan.operations]


def op_for(plan: MigrationPlan, kind: str, subject: str | None = None):
    matches = [op for op in plan.operations if op.kind == kind and (subject is None or op.subject == subject)]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} {subject}, got {matches}")
    return matches[0]


class TestParser(unittest.TestCase):
    def test_columns_types_and_inline_constraints_are_normalized(self) -> None:
        schema = parseDdl(
            """
            -- users table
            CREATE TABLE IF NOT EXISTS Users (
                Id int4 PRIMARY KEY,
                email character varying ( 255 ) NOT NULL UNIQUE,
                created timestamp with time zone DEFAULT NOW(),
                score decimal(10, 2) DEFAULT 0 CHECK (score >= 0) /* inline check */
            );
            """
        )
        users = schema.table("users")
        self.assertIsNotNone(users)
        self.assertEqual(users.column_names, ("id", "email", "created", "score"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(255)", nullable=False))
        self.assertEqual(users.column("created").data_type, "TIMESTAMPTZ")
        self.assertEqual(users.column("created").default, "now()")
        self.assertEqual(users.column("score").data_type, "NUMERIC(10,2)")
        by_kind = {c.kind: c for c in users.constraints}
        self.assertEqual(by_kind[PRIMARY_KEY], Constraint("users_pkey", PRIMARY_KEY, ("id",)))
        self.assertEqual(by_kind[UNIQUE].name, "users_email_key")
        self.assertEqual(by_kind[CHECK].expression, "score >= 0")
        self.assertTrue(by_kind[CHECK].name.startswith("users_check_"))

    def test_inline_and_table_level_spellings_compare_equal(self) -> None:
        inline = parseDdl(
            "CREATE TABLE a (id INT PRIMARY KEY);"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a ON DELETE CASCADE);"
        )
        table_level = parseDdl(
            "CREATE TABLE b (id integer NOT NULL, a_id integer, PRIMARY KEY (id),"
            " FOREIGN KEY (a_id) REFERENCES a (id) ON DELETE CASCADE);"
            "CREATE TABLE a (id integer, CONSTRAINT a_pkey PRIMARY KEY (id));"
        )
        self.assertEqual(inline, table_level)
        self.assertTrue(diffSchemas(inline, table_level).is_empty)
        self.assertEqual(planMigration(inline, table_level).operations, ())

    def test_foreign_key_without_columns_resolves_to_primary_key(self) -> None:
        schema = parseDdl("CREATE TABLE a (x INT, PRIMARY KEY (x)); CREATE TABLE b (y INT REFERENCES a);")
        fk = schema.table("b").foreign_keys[0]
        self.assertEqual((fk.name, fk.ref_table, fk.ref_columns), ("b_y_fkey", "a", ("x",)))

    def test_alter_table_add_constraint_and_indexes(self) -> None:
        schema = parseDdl(
            """
            CREATE TABLE a (id INT PRIMARY KEY, b_id INT);
            CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
            ALTER TABLE a ADD CONSTRAINT a_b_fk FOREIGN KEY (b_id) REFERENCES b (id);
            CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS b_a_idx ON b USING btree (a_id DESC) WHERE a_id > 0;
            CREATE INDEX a_lower_idx ON a (lower(b_id::text));
            """
        )
        self.assertEqual(schema.table("a").constraint("a_b_fk").ref_table, "b")
        index = schema.index("b_a_idx")
        self.assertEqual(index, Index("b_a_idx", "b", ("a_id DESC",), unique=True, method="btree", where="a_id > 0"))
        self.assertEqual(index.columns, ("a_id",))
        self.assertEqual(schema.index("a_lower_idx").elements, ("lower(b_id::text)",))
        self.assertEqual(schema.index("a_lower_idx").columns, ())

    def test_quoted_identifiers_keep_case_and_render_quoted(self) -> None:
        schema = parseDdl('CREATE TABLE "Order" ("Id" INT PRIMARY KEY, "user" TEXT);')
        table = schema.table("Order")
        self.assertEqual(table.column_names, ("Id", "user"))
        self.assertEqual(
            renderCreateTable(table),
            'CREATE TABLE "Order" ("Id" INTEGER NOT NULL, "user" TEXT, CONSTRAINT "Order_pkey" PRIMARY KEY ("Id"));',
        )

    def test_render_round_trips(self) -> None:
        schema = parseDdl(BASE)
        rendered = "\n".join(
            [renderCreateTable(t) for t in schema.tables] + [renderCreateIndex(i) for i in schema.indexes]
        )
        self.assertEqual(parseDdl(rendered), schema)

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalizeType("int"), "INTEGER")
        self.assertEqual(normalizeType("bool"), "BOOLEAN")
        self.assertEqual(normalizeType("double precision"), "DOUBLE PRECISION")
        self.assertEqual(normalizeType("timestamp(3) with time zone"), "TIMESTAMPTZ(3)")
        self.assertEqual(normalizeType("Decimal( 12 ,4 )"), "NUMERIC(12,4)")

    def test_unsupported_ddl_fails_closed(self) -> None:
        for sql in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INT AUTO_INCREMENT);",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT, 'x');",
            "CREATE TABLE t (name TEXT DEFAULT 'oops);",
            "CREATE INDEX ON t (id);",
            "CREATE TABLE t (id INT) junk;",
        ):
            with self.subTest(sql=sql), self.assertRaises(DdlParseError):
                parseDdl(sql)

    def test_parse_requires_text(self) -> None:
        with self.assertRaises(TypeError):
            parseDdl(None)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def assertCode(self, code: str, sql: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as caught:
            parseDdl(sql)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, ValueError)
        return caught.exception

    def test_duplicate_table(self) -> None:
        error = self.assertCode("duplicate_table", "CREATE TABLE t (id INT); CREATE TABLE T (x INT);")
        self.assertEqual(error.table, "t")

    def test_duplicate_column(self) -> None:
        error = self.assertCode("duplicate_column", "CREATE TABLE t (id INT, ID TEXT);")
        self.assertEqual((error.table, error.subject), ("t", "id"))

    def test_duplicate_index_and_constraint(self) -> None:
        self.assertCode(
            "duplicate_index",
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);",
        )
        self.assertCode(
            "duplicate_constraint",
            "CREATE TABLE t (id INT, CONSTRAINT c UNIQUE (id), CONSTRAINT c CHECK (id > 0));",
        )
        self.assertCode("multiple_primary_keys", "CREATE TABLE t (id INT PRIMARY KEY, x INT, PRIMARY KEY (x));")

    def test_invalid_foreign_key_targets(self) -> None:
        self.assertCode("invalid_foreign_key_table", "CREATE TABLE t (id INT, u INT REFERENCES missing (id));")
        self.assertCode(
            "invalid_foreign_key_column",
            "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (u INT REFERENCES u (nope));",
        )
        self.assertCode(
            "invalid_foreign_key_column",
            "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (x INT, FOREIGN KEY (nope) REFERENCES u (id));",
        )
        self.assertCode(
            "invalid_foreign_key_arity",
            "CREATE TABLE u (a INT, b INT, PRIMARY KEY (a, b)); CREATE TABLE t (x INT, FOREIGN KEY (x) REFERENCES u (a, b));",
        )
        self.assertCode(
            "invalid_foreign_key_target",
            "CREATE TABLE u (id INT, name TEXT); CREATE TABLE t (u TEXT REFERENCES u (name));",
        )
        self.assertCode("invalid_foreign_key_target", "CREATE TABLE u (id INT); CREATE TABLE t (u INT REFERENCES u);")

    def test_unique_index_is_a_valid_foreign_key_target(self) -> None:
        schema = parseDdl(
            "CREATE TABLE u (id INT, code TEXT); CREATE UNIQUE INDEX u_code ON u (code);"
            "CREATE TABLE t (c TEXT REFERENCES u (code));"
        )
        self.assertEqual(schema.table("t").foreign_keys[0].ref_columns, ("code",))

    def test_index_and_constraint_references(self) -> None:
        self.assertCode("unknown_index_table", "CREATE INDEX i ON nowhere (id);")
        self.assertCode("unknown_index_column", "CREATE TABLE t (id INT); CREATE INDEX i ON t (nope);")
        self.assertCode("unknown_constraint_column", "CREATE TABLE t (id INT, UNIQUE (nope));")

    def test_programmatic_schemas_are_validated(self) -> None:
        duplicate = Schema(tables=(Table("t", (Column("a", "INT"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as caught:
            planMigration(duplicate, "CREATE TABLE t (a INT);")
        self.assertEqual(caught.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError) as caught:
            buildSchema([Table("t", (Column("a", "INT"),)), Table("t", (Column("b", "INT"),))])
        self.assertEqual(caught.exception.code, "duplicate_table")
        bad_fk = Table(
            "t", (Column("a", "INT"),), (Constraint("t_fk", FOREIGN_KEY, ("a",), "ghost", ("id",)),)
        )
        with self.assertRaises(SchemaValidationError) as caught:
            diffSchemas(Schema(), Schema(tables=(bad_fk,)))
        self.assertEqual(caught.exception.code, "invalid_foreign_key_table")

    def test_invalid_target_blocks_plan(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            planMigration(BASE, "CREATE TABLE users (id INT PRIMARY KEY); CREATE TABLE users (id INT);")
        self.assertEqual(caught.exception.code, "duplicate_table")
        with self.assertRaises(TypeError):
            planMigration(BASE, 42)  # type: ignore[arg-type]


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_and_nullable_column_are_safe(self) -> None:
        target = BASE + """
            CREATE TABLE posts (id INT PRIMARY KEY, author_id INT NOT NULL REFERENCES users (id), body TEXT);
            CREATE INDEX posts_author_idx ON posts (author_id);
        """
        target = target.replace("legacy_flag BOOLEAN DEFAULT false", "legacy_flag BOOLEAN DEFAULT false, bio TEXT")
        plan = planMigration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "posts", None),
                ("add_column", "users", "bio"),
                ("create_index", "posts", "posts_author_idx"),
                ("add_foreign_key", "posts", "posts_author_id_fkey"),
            ],
        )
        self.assertEqual({op.risk for op in plan.operations}, {SAFE})
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.fully_reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE posts (id INTEGER NOT NULL, author_id INTEGER NOT NULL, body TEXT,"
                " CONSTRAINT posts_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "CREATE INDEX posts_author_idx ON posts (author_id);",
                "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual([op.order for op in plan.operations], [1, 2, 3, 4])

    def test_not_null_column_without_default_warns(self) -> None:
        target = BASE.replace("legacy_flag BOOLEAN DEFAULT false", "legacy_flag BOOLEAN DEFAULT false, tier INT NOT NULL")
        op = op_for(planMigration(BASE, target), "add_column", "tier")
        self.assertEqual(op.risk, LOCK_WARNING)
        defaulted = BASE.replace("DEFAULT false", "DEFAULT false, tier INT NOT NULL DEFAULT 1")
        op = op_for(planMigration(BASE, defaulted), "add_column", "tier")
        self.assertEqual(op.risk, SAFE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD COLUMN tier INTEGER DEFAULT 1 NOT NULL;",))

    def test_index_on_existing_table_warns(self) -> None:
        plan = planMigration(BASE, BASE + "CREATE UNIQUE INDEX users_flag_idx ON users (legacy_flag);")
        op = op_for(plan, "create_index", "users_flag_idx")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("DROP INDEX users_flag_idx;",))

    def test_new_constraint_on_existing_table_warns(self) -> None:
        target = BASE.replace("NOT NULL,", "NOT NULL UNIQUE,")
        op = op_for(planMigration(BASE, target), "add_constraint", "users_email_key")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP CONSTRAINT users_email_key;",))

    def test_mutually_referencing_new_tables(self) -> None:
        target = """
            CREATE TABLE a (id INT PRIMARY KEY, b_id INT);
            CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
            ALTER TABLE a ADD FOREIGN KEY (b_id) REFERENCES b (id);
        """
        plan = planMigration("", target)
        self.assertEqual(
            [op.kind for op in plan.operations], ["create_table", "create_table", "add_foreign_key", "add_foreign_key"]
        )
        self.assertNotIn("REFERENCES", " ".join(plan.forward_sql[:2]))


class TestDestructiveChanges(unittest.TestCase):
    def test_dropping_a_column_is_destructive_without_rollback(self) -> None:
        target = BASE.replace(",\n    legacy_flag BOOLEAN DEFAULT false", "")
        plan = planMigration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_column", "users", "legacy_flag")])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy_flag;",))
        self.assertFalse(op.reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertFalse(plan.fully_reversible)
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_dropping_an_indexed_column_drops_the_index_first(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, legacy_flag BOOLEAN DEFAULT false);"
        plan = planMigration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_index", "users", "users_email_idx"), ("drop_column", "users", "email")])
        self.assertEqual(plan.operations[0].rollback_sql, ())

    def test_dropping_tables_orders_referencing_tables_first(self) -> None:
        base = BASE + """
            CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users (id));
            CREATE TABLE comments (id INT PRIMARY KEY, post_id INT REFERENCES posts (id));
        """
        plan = planMigration(base, "")
        self.assertEqual(kinds(plan), [("drop_table", "comments", None), ("drop_table", "posts", None), ("drop_table", "users", None)])
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations))
        self.assertEqual(plan.rollback_sql, ())

    def test_dropping_cyclic_tables_breaks_the_cycle(self) -> None:
        base = """
            CREATE TABLE a (id INT PRIMARY KEY, b_id INT);
            CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
            ALTER TABLE a ADD CONSTRAINT a_b_fk FOREIGN KEY (b_id) REFERENCES b (id);
        """
        plan = planMigration(base, "")
        self.assertEqual(
            kinds(plan),
            [("drop_foreign_key", "a", "a_b_fk"), ("drop_table", "b", None), ("drop_table", "a", None)],
        )

    def test_dropping_a_referenced_table_drops_the_foreign_key_first(self) -> None:
        base = BASE + "CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users (id));"
        target = "CREATE TABLE posts (id INT PRIMARY KEY, author_id INT);"
        plan = planMigration(base, target)
        self.assertEqual(
            kinds(plan),
            [("drop_foreign_key", "posts", "posts_author_id_fkey"), ("drop_table", "users", None)],
        )
        self.assertEqual(plan.operations[0].rollback_sql, ())

    def test_narrowing_type_is_destructive(self) -> None:
        target = BASE.replace("VARCHAR(100)", "VARCHAR(20)")
        op = op_for(planMigration(BASE, target), "alter_column_type", "email")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(20) USING email::VARCHAR(20);",))
        self.assertEqual(op.rollback_sql, ())


class TestColumnChanges(unittest.TestCase):
    def test_widening_type_warns_and_is_reversible(self) -> None:
        target = BASE.replace("id INT PRIMARY KEY", "id BIGINT PRIMARY KEY").replace("VARCHAR(100)", "TEXT")
        plan = planMigration(BASE, target)
        self.assertEqual(kinds(plan), [("alter_column_type", "users", "email"), ("alter_column_type", "users", "id")])
        self.assertTrue(all(op.risk == LOCK_WARNING for op in plan.operations))
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
            ),
        )

    def test_nullability_and_default_changes(self) -> None:
        target = BASE.replace("email VARCHAR(100) NOT NULL", "email VARCHAR(100) DEFAULT 'none'").replace(
            "legacy_flag BOOLEAN DEFAULT false", "legacy_flag BOOLEAN NOT NULL"
        )
        plan = planMigration(BASE, target)
        self.assertEqual(
            [(op.kind, op.subject, op.risk) for op in plan.operations],
            [
                ("drop_not_null", "email", SAFE),
                ("set_default", "email", SAFE),
                ("drop_default", "legacy_flag", SAFE),
                ("set_not_null", "legacy_flag", LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN legacy_flag DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN legacy_flag SET DEFAULT false;",
                "ALTER TABLE users ALTER COLUMN email DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
            ),
        )

    def test_classify_type_change(self) -> None:
        cases = {
            ("SMALLINT", "BIGINT"): "widening",
            ("BIGINT", "INTEGER"): "lossy",
            ("VARCHAR(10)", "VARCHAR(20)"): "widening",
            ("VARCHAR(10)", "TEXT"): "widening",
            ("TEXT", "VARCHAR(10)"): "lossy",
            ("CHAR(5)", "VARCHAR(5)"): "widening",
            ("INTEGER", "NUMERIC(12,2)"): "widening",
            ("INTEGER", "NUMERIC(5,2)"): "lossy",
            ("NUMERIC(8,2)", "NUMERIC(10,3)"): "widening",
            ("NUMERIC(8,2)", "NUMERIC(8,3)"): "lossy",
            ("REAL", "DOUBLE PRECISION"): "widening",
            ("TEXT", "INTEGER"): "lossy",
            ("TIMESTAMP", "TIMESTAMPTZ"): "lossy",
        }
        for (before, after), expected in cases.items():
            with self.subTest(before=before, after=after):
                self.assertEqual(classifyTypeChange(before, after), expected)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_rebuilt(self) -> None:
        target = BASE.replace("ON users (email)", "ON users (email, id)")
        plan = planMigration(BASE, target)
        self.assertEqual(
            kinds(plan), [("drop_index", "users", "users_email_idx"), ("rebuild_index", "users", "users_email_idx")]
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email, id);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )
        self.assertEqual(len(diffSchemas(BASE, target).changed_indexes), 1)

    def test_uniqueness_and_predicate_changes_rebuild(self) -> None:
        for replacement in ("CREATE UNIQUE INDEX users_email_idx ON users (email)",
                            "CREATE INDEX users_email_idx ON users (email) WHERE legacy_flag",
                            "CREATE INDEX users_email_idx ON users USING hash (email)"):
            target = BASE.replace("CREATE INDEX users_email_idx ON users (email)", replacement)
            with self.subTest(replacement=replacement):
                plan = planMigration(BASE, target)
                self.assertEqual([op.kind for op in plan.operations], ["drop_index", "rebuild_index"])

    def test_dropped_index_is_restorable(self) -> None:
        target = BASE.replace("CREATE INDEX users_email_idx ON users (email);", "")
        plan = planMigration(BASE, target)
        op = op_for(plan, "drop_index", "users_email_idx")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX users_email_idx ON users (email);",))

    def test_changed_constraint_is_rebuilt(self) -> None:
        base = "CREATE TABLE t (id INT PRIMARY KEY, n INT, CONSTRAINT n_pos CHECK (n > 0));"
        target = "CREATE TABLE t (id INT PRIMARY KEY, n INT, CONSTRAINT n_pos CHECK (n >= 0));"
        plan = planMigration(base, target)
        self.assertEqual([op.kind for op in plan.operations], ["drop_constraint", "rebuild_constraint"])
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE t DROP CONSTRAINT n_pos;", "ALTER TABLE t ADD CONSTRAINT n_pos CHECK (n >= 0);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE t DROP CONSTRAINT n_pos;", "ALTER TABLE t ADD CONSTRAINT n_pos CHECK (n > 0);"),
        )


class TestRollbackAndDeterminism(unittest.TestCase):
    TARGET = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, nick TEXT DEFAULT 'x');
        CREATE TABLE orders (id INT PRIMARY KEY, user_id BIGINT NOT NULL REFERENCES users (id));
        CREATE INDEX users_email_idx ON users (email, id);
        CREATE INDEX orders_user_idx ON orders (user_id);
    """

    def test_full_plan_ordering_and_rollback(self) -> None:
        plan = planMigration(BASE, self.TARGET)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "users", "users_email_idx"),
                ("create_table", "orders", None),
                ("add_column", "users", "nick"),
                ("alter_column_type", "users", "email"),
                ("alter_column_type", "users", "id"),
                ("drop_column", "users", "legacy_flag"),
                ("add_constraint", "users", "users_email_key"),
                ("create_index", "orders", "orders_user_idx"),
                ("rebuild_index", "users", "users_email_idx"),
                ("add_foreign_key", "orders", "orders_user_id_fkey"),
            ],
        )
        self.assertEqual(plan.risk_counts, {SAFE: 4, LOCK_WARNING: 5, DESTRUCTIVE: 1})
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertEqual([op.kind for op in plan.irreversible_operations], ["drop_column"])
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
                "DROP INDEX users_email_idx;",
                "DROP INDEX orders_user_idx;",
                "ALTER TABLE users DROP CONSTRAINT users_email_key;",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN nick;",
                "DROP TABLE orders;",
                "CREATE INDEX users_email_idx ON users (email);",
            ),
        )

    def test_rollback_of_fully_reversible_plan_restores_base(self) -> None:
        target = BASE.replace("DEFAULT false", "DEFAULT true, bio TEXT") + (
            "CREATE TABLE tags (id INT PRIMARY KEY, user_id INT REFERENCES users (id));"
            "CREATE INDEX tags_user_idx ON tags (user_id);"
        )
        forward = planMigration(BASE, target)
        backward = planMigration(target, BASE)
        self.assertTrue(forward.fully_reversible)
        self.assertEqual(
            forward.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;",
                "DROP INDEX tags_user_idx;",
                "ALTER TABLE users ALTER COLUMN legacy_flag SET DEFAULT false;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )
        self.assertEqual(backward.max_risk, DESTRUCTIVE)

    def test_plans_are_deterministic_and_order_independent(self) -> None:
        shuffled = """
            CREATE INDEX orders_user_idx ON orders (user_id);
            CREATE INDEX users_email_idx ON users (email, id);
            CREATE TABLE orders (user_id BIGINT NOT NULL REFERENCES users (id), id INT PRIMARY KEY);
            CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE, nick TEXT DEFAULT 'x');
        """
        first = planMigration(BASE, self.TARGET)
        again = planMigration(parseDdl(BASE), parseDdl(self.TARGET))
        self.assertEqual(first, again)
        self.assertEqual(
            [(op.kind, op.subject) for op in first.operations],
            [(op.kind, op.subject) for op in planMigration(BASE, shuffled).operations],
        )
        payload = first.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertEqual(payload["max_risk"], DESTRUCTIVE)
        self.assertIn("orders", payload["diff"]["added_tables"])

    def test_every_operation_has_a_known_risk(self) -> None:
        plan = planMigration(BASE, self.TARGET)
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.reason)
            self.assertEqual(op.reversible, bool(op.rollback_sql))
        with self.assertRaises(ValueError):
            plan.operations_with_risk("scary")
        self.assertEqual(len(plan.operations_with_risk(SAFE)), 4)

    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = planMigration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.fully_reversible)
        self.assertTrue(plan.diff.is_empty)


if __name__ == "__main__":
    unittest.main()
