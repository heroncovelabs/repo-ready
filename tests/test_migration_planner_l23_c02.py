import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    diff_schemas,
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
)

BASE = """
-- users and their orders
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT
);
CREATE TABLE orders (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    total DECIMAL(10, 2) DEFAULT 0,
    CONSTRAINT orders_pk PRIMARY KEY (id)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan) -> list[tuple[str, str, str]]:
    return [(step.kind, step.table, step.name) for step in plan.steps]


class TestParser(unittest.TestCase):
    def test_parses_normalized_tables(self) -> None:
        schema = parse_schema(BASE)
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
                Constraint("users_pkey", PRIMARY_KEY, ("id",)),
                Constraint("users_email_key", UNIQUE, ("email",)),
            ),
        )
        orders = schema.table("orders")
        self.assertEqual(orders.column("total"), Column("total", "NUMERIC(10,2)", default="0"))
        self.assertEqual(orders.column("id"), Column("id", "BIGINT", nullable=False))
        self.assertIn(
            Constraint("orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), actions="ON DELETE CASCADE"),
            orders.constraints,
        )
        self.assertEqual(schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_tables_sorted_and_identifiers_normalized(self) -> None:
        schema = parse_schema(
            'CREATE TABLE IF NOT EXISTS Zeta ("Id" integer, created timestamp with time zone DEFAULT now());'
            "CREATE TABLE alpha (x bool CHECK (x <> false), /* comment */ CHECK (x IS NOT NULL));"
            "CREATE UNIQUE INDEX IF NOT EXISTS alpha_x ON alpha (x);"
        )
        self.assertEqual([table.name for table in schema.tables], ["alpha", "zeta"])
        zeta = schema.table("zeta")
        self.assertEqual(zeta.columns[0], Column("Id", "INTEGER"))
        self.assertEqual(zeta.columns[1], Column("created", "TIMESTAMPTZ", default="NOW()"))
        alpha = schema.table("alpha")
        self.assertEqual(
            alpha.constraints,
            (
                Constraint("alpha_x_check", CHECK, ("x",), expression="x <> false"),
                Constraint("alpha_check", CHECK, expression="x IS NOT NULL"),
            ),
        )
        self.assertTrue(schema.indexes[0].unique)

    def test_equivalent_ddl_parses_equal(self) -> None:
        first = parse_schema("CREATE TABLE t (id INT PRIMARY KEY, n NUMERIC(5,1) DEFAULT NULL);")
        second = parse_schema("create table T (\n  ID integer,\n  n decimal( 5 , 1 ),\n  primary key (id)\n)")
        self.assertEqual(first, second)
        self.assertEqual(diff_schemas(first, second), ())

    def test_rejects_unsupported_or_malformed_ddl(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (id INT NOT BOGUS);",
            "CREATE TABLE t (id INT REFERENCES u);",
            "CREATE TABLE t (id INT, );",
            "CREATE TABLE t (id INT) ENGINE=InnoDB;",
        ):
            with self.subTest(ddl=ddl):
                with self.assertRaises(SchemaValidationError) as caught:
                    parse_schema(ddl)
                self.assertEqual(caught.exception.code, "parse_error")


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assertCode("CREATE TABLE t (id INT); CREATE TABLE T (id INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assertCode("CREATE TABLE t (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_constraint_and_index(self) -> None:
        self.assertCode("CREATE TABLE t (a INT CONSTRAINT c UNIQUE, b INT CONSTRAINT c UNIQUE);", "duplicate_constraint")
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);", "duplicate_index")

    def test_unknown_references(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assertCode("CREATE INDEX i ON missing (a);", "unknown_table")

    def test_invalid_foreign_key_targets(self) -> None:
        parent = "CREATE TABLE p (id INT PRIMARY KEY, code TEXT, ref INT);"
        for child in (
            "CREATE TABLE c (pid INT REFERENCES missing (id));",
            "CREATE TABLE c (pid INT REFERENCES p (nope));",
            "CREATE TABLE c (pid INT REFERENCES p (code));",
            "CREATE TABLE c (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p (id));",
        ):
            with self.subTest(child=child):
                self.assertCode(parent + child, "invalid_foreign_key")

    def test_foreign_key_to_unique_index_is_valid(self) -> None:
        schema = parse_schema(
            "CREATE TABLE p (code TEXT); CREATE UNIQUE INDEX p_code ON p (code);"
            "CREATE TABLE c (code TEXT REFERENCES p (code));"
        )
        self.assertEqual(len(schema.tables), 2)

    def test_schema_constructor_fails_closed(self) -> None:
        table = Table("t", (Column("id", "INTEGER"),))
        with self.assertRaises(SchemaValidationError) as caught:
            Schema((table, table))
        self.assertEqual(caught.exception.code, "duplicate_table")

    def test_planner_propagates_validation_errors(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, "CREATE TABLE t (id INT, id INT);")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.steps, ())
        self.assertEqual(plan.risk, SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_add_tables_in_dependency_order(self) -> None:
        target = BASE + (
            "CREATE TABLE items (id INT PRIMARY KEY, order_id BIGINT REFERENCES orders (id), sku_id INT REFERENCES a_skus (id));"
            "CREATE TABLE a_skus (id INT PRIMARY KEY);"
            "CREATE INDEX items_order_idx ON items (order_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("add_table", "a_skus", "a_skus"), ("add_table", "items", "items"), ("add_index", "items", "items_order_idx")],
        )
        self.assertTrue(all(step.risk == SAFE for step in plan.steps))
        self.assertEqual(
            plan.steps[1].forward_sql,
            (
                "CREATE TABLE items (id INTEGER NOT NULL, order_id BIGINT, sku_id INTEGER, "
                "CONSTRAINT items_pkey PRIMARY KEY (id), "
                "CONSTRAINT items_order_id_fkey FOREIGN KEY (order_id) REFERENCES orders (id), "
                "CONSTRAINT items_sku_id_fkey FOREIGN KEY (sku_id) REFERENCES a_skus (id));",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX items_order_idx;", "DROP TABLE items;", "DROP TABLE a_skus;"),
        )

    def test_add_columns_classified_by_risk(self) -> None:
        target = BASE.replace(
            "nickname TEXT", "nickname TEXT, bio TEXT, active BOOL NOT NULL DEFAULT true, tenant INT NOT NULL"
        )
        plan = plan_migration(BASE, target)
        risks = {step.name: (step.kind, step.risk) for step in plan.steps}
        self.assertEqual(
            risks,
            {
                "active": ("add_column", SAFE),
                "bio": ("add_column", SAFE),
                "tenant": ("add_column", LOCK_WARNING),
            },
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ADD COLUMN tenant INTEGER NOT NULL;",
            ),
        )
        self.assertEqual(plan.risk, LOCK_WARNING)

    def test_reserved_and_mixed_case_identifiers_are_quoted(self) -> None:
        plan = plan_migration("", 'CREATE TABLE "user" ("Name" TEXT);')
        self.assertEqual(plan.forward_sql, ('CREATE TABLE "user" ("Name" TEXT);',))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    nickname TEXT", ""))
        (step,) = plan.steps
        self.assertEqual((step.kind, step.table, step.name, step.risk), ("drop_column", "users", "nickname", DESTRUCTIVE))
        self.assertEqual(step.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(step.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.risk, DESTRUCTIVE)

    def test_drop_indexed_column_drops_index_first(self) -> None:
        target = BASE.replace("user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,", "").replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);", ""
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("drop_index", "orders", "orders_user_idx"),
                ("drop_column", "orders", "user_id"),
            ],
        )

    def test_drop_tables_in_reverse_dependency_order(self) -> None:
        plan = plan_migration(BASE, "")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "orders", "orders_user_idx"),
                ("drop_table", "orders", "orders"),
                ("drop_table", "users", "users"),
            ],
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, DESTRUCTIVE, DESTRUCTIVE])

    def test_type_changes(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(255)").replace(
            "total DECIMAL(10, 2)", "total INTEGER"
        )
        plan = plan_migration(BASE, target)
        lossy, widening = plan.steps
        self.assertEqual((lossy.name, lossy.risk), ("total", DESTRUCTIVE))
        self.assertIsNone(lossy.rollback_sql)
        self.assertEqual((widening.name, widening.risk), ("email", LOCK_WARNING))
        self.assertEqual(widening.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",))
        self.assertEqual(widening.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))

    def test_widening_rules(self) -> None:
        cases = {
            ("SMALLINT", "BIGINT"): LOCK_WARNING,
            ("BIGINT", "INTEGER"): DESTRUCTIVE,
            ("VARCHAR(10)", "TEXT"): LOCK_WARNING,
            ("VARCHAR(10)", "VARCHAR(5)"): DESTRUCTIVE,
            ("NUMERIC(10,2)", "NUMERIC(12,3)"): LOCK_WARNING,
            ("NUMERIC(10,2)", "NUMERIC(10,4)"): DESTRUCTIVE,
            ("REAL", "DOUBLE PRECISION"): LOCK_WARNING,
            ("TEXT", "INTEGER"): DESTRUCTIVE,
        }
        for (old, new), risk in cases.items():
            with self.subTest(old=old, new=new):
                plan = plan_migration(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual([step.risk for step in plan.steps], [risk])


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt(self) -> None:
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, total);",
        )
        changes = diff_schemas(BASE, target)
        self.assertEqual([(change.kind, change.name) for change in changes], [("rebuild_index", "orders_user_idx")])
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_index", "orders", "orders_user_idx"), ("add_index", "orders", "orders_user_idx")])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, total);"),
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, LOCK_WARNING])
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_rebuild_on_new_column_runs_after_column_add(self) -> None:
        target = BASE.replace("total DECIMAL(10, 2) DEFAULT 0,", "total DECIMAL(10, 2) DEFAULT 0, placed DATE,").replace(
            "ON orders (user_id)", "ON orders (user_id, placed)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [step.kind for step in plan.steps], ["drop_index", "add_column", "add_index"]
        )

    def test_added_and_dropped_indexes(self) -> None:
        target = BASE.replace("CREATE INDEX orders_user_idx", "CREATE INDEX orders_user_id_idx")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "orders", "orders_user_idx"), ("add_index", "orders", "orders_user_id_idx")],
        )
        self.assertEqual(plan.steps[1].reason, "CREATE INDEX blocks writes while it builds")


class TestRollback(unittest.TestCase):
    def test_reversible_plan_rolls_back_in_reverse_order(self) -> None:
        target = (
            BASE.replace("nickname TEXT", "nickname TEXT NOT NULL, age SMALLINT")
            .replace("DEFAULT 0", "DEFAULT 1")
            .replace("ON DELETE CASCADE", "ON DELETE RESTRICT")
            .replace("CREATE INDEX orders_user_idx ON orders (user_id);", "")
        )
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
                "DROP INDEX orders_user_idx;",
                "ALTER TABLE users ADD COLUMN age SMALLINT;",
                "ALTER TABLE users ALTER COLUMN nickname SET NOT NULL;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 1;",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) "
                "REFERENCES users (id) ON DELETE RESTRICT;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users DROP COLUMN age;",
                "CREATE INDEX orders_user_idx ON orders (user_id);",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) "
                "REFERENCES users (id) ON DELETE CASCADE;",
            ),
        )
        self.assertEqual(plan.risk, LOCK_WARNING)

    def test_rollback_round_trips_to_base(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT DEFAULT 'anon'")
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql, backward.forward_sql)
        self.assertEqual(backward.rollback_sql, forward.forward_sql)

    def test_dropping_default_and_not_null_is_safe(self) -> None:
        plan = plan_migration(
            "CREATE TABLE t (c TEXT NOT NULL DEFAULT 'x');", "CREATE TABLE t (c TEXT);"
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, SAFE])
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE t ALTER COLUMN c SET DEFAULT 'x';", "ALTER TABLE t ALTER COLUMN c SET NOT NULL;"),
        )


class TestDeterminism(unittest.TestCase):
    def test_statement_order_does_not_change_plan(self) -> None:
        target = BASE + "CREATE TABLE b (id INT); CREATE TABLE a (id INT); CREATE INDEX z ON b (id); CREATE INDEX y ON a (id);"
        shuffled = (
            "CREATE INDEX y ON a (id); CREATE TABLE a (id INT);" + BASE + "CREATE INDEX z ON b (id); CREATE TABLE b (id INT);"
        )
        self.assertEqual(plan_migration(BASE, target), plan_migration(BASE, shuffled))
        self.assertEqual(diff_schemas(BASE, target), diff_schemas(BASE, shuffled))

    def test_rejects_non_schema_input(self) -> None:
        with self.assertRaises(TypeError):
            plan_migration(BASE, 42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
