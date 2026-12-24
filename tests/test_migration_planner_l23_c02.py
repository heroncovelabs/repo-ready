import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    is_widening,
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
    normalize_type,
    parse_schema,
)

BASE = """
CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL, legacy TEXT);
CREATE TABLE orders (
    id INT PRIMARY KEY,
    user_id INT REFERENCES users ON DELETE CASCADE,
    total NUMERIC(10, 2) DEFAULT 0
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def operations(plan: MigrationPlan) -> list[tuple[str, str, str | None]]:
    return [(step.operation, step.table, step.target) for step in plan.steps]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_constraints_and_indexes(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual([table.name for table in schema.tables], ["orders", "users"])
        users = schema.table("users")
        assert users is not None
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("legacy", "TEXT"),
            ),
        )
        self.assertEqual(users.constraints, (Constraint("users_pkey", PRIMARY_KEY, ("id",)),))
        orders = schema.table("orders")
        assert orders is not None
        self.assertEqual(orders.column("total"), Column("total", "NUMERIC(10, 2)", default="0"))
        self.assertEqual(
            orders.constraint("orders_user_id_fkey"),
            Constraint(
                "orders_user_id_fkey", FOREIGN_KEY, ("user_id",), "users", ("id",), on_delete="CASCADE"
            ),
        )
        self.assertEqual(schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_normalization_makes_equivalent_ddl_equal(self) -> None:
        compact = parse_schema(
            'create table "Accounts" (ID int4, Name character varying ( 20 ), primary key (id));'
        )
        verbose = parse_schema(
            """
            -- comment
            CREATE TABLE IF NOT EXISTS "Accounts" (
                id INTEGER NOT NULL /* inline */,
                name VARCHAR(20),
                CONSTRAINT "Accounts_pkey" PRIMARY KEY (id)
            );
            """
        )
        self.assertEqual(compact, verbose)

    def test_table_level_constraints_and_checks(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE a (id INT PRIMARY KEY);
            CREATE TABLE b (
                x INT,
                y INT CHECK (y > 0),
                CONSTRAINT b_x_a FOREIGN KEY (x) REFERENCES a (id) ON UPDATE SET NULL,
                UNIQUE (x, y)
            );
            """
        )
        b = schema.table("b")
        assert b is not None
        self.assertEqual([c.name for c in b.constraints], ["b_check1", "b_x_a", "b_x_y_key"])
        self.assertEqual(b.constraint("b_check1"), Constraint("b_check1", CHECK, expression="y > 0"))
        self.assertEqual(b.constraint("b_x_y_key"), Constraint("b_x_y_key", UNIQUE, ("x", "y")))
        fk = b.constraint("b_x_a")
        assert fk is not None
        self.assertEqual(fk.on_update, "SET NULL")

    def test_normalize_type_folds_aliases(self) -> None:
        self.assertEqual(normalize_type("decimal( 10 ,2 )"), "NUMERIC(10, 2)")
        self.assertEqual(normalize_type("float8"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("timestamp  with time zone"), "TIMESTAMPTZ")


class TestValidationErrors(unittest.TestCase):
    def assert_code(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_code("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_code("CREATE TABLE t (a INT, A TEXT);", "duplicate_column")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assert_code("CREATE TABLE t (a INT REFERENCES missing (id));", "invalid_foreign_key")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_code(
            "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (p_id INT REFERENCES p (nope));",
            "invalid_foreign_key",
        )

    def test_implicit_foreign_key_without_primary_key(self) -> None:
        self.assert_code("CREATE TABLE p (id INT); CREATE TABLE c (p_id INT REFERENCES p);", "invalid_foreign_key")

    def test_foreign_key_arity_mismatch(self) -> None:
        self.assert_code(
            "CREATE TABLE p (a INT, b INT); CREATE TABLE c (x INT, FOREIGN KEY (x) REFERENCES p (a, b));",
            "invalid_foreign_key",
        )

    def test_index_problems(self) -> None:
        self.assert_code("CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);", "duplicate_index")
        self.assert_code("CREATE INDEX i ON t (a);", "unknown_table")
        self.assert_code("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")

    def test_constraint_problems(self) -> None:
        self.assert_code("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")
        self.assert_code("CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b));", "duplicate_constraint")
        self.assert_code(
            "CREATE TABLE t (a INT CONSTRAINT k PRIMARY KEY, b INT, CONSTRAINT k2 PRIMARY KEY (b));",
            "multiple_primary_keys",
        )

    def test_parse_failures_fail_closed(self) -> None:
        self.assert_code("DROP TABLE t;", "parse_error")
        self.assert_code("CREATE VIEW v AS SELECT 1;", "unsupported_statement")
        self.assert_code("CREATE TABLE t (a INT, );", "parse_error")
        self.assert_code("CREATE TABLE t (a);", "parse_error")
        self.assert_code("CREATE TABLE t (a INT COLLATE x);", "parse_error")
        self.assert_code("CREATE TABLE t (a INT", "parse_error")
        self.assert_code("CREATE TABLE t (a INT) extra;", "parse_error")

    def test_manually_built_schema_is_validated(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            Schema(tables=(Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))))
        self.assertEqual(caught.exception.code, "duplicate_table")

    def test_planner_rejects_invalid_target_before_planning(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, BASE + "CREATE TABLE extra (u INT REFERENCES ghosts (id));")
        self.assertEqual(caught.exception.code, "invalid_foreign_key")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.steps, ())
        self.assertIsNone(plan.highest_risk)
        self.assertTrue(plan.is_reversible)

    def test_new_table_with_foreign_key_and_index(self) -> None:
        target = BASE + """
            CREATE TABLE items (id INT PRIMARY KEY, order_id INT NOT NULL REFERENCES orders (id));
            CREATE INDEX items_order_idx ON items (order_id);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            operations(plan),
            [
                ("create_table", "items", None),
                ("create_index", "items", "items_order_idx"),
                ("add_constraint", "items", "items_order_id_fkey"),
            ],
        )
        self.assertTrue(all(step.risk == SAFE for step in plan.steps))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE items (id INTEGER NOT NULL, order_id INTEGER NOT NULL, "
                "CONSTRAINT items_pkey PRIMARY KEY (id));",
                "CREATE INDEX items_order_idx ON items (order_id);",
                "ALTER TABLE items ADD CONSTRAINT items_order_id_fkey FOREIGN KEY (order_id) REFERENCES orders (id);",
            ),
        )

    def test_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace("legacy TEXT", "legacy TEXT, nick VARCHAR(20), active BOOLEAN NOT NULL DEFAULT true")
        plan = plan_migration(BASE, target)
        self.assertEqual(operations(plan), [("add_column", "users", "active"), ("add_column", "users", "nick")])
        self.assertEqual([step.risk for step in plan.steps], [SAFE, SAFE])
        self.assertEqual(plan.steps[0].forward_sql, ("ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT true;",))

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(BASE, BASE.replace("legacy TEXT", "legacy TEXT, tenant INT NOT NULL"))
        (step,) = plan.steps
        self.assertEqual(step.risk, LOCK_WARNING)
        self.assertEqual(step.rollback_sql, ("ALTER TABLE users DROP COLUMN tenant;",))

    def test_new_index_on_existing_table_warns(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE UNIQUE INDEX users_email_idx ON users (email);")
        (step,) = plan.steps
        self.assertEqual((step.operation, step.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(step.forward_sql, ("CREATE UNIQUE INDEX users_email_idx ON users (email);",))
        self.assertEqual(step.rollback_sql, ("DROP INDEX users_email_idx;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        plan = plan_migration(BASE, BASE.replace(", legacy TEXT", ""))
        (step,) = plan.steps
        self.assertEqual((step.operation, step.table, step.target), ("drop_column", "users", "legacy"))
        self.assertEqual(step.risk, DESTRUCTIVE)
        self.assertEqual(step.forward_sql, ("ALTER TABLE users DROP COLUMN legacy;",))
        self.assertIsNone(step.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.irreversible_steps, (step,))
        self.assertEqual(plan.highest_risk, DESTRUCTIVE)

    def test_dropped_column_index_is_removed_first(self) -> None:
        base = BASE + "CREATE INDEX users_legacy_idx ON users (legacy);"
        plan = plan_migration(base, BASE.replace(", legacy TEXT", ""))
        self.assertEqual(
            operations(plan), [("drop_index", "users", "users_legacy_idx"), ("drop_column", "users", "legacy")]
        )
        self.assertEqual(plan.steps[0].risk, SAFE)
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX users_legacy_idx ON users (legacy);",))

    def test_table_drop_removes_referencing_foreign_keys_first(self) -> None:
        target = "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT, total NUMERIC(10, 2) DEFAULT 0);"
        plan = plan_migration(BASE, target)
        self.assertEqual(
            operations(plan),
            [
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("drop_index", "orders", "orders_user_idx"),
                ("drop_table", "users", None),
            ],
        )
        self.assertEqual([step.risk for step in plan.steps], [SAFE, SAFE, DESTRUCTIVE])

    def test_dropping_related_tables_drops_their_mutual_foreign_keys(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE other (id INT);")
        self.assertEqual(
            operations(plan),
            [
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("create_table", "other", None),
                ("drop_table", "orders", None),
                ("drop_table", "users", None),
            ],
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(50)"))
        (step,) = plan.steps
        self.assertEqual((step.operation, step.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(step.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);",))
        self.assertIsNone(step.rollback_sql)


class TestColumnAlterations(unittest.TestCase):
    def test_widening_type_change_warns_and_is_reversible(self) -> None:
        plan = plan_migration(BASE, BASE.replace("VARCHAR(100)", "TEXT"))
        (step,) = plan.steps
        self.assertEqual((step.operation, step.risk), ("alter_column_type", LOCK_WARNING))
        self.assertEqual(step.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))

    def test_default_and_nullability_changes(self) -> None:
        target = BASE.replace("total NUMERIC(10, 2) DEFAULT 0", "total NUMERIC(10, 2) NOT NULL").replace(
            "email VARCHAR(100) NOT NULL", "email VARCHAR(100)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(step.operation, step.target, step.risk) for step in plan.steps],
            [
                ("alter_column_default", "total", SAFE),
                ("alter_column_nullability", "total", LOCK_WARNING),
                ("alter_column_nullability", "email", SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE orders ALTER COLUMN total DROP DEFAULT;",
                "ALTER TABLE orders ALTER COLUMN total SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email DROP NOT NULL;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE orders ALTER COLUMN total DROP NOT NULL;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",
            ),
        )

    def test_is_widening_rules(self) -> None:
        self.assertTrue(is_widening("INTEGER", "BIGINT"))
        self.assertFalse(is_widening("BIGINT", "INTEGER"))
        self.assertTrue(is_widening("REAL", "DOUBLE PRECISION"))
        self.assertTrue(is_widening("VARCHAR(10)", "VARCHAR(20)"))
        self.assertTrue(is_widening("CHAR(5)", "TEXT"))
        self.assertFalse(is_widening("TEXT", "VARCHAR(20)"))
        self.assertTrue(is_widening("NUMERIC(10, 2)", "NUMERIC(12, 3)"))
        self.assertFalse(is_widening("NUMERIC(10, 2)", "NUMERIC(10, 3)"))
        self.assertFalse(is_widening("TEXT", "INTEGER"))


class TestIndexAndConstraintRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt_after_new_columns(self) -> None:
        target = BASE.replace("DEFAULT 0", "DEFAULT 0, placed_at TIMESTAMP").replace(
            "ON orders (user_id)", "ON orders (user_id, placed_at)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            operations(plan),
            [("add_column", "orders", "placed_at"), ("rebuild_index", "orders", "orders_user_idx")],
        )
        rebuild = plan.steps[1]
        self.assertEqual(rebuild.risk, LOCK_WARNING)
        self.assertEqual(
            rebuild.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id, placed_at);"),
        )
        self.assertEqual(
            rebuild.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_index_turned_unique_is_rebuilt(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX", "CREATE UNIQUE INDEX"))
        self.assertEqual(operations(plan), [("rebuild_index", "orders", "orders_user_idx")])

    def test_changed_constraint_is_rebuilt(self) -> None:
        plan = plan_migration(BASE, BASE.replace("ON DELETE CASCADE", "ON DELETE RESTRICT"))
        (step,) = plan.steps
        self.assertEqual((step.operation, step.risk), ("rebuild_constraint", LOCK_WARNING))
        self.assertEqual(
            step.forward_sql[1],
            "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) "
            "REFERENCES users (id) ON DELETE RESTRICT;",
        )
        self.assertTrue(step.rollback_sql and step.rollback_sql[1].endswith("ON DELETE CASCADE;"))

    def test_new_constraints_add_keys_before_foreign_keys(self) -> None:
        base = "CREATE TABLE a (id INT, code INT); CREATE TABLE b (code INT);"
        target = (
            "CREATE TABLE a (id INT, code INT, UNIQUE (code));"
            "CREATE TABLE b (code INT REFERENCES a (code));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            operations(plan), [("add_constraint", "a", "a_code_key"), ("add_constraint", "b", "b_code_fkey")]
        )
        self.assertEqual([step.risk for step in plan.steps], [LOCK_WARNING, LOCK_WARNING])


class TestRollbackAndDeterminism(unittest.TestCase):
    TARGET = (
        BASE.replace("legacy TEXT", "legacy TEXT, nick VARCHAR(20)").replace("INT PRIMARY KEY, email", "BIGINT PRIMARY KEY, email")
        + "CREATE TABLE items (id INT PRIMARY KEY, order_id INT REFERENCES orders (id));"
    )

    def test_rollback_undoes_reversible_steps_in_reverse_order(self) -> None:
        plan = plan_migration(BASE, self.TARGET)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE items DROP CONSTRAINT items_order_id_fkey;",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users DROP COLUMN nick;",
                "DROP TABLE items;",
            ),
        )

    def test_rollback_skips_lossy_steps(self) -> None:
        plan = plan_migration(BASE, self.TARGET.replace(", legacy TEXT", ""))
        self.assertFalse(plan.is_reversible)
        self.assertNotIn("legacy", " ".join(plan.rollback_sql))
        self.assertEqual(len(plan.rollback_sql), 4)

    def test_plan_is_independent_of_statement_order(self) -> None:
        statements = [statement for statement in self.TARGET.split(";") if statement.strip()]
        reordered = ";".join(reversed(statements))
        self.assertEqual(plan_migration(BASE, self.TARGET), plan_migration(BASE, reordered))
        self.assertEqual(plan_migration(BASE, self.TARGET), plan_migration(parse_schema(BASE), parse_schema(self.TARGET)))

    def test_every_step_has_a_known_risk_level(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT);")
        self.assertTrue(plan.steps)
        self.assertTrue(all(step.risk in RISK_LEVELS for step in plan.steps))
        self.assertTrue(all(step.reversible == (step.risk != DESTRUCTIVE) for step in plan.steps))


if __name__ == "__main__":
    unittest.main()
