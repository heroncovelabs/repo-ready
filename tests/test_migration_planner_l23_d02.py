import unittest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Constraint,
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
    user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,
    total NUMERIC(10,2) DEFAULT 0,
    CONSTRAINT orders_pk PRIMARY KEY (id),
    CHECK (total >= 0)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan):
    return [(op.kind, op.table, op.subject) for op in plan.operations]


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
            ),
        )
        self.assertEqual([c.name for c in users.constraints], ["users_pkey", "users_email_key"])
        orders = schema.table("orders")
        self.assertEqual(orders.column("total").default, "0")
        fk = orders.constraint("orders_user_id_fkey")
        self.assertEqual((fk.ref_table, fk.ref_columns, fk.on_delete), ("users", ("id",), "CASCADE"))
        self.assertEqual(orders.constraint("orders_check").expression, "total >= 0")
        self.assertEqual(orders.column("id").nullable, False)
        self.assertEqual(schema.indexes[0].columns, ("user_id",))

    def test_equivalent_spellings_compare_equal(self) -> None:
        inline = parse_schema('CREATE TABLE "T1" (id int4 PRIMARY KEY, s CHARACTER VARYING(5) default now());')
        explicit = parse_schema(
            'create table "T1" (ID INTEGER NOT NULL, S varchar(5) DEFAULT NOW(), PRIMARY KEY (id))'
        )
        self.assertEqual(inline, explicit)
        self.assertEqual(inline.table("T1").column("s").default, "now()")

    def test_rendered_ddl_round_trips(self) -> None:
        schema = parse_schema(BASE)
        ddl = "\n".join([t.to_sql() for t in schema.tables] + [i.to_sql() for i in schema.indexes])
        self.assertEqual(parse_schema(ddl), schema)

    def test_syntax_errors_are_typed(self) -> None:
        for ddl in ("CREATE VIEW v AS SELECT 1;", "CREATE TABLE t (id INT", "CREATE TABLE t (id INT NOT 5);", "@"):
            with self.subTest(ddl=ddl):
                with self.assertRaises(SchemaValidationError) as caught:
                    parse_schema(ddl)
                self.assertEqual(caught.exception.code, "syntax_error")


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(ddl)
        self.assertEqual(caught.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assertCode("CREATE TABLE a (id INT); CREATE TABLE A (id INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assertCode("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assertCode("CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);", "duplicate_index")

    def test_foreign_key_to_unknown_table(self) -> None:
        self.assertCode("CREATE TABLE a (b_id INT REFERENCES b (id));", "invalid_foreign_key")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assertCode(
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b (missing));",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_non_unique_columns(self) -> None:
        self.assertCode(
            "CREATE TABLE b (id INT, code TEXT); CREATE TABLE a (code TEXT REFERENCES b (code));",
            "invalid_foreign_key",
        )

    def test_foreign_key_without_columns_needs_primary_key(self) -> None:
        self.assertCode("CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);", "invalid_foreign_key")

    def test_foreign_key_from_unknown_local_column(self) -> None:
        self.assertCode(
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (x INT, FOREIGN KEY (y) REFERENCES b (id));",
            "invalid_foreign_key",
        )

    def test_index_on_unknown_table_or_column(self) -> None:
        self.assertCode("CREATE INDEX i ON nowhere (id);", "unknown_table")
        self.assertCode("CREATE TABLE a (id INT); CREATE INDEX i ON a (other);", "unknown_column")

    def test_programmatic_models_fail_closed(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))
        self.assertEqual(caught.exception.code, "duplicate_column")
        fk = Constraint("t_x_fkey", "foreign_key", ("x",), ref_table="ghost", ref_columns=("id",))
        with self.assertRaises(SchemaValidationError) as caught:
            Schema((Table("t", (Column("x", "INTEGER"),), (fk,)),))
        self.assertEqual(caught.exception.code, "invalid_foreign_key")

    def test_planner_rejects_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, "CREATE TABLE users (id INT); CREATE TABLE users (id INT);")
        self.assertEqual(caught.exception.code, "duplicate_table")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.is_reversible)

    def test_add_table_and_nullable_column(self) -> None:
        target = BASE + """
        CREATE TABLE payments (
            id INT PRIMARY KEY,
            order_id BIGINT NOT NULL REFERENCES orders (id)
        );
        CREATE INDEX payments_order_idx ON payments (order_id);
        """
        target = target.replace("nickname TEXT", "nickname TEXT, bio TEXT")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "payments", "payments"),
                ("add_column", "users", "bio"),
                ("create_index", "payments", "payments_order_idx"),
                ("add_constraint", "payments", "payments_order_id_fkey"),
            ],
        )
        self.assertEqual({op.risk for op in plan.operations}, {SAFE})
        self.assertNotIn("REFERENCES", plan.operations[0].forward_sql)
        self.assertEqual(plan.forward_sql[1], "ALTER TABLE users ADD COLUMN bio TEXT;")
        self.assertEqual(
            plan.forward_sql[3],
            "ALTER TABLE payments ADD CONSTRAINT payments_order_id_fkey "
            "FOREIGN KEY (order_id) REFERENCES orders (id);",
        )

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, age INT NOT NULL, active BOOL NOT NULL DEFAULT true")
        ops = {op.subject: op for op in plan_migration(BASE, target).operations}
        self.assertEqual(ops["age"].risk, LOCK_WARNING)
        self.assertEqual(ops["active"].risk, SAFE)
        self.assertEqual(ops["active"].forward_sql, "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT true;")

    def test_new_index_on_existing_table_is_lock_warning(self) -> None:
        target = BASE + "CREATE UNIQUE INDEX users_nick_idx ON users (nickname);"
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(op.forward_sql, "CREATE UNIQUE INDEX users_nick_idx ON users (nickname);")
        self.assertEqual(op.rollback_sql, "DROP INDEX users_nick_idx;")


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.table, op.subject, op.risk), ("drop_column", "users", "nickname", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_dropping_indexed_constrained_column_drops_dependents_first(self) -> None:
        target = BASE.replace(
            "    total NUMERIC(10,2) DEFAULT 0,\n", ""
        ).replace(",\n    CHECK (total >= 0)", "")
        self.assertEqual(
            kinds(plan_migration(BASE, target)),
            [("drop_constraint", "orders", "orders_check"), ("drop_column", "orders", "total")],
        )

    def test_drop_tables_in_dependency_order(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE audit (id INT);")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_table", "orders", "orders"),
                ("drop_table", "users", "users"),
                ("create_table", "audit", "audit"),
            ],
        )
        self.assertEqual(plan.operations[0].risk, DESTRUCTIVE)

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(20)")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk, op.rollback_sql), ("alter_column_type", DESTRUCTIVE, None))
        self.assertEqual(op.forward_sql, "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(20);")

    def test_widening_type_change_is_lock_warning_and_reversible(self) -> None:
        target = BASE.replace("id INT PRIMARY KEY", "id BIGINT PRIMARY KEY").replace(
            "NUMERIC(10,2)", "NUMERIC(12,2)"
        ).replace("user_id INT", "user_id BIGINT")
        plan = plan_migration(BASE, target)
        self.assertEqual({op.kind for op in plan.operations}, {"alter_column_type"})
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertTrue(plan.is_reversible)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = BASE.replace("orders_user_idx ON orders (user_id)", "orders_user_idx ON orders (user_id, total)")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "orders", "orders_user_idx"), ("create_index", "orders", "orders_user_idx")],
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, LOCK_WARNING])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id, total);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_unique_flag_change_rebuilds_index(self) -> None:
        target = BASE.replace("CREATE INDEX orders_user_idx", "CREATE UNIQUE INDEX orders_user_idx")
        self.assertEqual([op.kind for op in plan_migration(BASE, target).operations], ["drop_index", "create_index"])

    def test_removed_index(self) -> None:
        target = BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", "")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("drop_index", SAFE))
        self.assertEqual(op.rollback_sql, "CREATE INDEX orders_user_idx ON orders (user_id);")

    def test_indexes_of_dropped_tables_are_not_dropped_separately(self) -> None:
        plan = plan_migration(BASE, BASE.split("CREATE TABLE orders")[0])
        self.assertEqual(kinds(plan), [("drop_table", "orders", "orders")])


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_lossless_plan(self) -> None:
        target = (
            BASE.replace("nickname TEXT", "nickname TEXT NOT NULL DEFAULT 'anon', bio TEXT")
            .replace("DEFAULT 0", "DEFAULT 1")
            .replace("CHECK (total >= 0)", "CHECK (total > 0)")
        )
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_check;",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 1;",
                "ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",
                "ALTER TABLE users ALTER COLUMN nickname SET NOT NULL;",
                "ALTER TABLE orders ADD CONSTRAINT orders_check CHECK (total > 0);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_check;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",
                "ALTER TABLE users DROP COLUMN bio;",
                "ALTER TABLE orders ADD CONSTRAINT orders_check CHECK (total >= 0);",
            ),
        )

    def test_rollback_of_new_table_drops_foreign_key_before_table(self) -> None:
        target = BASE + "CREATE TABLE notes (id INT, user_id INT REFERENCES users (id));"
        self.assertEqual(
            plan_migration(BASE, target).rollback_sql,
            ("ALTER TABLE notes DROP CONSTRAINT notes_user_id_fkey;", "DROP TABLE notes;"),
        )

    def test_rollback_of_plan_applied_backwards_matches_reverse_plan(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT")
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql, backward.forward_sql)


class TestDeterminism(unittest.TestCase):
    def test_plans_are_stable_regardless_of_declaration_order(self) -> None:
        target = "CREATE TABLE b (id INT); CREATE TABLE a (id INT); CREATE TABLE c (id INT);"
        reordered = "CREATE TABLE c (id INT); CREATE TABLE a (id INT); CREATE TABLE b (id INT);"
        first = diff_schemas(parse_schema(""), parse_schema(target))
        self.assertEqual(first, diff_schemas(parse_schema(""), parse_schema(reordered)))
        self.assertEqual([op.subject for op in first], ["a", "b", "c"])

    def test_to_dict_is_serializable_summary(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    nickname TEXT", ""))
        summary = plan.to_dict()
        self.assertEqual(summary["max_risk"], DESTRUCTIVE)
        self.assertFalse(summary["reversible"])
        self.assertEqual(summary["operations"][0]["kind"], "drop_column")


if __name__ == "__main__":
    unittest.main()
