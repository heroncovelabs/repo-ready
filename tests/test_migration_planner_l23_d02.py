import json
import unittest

from repo_ready.migration_planner_l23_d02 import OPERATION_KINDS, RISK_LEVELS, plan_migration
from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Constraint,
    DdlParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
)

BASE = """
-- users and their orders
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    nickname TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE orders (
    id BIGINT,
    user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
    total DECIMAL(10, 2) DEFAULT 0,
    CONSTRAINT orders_pk PRIMARY KEY (id),
    CHECK (total >= 0)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan):
    return [(op.kind, op.table, op.name) for op in plan.operations]


def only(plan, kind):
    matches = [op for op in plan.operations if op.kind == kind]
    assert len(matches) == 1, kinds(plan)
    return matches[0]


class TestParser(unittest.TestCase):
    def setUp(self):
        self.schema = parse_ddl(BASE)

    def test_tables_sorted_and_types_normalized(self):
        self.assertEqual([t.name for t in self.schema.tables], ["orders", "users"])
        users = self.schema.table("users")
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(255)", nullable=False),
                Column("nickname", "TEXT"),
                Column("created_at", "TIMESTAMP WITH TIME ZONE", default="NOW()"),
            ),
        )
        self.assertEqual(self.schema.table("orders").column("total").data_type, "NUMERIC(10,2)")

    def test_inline_constraints_become_named_table_constraints(self):
        users = self.schema.table("users")
        self.assertEqual(
            users.constraints,
            (
                Constraint("unique", "users_email_key", ("email",)),
                Constraint("primary_key", "users_pkey", ("id",)),
            ),
        )
        orders = self.schema.table("orders")
        self.assertEqual(
            [c.name for c in orders.constraints], ["orders_check", "orders_pk", "orders_user_id_fkey"]
        )
        self.assertEqual(orders.constraints[0].expression, "TOTAL >= 0")

    def test_foreign_key_defaults_to_primary_key_of_target(self):
        fk = self.schema.table("orders").constraints[2]
        self.assertEqual(
            fk,
            Constraint(
                "foreign_key", "orders_user_id_fkey", ("user_id",), "users", ("id",), on_delete="CASCADE"
            ),
        )

    def test_indexes(self):
        self.assertEqual(self.schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_case_quoting_and_comments(self):
        schema = parse_ddl('/* block */ create table "Mixed" (ID int, "Col" text); create unique index i on "Mixed" (id)')
        table = schema.table("Mixed")
        self.assertEqual([c.name for c in table.columns], ["id", "Col"])
        self.assertTrue(schema.indexes[0].unique)

    def test_to_sql_round_trips(self):
        self.assertEqual(parse_ddl(self.schema.to_sql()), self.schema)

    def test_declaration_order_does_not_matter(self):
        statements = [s for s in BASE.split(";") if s.strip()]
        self.assertEqual(parse_ddl(";".join(reversed(statements))), self.schema)

    def test_unsupported_input_fails_closed(self):
        for ddl in (
            "DROP TABLE users",
            "CREATE VIEW v AS SELECT 1",
            "CREATE TABLE public.users (id INT)",
            "CREATE TABLE t (name TEXT COLLATE \"C\")",
            "CREATE TABLE t (id INT) WITHOUT ROWID",
            "CREATE INDEX i ON t (id) WHERE id > 0",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (note TEXT DEFAULT 'unterminated)",
            "CREATE TABLE t ()",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(DdlParseError):
                parse_ddl(ddl)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl, code, subject):
        with self.assertRaises(SchemaValidationError) as caught:
            parse_ddl(ddl)
        self.assertEqual(caught.exception.code, code)
        self.assertEqual(caught.exception.subject, subject)

    def test_duplicate_table(self):
        self.assert_invalid("CREATE TABLE t (id INT); CREATE TABLE T (x INT);", "duplicate_table", "t")

    def test_duplicate_column(self):
        self.assert_invalid("CREATE TABLE t (id INT, ID TEXT);", "duplicate_column", "t.id")

    def test_duplicate_constraint_and_primary_key(self):
        self.assert_invalid(
            "CREATE TABLE t (a INT CONSTRAINT c UNIQUE, b INT CONSTRAINT c UNIQUE);", "duplicate_constraint", "t.c"
        )
        self.assert_invalid("CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b));", "duplicate_primary_key", "t")

    def test_constraint_on_unknown_column(self):
        self.assert_invalid("CREATE TABLE t (a INT, UNIQUE (b));", "unknown_column", "t.b")

    def test_index_errors(self):
        self.assert_invalid(
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);", "duplicate_index", "i"
        )
        self.assert_invalid("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "invalid_index_target", "i")
        self.assert_invalid("CREATE INDEX i ON missing (a);", "invalid_index_target", "i")

    def test_invalid_foreign_key_targets(self):
        parent = "CREATE TABLE p (id INT PRIMARY KEY, code TEXT, ref INT UNIQUE);"
        cases = {
            "unknown table": "CREATE TABLE c (pid INT REFERENCES missing (id));",
            "unknown column": parent + "CREATE TABLE c (pid INT REFERENCES p (nope));",
            "not a key": parent + "CREATE TABLE c (pid TEXT REFERENCES p (code));",
            "arity": parent + "CREATE TABLE c (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p (id));",
            "no primary key": "CREATE TABLE p (id INT); CREATE TABLE c (pid INT REFERENCES p);",
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                self.assert_invalid(ddl, "invalid_foreign_key", "c.c_pid_fkey" if label != "arity" else "c.c_a_b_fkey")

    def test_foreign_key_to_unique_key_or_unique_index_is_valid(self):
        parse_ddl("CREATE TABLE p (id INT, ref INT UNIQUE); CREATE TABLE c (r INT REFERENCES p (ref));")
        parse_ddl("CREATE TABLE p (id INT); CREATE UNIQUE INDEX p_id ON p (id); CREATE TABLE c (r INT REFERENCES p (id));")

    def test_model_constructors_validate_too(self):
        with self.assertRaises(SchemaValidationError) as caught:
            Schema((Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))))
        self.assertEqual(caught.exception.code, "duplicate_table")

    def test_planner_fails_closed_on_invalid_target(self):
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, BASE + "CREATE TABLE extra (uid INT REFERENCES ghosts (id));")
        self.assertEqual(caught.exception.code, "invalid_foreign_key")


class TestNoChanges(unittest.TestCase):
    def test_identical_schemas_give_empty_plan(self):
        plan = plan_migration(BASE, parse_ddl(BASE))
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.forward_sql, ())
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.risk, "safe")

    def test_equivalent_spellings_are_not_changes(self):
        target = BASE.replace("INT PRIMARY KEY", "integer primary key").replace("DECIMAL", "numeric")
        self.assertEqual(plan_migration(BASE, target).operations, ())


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_with_foreign_key_and_index(self):
        target = BASE + """
            CREATE TABLE payments (id INT PRIMARY KEY, order_id BIGINT REFERENCES orders);
            CREATE INDEX payments_order_idx ON payments (order_id);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "payments", None),
                ("create_index", "payments", "payments_order_idx"),
                ("add_constraint", "payments", "payments_order_id_fkey"),
            ],
        )
        self.assertTrue(all(op.risk == "safe" for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE payments (id INTEGER NOT NULL, order_id BIGINT, "
                "CONSTRAINT payments_pkey PRIMARY KEY (id));",
                "CREATE INDEX payments_order_idx ON payments (order_id);",
                "ALTER TABLE payments ADD CONSTRAINT payments_order_id_fkey FOREIGN KEY (order_id) "
                "REFERENCES orders (id);",
            ),
        )

    def test_add_columns_classified_by_lock_risk(self):
        target = BASE.replace(
            "nickname TEXT,", "nickname TEXT, bio TEXT, active BOOLEAN NOT NULL DEFAULT true, tenant INT NOT NULL,"
        )
        plan = plan_migration(BASE, target)
        risks = {op.name: op.risk for op in plan.operations}
        self.assertEqual(risks, {"active": "safe", "bio": "safe", "tenant": "lock_warning"})
        self.assertIn("ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT TRUE;", plan.forward_sql)
        self.assertEqual(plan.risk, "lock_warning")

    def test_new_index_on_existing_table_warns(self):
        plan = plan_migration(BASE, BASE + "CREATE INDEX users_nick_idx ON users (nickname);")
        op = only(plan, "create_index")
        self.assertEqual(op.risk, "lock_warning")
        self.assertEqual(op.rollback_sql, ("DROP INDEX users_nick_idx;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_and_irreversible(self):
        plan = plan_migration(BASE, BASE.replace("nickname TEXT,", ""))
        op = only(plan, "drop_column")
        self.assertEqual(op.risk, "destructive")
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.risk, "destructive")

    def test_dropping_referenced_column_drops_dependants_first(self):
        target = """
            CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE,
                nickname TEXT, created_at TIMESTAMPTZ DEFAULT now());
            CREATE TABLE orders (id BIGINT, total DECIMAL(10, 2) DEFAULT 0,
                CONSTRAINT orders_pk PRIMARY KEY (id), CHECK (total >= 0));
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("drop_index", "orders", "orders_user_idx"),
                ("drop_column", "orders", "user_id"),
            ],
        )
        self.assertEqual([op.risk for op in plan.operations], ["safe", "safe", "destructive"])

    def test_drop_tables_releases_foreign_keys_between_them(self):
        plan = plan_migration(BASE, "CREATE TABLE audit (id INT);")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "orders", "orders_user_id_fkey"),
                ("create_table", "audit", None),
                ("drop_table", "orders", None),
                ("drop_table", "users", None),
            ],
        )
        self.assertEqual(plan.operations[-1].forward_sql, ("DROP TABLE users;",))
        self.assertIsNone(plan.rollback_sql)

    def test_type_changes(self):
        cases = {
            ("VARCHAR(255)", "VARCHAR(500)"): "lock_warning",
            ("VARCHAR(255)", "TEXT"): "lock_warning",
            ("VARCHAR(255)", "VARCHAR(50)"): "destructive",
            ("VARCHAR(255)", "INTEGER"): "destructive",
        }
        for (old, new), risk in cases.items():
            with self.subTest(new=new):
                plan = plan_migration(BASE, BASE.replace(f"email {old}", f"email {new}"))
                op = only(plan, "alter_column_type")
                self.assertEqual(op.risk, risk)
                self.assertEqual(op.forward_sql, (f"ALTER TABLE users ALTER COLUMN email TYPE {new};",))
                expected_rollback = (f"ALTER TABLE users ALTER COLUMN email TYPE {old};",)
                self.assertEqual(op.rollback_sql, expected_rollback if risk == "lock_warning" else None)

    def test_integer_and_numeric_widening(self):
        plan = plan_migration(
            BASE, BASE.replace("user_id INTEGER", "user_id BIGINT").replace("DECIMAL(10, 2)", "NUMERIC(12,2)")
        )
        self.assertEqual({op.name: op.risk for op in plan.operations}, {"total": "lock_warning", "user_id": "lock_warning"})
        self.assertTrue(plan.is_reversible)

    def test_bigint_to_integer_is_destructive(self):
        plan = plan_migration(BASE, BASE.replace("id BIGINT,", "id INTEGER,"))
        self.assertEqual(only(plan, "alter_column_type").risk, "destructive")


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt(self):
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id)",
            "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, id)",
        )
        plan = plan_migration(BASE, target)
        op = only(plan, "rebuild_index")
        self.assertEqual(op.risk, "lock_warning")
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, id);"),
        )
        self.assertEqual(
            op.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_rebuild_runs_after_new_column_and_before_column_drop(self):
        target = BASE.replace("nickname TEXT,", "handle TEXT,") + "CREATE INDEX users_name_idx ON users (handle);"
        base = BASE + "CREATE INDEX users_name_idx ON users (nickname);"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("add_column", "users", "handle"),
                ("rebuild_index", "users", "users_name_idx"),
                ("drop_column", "users", "nickname"),
            ],
        )

    def test_dropped_index_is_safe_and_reversible(self):
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", ""))
        op = only(plan, "drop_index")
        self.assertEqual(op.risk, "safe")
        self.assertEqual(op.rollback_sql, ("CREATE INDEX orders_user_idx ON orders (user_id);",))


class TestRollback(unittest.TestCase):
    TARGET = BASE.replace("nickname TEXT,", "nickname TEXT NOT NULL DEFAULT 'anon', bio TEXT,").replace(
        "email VARCHAR(255) NOT NULL UNIQUE", "email VARCHAR(320) NOT NULL"
    ) + "CREATE INDEX users_bio_idx ON users (bio);"

    def test_lossless_plan_has_reverse_ordered_rollback(self):
        plan = plan_migration(BASE, self.TARGET)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "users", "users_email_key"),
                ("add_column", "users", "bio"),
                ("alter_column_type", "users", "email"),
                ("alter_column_default", "users", "nickname"),
                ("alter_column_nullability", "users", "nickname"),
                ("create_index", "users", "users_bio_idx"),
            ],
        )
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX users_bio_idx;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",
                "ALTER TABLE users DROP COLUMN bio;",
                "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
            ),
        )

    def test_applying_forward_then_rollback_restores_base(self):
        # Planning target -> base must yield the same statements as the rollback.
        forward = plan_migration(BASE, self.TARGET)
        backward = plan_migration(self.TARGET, BASE)
        self.assertEqual(sorted(backward.forward_sql), sorted(forward.rollback_sql))

    def test_constraint_rebuild_is_reversible(self):
        plan = plan_migration(BASE, BASE.replace("CHECK (total >= 0)", "CHECK (total > 0)"))
        op = only(plan, "rebuild_constraint")
        self.assertEqual(op.risk, "lock_warning")
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_check;",
                "ALTER TABLE orders ADD CONSTRAINT orders_check CHECK (TOTAL >= 0);",
            ),
        )


class TestPlanShape(unittest.TestCase):
    def test_every_operation_has_known_kind_and_risk(self):
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT); CREATE INDEX e ON users (email);"
        plan = plan_migration(BASE, target)
        for op in plan.operations:
            self.assertIn(op.kind, OPERATION_KINDS)
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.detail)
        order = [OPERATION_KINDS.index(op.kind) for op in plan.operations]
        self.assertEqual(order, sorted(order))

    def test_plan_is_deterministic_and_serializable(self):
        target = BASE.replace("nickname TEXT,", "") + "CREATE TABLE z (id INT); CREATE TABLE a (id INT);"
        first = plan_migration(BASE, target)
        statements = [s for s in target.split(";") if s.strip()]
        second = plan_migration(BASE, ";".join(reversed(statements)))
        self.assertEqual(first, second)
        self.assertEqual(json.loads(json.dumps(first.to_dict())), json.loads(json.dumps(second.to_dict())))
        self.assertEqual([op.table for op in first.operations if op.kind == "create_table"], ["a", "z"])


if __name__ == "__main__":
    unittest.main()
