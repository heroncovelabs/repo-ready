import unittest

from repo_ready.migration_planner_l23_a02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening_type_change,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_a02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Index,
    Schema,
    SchemaParseError,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_schema,
)

BASE = """
-- core tables
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname TEXT,
    legacy_flag BOOL DEFAULT false
);
CREATE TABLE orders (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    total NUMERIC(10, 2),
    PRIMARY KEY (id)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan: MigrationPlan) -> list[str]:
    return [op.kind for op in plan.operations]


def only(plan: MigrationPlan, kind: str):
    matches = [op for op in plan.operations if op.kind == kind]
    assert len(matches) == 1, (kind, kinds(plan))
    return matches[0]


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
                Column("legacy_flag", "BOOLEAN", default="false"),
            ),
        )
        self.assertEqual(
            [(c.name, c.kind, c.columns) for c in users.constraints],
            [("users_pkey", PRIMARY_KEY, ("id",)), ("users_email_key", UNIQUE, ("email",))],
        )
        orders = schema.table("orders")
        self.assertFalse(orders.column("id").nullable)  # table-level PK implies NOT NULL
        self.assertEqual(orders.column("total").type, "NUMERIC(10,2)")
        (fk,) = orders.foreign_keys
        self.assertEqual(fk.name, "orders_user_id_fkey")
        self.assertEqual(fk.kind, FOREIGN_KEY)
        self.assertEqual((fk.ref_table, fk.ref_columns, fk.on_delete), ("users", ("id",), "CASCADE"))
        self.assertEqual(schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_equivalent_spellings_compare_equal(self) -> None:
        a = parse_schema('CREATE TABLE "Items" (Id int4 PRIMARY KEY, Name character varying(20));')
        b = parse_schema(
            "/* same */ create table items (\n id INTEGER not null,\n"
            " name VARCHAR ( 20 ),\n constraint items_pkey primary key (id))"
        )
        self.assertEqual(a, b)
        self.assertEqual(diff_schemas(a, b), ())

    def test_named_check_and_default_expressions(self) -> None:
        schema = parse_schema(
            "CREATE TABLE t (n INT DEFAULT -1, created TIMESTAMP DEFAULT NOW(),"
            " CONSTRAINT n_positive CHECK (n > 0 AND n < 10));"
        )
        table = schema.table("t")
        self.assertEqual(table.column("n").default, "-1")
        self.assertEqual(table.column("created").default, "now()")
        (check,) = table.constraints
        self.assertEqual((check.name, check.kind, check.expression), ("n_positive", CHECK, "n > 0 and n < 10"))

    def test_unnamed_check_gets_deterministic_name(self) -> None:
        first = parse_schema("CREATE TABLE t (n INT CHECK (n > 0));").table("t")
        second = parse_schema("CREATE TABLE t (n INT CHECK (n > 0));").table("t")
        self.assertEqual(first.constraints, second.constraints)
        self.assertTrue(first.constraints[0].name.startswith("t_check_"))

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("decimal ( 12 , 4 )"), "NUMERIC(12,4)")
        self.assertEqual(normalize_type("double  precision"), "DOUBLE PRECISION")

    def test_parse_errors(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT NOT 5);",
            "CREATE TABLE t (id INT UNIQUE REFERENCES);",
            "CREATE TABLE t (id INT) junk",
            "CREATE TABLE t (id INT @);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(SchemaParseError):
                parse_schema(ddl)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, ddl: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_invalid(
            "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);",
            "duplicate_index",
        )
        self.assert_invalid(
            "CREATE TABLE a (id INT, CONSTRAINT c UNIQUE (id), CONSTRAINT c CHECK (id > 0));",
            "duplicate_constraint",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT, PRIMARY KEY (nope));", "unknown_column")
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);", "unknown_column")
        self.assert_invalid("CREATE TABLE a (id INT); CREATE INDEX i ON b (id);", "unknown_table")

    def test_multiple_primary_keys(self) -> None:
        self.assert_invalid("CREATE TABLE a (id INT PRIMARY KEY, PRIMARY KEY (id));", "multiple_primary_keys")

    def test_invalid_foreign_key_targets(self) -> None:
        for ddl in (
            "CREATE TABLE a (id INT, b_id INT REFERENCES b (id));",
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b (nope));",
            "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);",
            "CREATE TABLE b (id INT, x INT); CREATE TABLE a (b_id INT REFERENCES b (x));",
            "CREATE TABLE b (id INT PRIMARY KEY, x INT);"
            " CREATE TABLE a (p INT, q INT, FOREIGN KEY (p, q) REFERENCES b (id));",
        ):
            with self.subTest(ddl=ddl):
                self.assert_invalid(ddl, "invalid_foreign_key")

    def test_foreign_key_to_unique_index_or_primary_key_is_valid(self) -> None:
        parse_schema(
            "CREATE TABLE b (id INT PRIMARY KEY, code TEXT);"
            " CREATE UNIQUE INDEX b_code ON b (code);"
            " CREATE TABLE a (b_id INT REFERENCES b, b_code TEXT REFERENCES b (code));"
        )

    def test_planner_fails_closed_on_programmatic_schema(self) -> None:
        bad = Schema(tables=(Table("a", (Column("id", "INTEGER"), Column("id", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), bad)
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError):
            plan_migration("CREATE TABLE a (id INT); CREATE TABLE a (id INT);", "")


class TestAdditiveChanges(unittest.TestCase):
    def test_create_table_with_index_is_safe_and_reversible(self) -> None:
        target = BASE + "CREATE TABLE tags (id INT PRIMARY KEY, label TEXT NOT NULL);" \
            " CREATE UNIQUE INDEX tags_label_idx ON tags (label);"
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), ["create_table", "add_index"])
        self.assertEqual({op.risk for op in plan.operations}, {SAFE})
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (id INTEGER NOT NULL, label TEXT NOT NULL,"
                " CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "CREATE UNIQUE INDEX tags_label_idx ON tags (label);",
            ),
        )
        self.assertEqual(plan.rollback_sql, ("DROP INDEX tags_label_idx;", "DROP TABLE tags;"))
        self.assertEqual(plan.max_risk, SAFE)

    def test_add_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace("nickname TEXT,", "nickname TEXT, bio TEXT, score INT NOT NULL DEFAULT 0,")
        plan = plan_migration(BASE, target)
        self.assertEqual([(op.kind, op.target, op.risk) for op in plan.operations], [
            ("add_column", "bio", SAFE),
            ("add_column", "score", SAFE),
        ])
        self.assertEqual(plan.forward_sql, (
            "ALTER TABLE users ADD COLUMN bio TEXT;",
            "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;",
        ))
        self.assertEqual(plan.rollback_sql, (
            "ALTER TABLE users DROP COLUMN score;",
            "ALTER TABLE users DROP COLUMN bio;",
        ))

    def test_add_not_null_column_without_default_warns(self) -> None:
        target = BASE.replace("nickname TEXT,", "nickname TEXT, region TEXT NOT NULL,")
        op = only(plan_migration(BASE, target), "add_column")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertTrue(op.reversible)

    def test_tables_created_in_dependency_order(self) -> None:
        target = (
            "CREATE TABLE a_child (id INT, p INT REFERENCES z_parent (id));"
            " CREATE TABLE z_parent (id INT PRIMARY KEY);"
        )
        plan = plan_migration("", target)
        self.assertEqual([op.table for op in plan.operations], ["z_parent", "a_child"])
        self.assertEqual(plan.rollback_sql, ("DROP TABLE a_child;", "DROP TABLE z_parent;"))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self) -> None:
        target = BASE.replace("legacy_flag BOOL DEFAULT false", "").replace("nickname TEXT,", "nickname TEXT")
        plan = plan_migration(BASE, target)
        op = only(plan, "drop_column")
        self.assertEqual((op.table, op.target, op.risk), ("users", "legacy_flag", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy_flag;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_drop_tables_referencing_first(self) -> None:
        plan = plan_migration(BASE, "")
        self.assertEqual(kinds(plan), ["drop_table", "drop_table"])
        self.assertEqual(plan.forward_sql, ("DROP TABLE orders;", "DROP TABLE users;"))
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations))
        self.assertEqual(plan.rollback_sql, ())

    def test_dropping_referenced_column_drops_foreign_key_first(self) -> None:
        base = "CREATE TABLE p (id INT PRIMARY KEY, code TEXT UNIQUE);" \
            " CREATE TABLE c (id INT, p_code TEXT REFERENCES p (code));"
        target = "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (id INT, p_code TEXT);"
        plan = plan_migration(base, target)
        self.assertEqual(
            [(op.kind, op.target) for op in plan.operations],
            [("drop_constraint", "c_p_code_fkey"), ("drop_constraint", "p_code_key"), ("drop_column", "code")],
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(50)")
        op = only(plan_migration(BASE, target), "alter_column_type")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);",))
        self.assertIsNone(op.rollback_sql)


class TestTypeAndColumnChanges(unittest.TestCase):
    def test_widening_type_change_warns_and_is_reversible(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(255)")
        plan = plan_migration(BASE, target)
        op = only(plan, "alter_column_type")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))

    def test_is_widening_type_change(self) -> None:
        widening = [
            ("SMALLINT", "INTEGER"), ("INTEGER", "BIGINT"), ("REAL", "DOUBLE PRECISION"),
            ("VARCHAR(10)", "VARCHAR(20)"), ("VARCHAR(10)", "TEXT"), ("VARCHAR(10)", "VARCHAR"),
            ("NUMERIC(10,2)", "NUMERIC(12,2)"), ("NUMERIC(10,2)", "NUMERIC(11,3)"), ("NUMERIC(5)", "NUMERIC"),
        ]
        narrowing = [
            ("BIGINT", "INTEGER"), ("TEXT", "VARCHAR(10)"), ("VARCHAR(20)", "VARCHAR(10)"),
            ("NUMERIC(10,2)", "NUMERIC(10,3)"), ("INTEGER", "TEXT"), ("TEXT", "INTEGER"), ("INTEGER", "INTEGER"),
        ]
        for old, new in widening:
            with self.subTest(old=old, new=new):
                self.assertTrue(is_widening_type_change(old, new))
        for old, new in narrowing:
            with self.subTest(old=old, new=new):
                self.assertFalse(is_widening_type_change(old, new))

    def test_nullability_and_default_changes(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT NOT NULL").replace(
            "legacy_flag BOOL DEFAULT false", "legacy_flag BOOL"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.target, op.risk) for op in plan.operations],
            [
                ("alter_column_default", "legacy_flag", SAFE),
                ("alter_column_nullability", "nickname", LOCK_WARNING),
            ],
        )
        self.assertEqual(plan.forward_sql, (
            "ALTER TABLE users ALTER COLUMN legacy_flag DROP DEFAULT;",
            "ALTER TABLE users ALTER COLUMN nickname SET NOT NULL;",
        ))
        self.assertEqual(plan.rollback_sql, (
            "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
            "ALTER TABLE users ALTER COLUMN legacy_flag SET DEFAULT false;",
        ))


class TestIndexChanges(unittest.TestCase):
    def test_index_rebuild_when_definition_changes(self) -> None:
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, id);",
        )
        plan = plan_migration(BASE, target)
        op = only(plan, "rebuild_index")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, (
            "DROP INDEX orders_user_idx;",
            "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, id);",
        ))
        self.assertEqual(plan.rollback_sql, (
            "DROP INDEX orders_user_idx;",
            "CREATE INDEX orders_user_idx ON orders (user_id);",
        ))

    def test_rebuild_runs_after_add_and_before_drop_column(self) -> None:
        base = "CREATE TABLE t (a INT, b INT); CREATE INDEX t_idx ON t (a, b);"
        target = "CREATE TABLE t (a INT, c INT); CREATE INDEX t_idx ON t (a, c);"
        self.assertEqual(kinds(plan_migration(base, target)), ["add_column", "rebuild_index", "drop_column"])

    def test_add_and_drop_index_on_existing_table(self) -> None:
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE INDEX orders_total_idx ON orders (total);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([(op.kind, op.risk) for op in plan.operations], [
            ("drop_index", LOCK_WARNING),
            ("add_index", LOCK_WARNING),
        ])
        self.assertEqual(plan.rollback_sql, (
            "DROP INDEX orders_total_idx;",
            "CREATE INDEX orders_user_idx ON orders (user_id);",
        ))

    def test_indexes_of_dropped_tables_are_not_dropped_separately(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE," \
            " nickname TEXT, legacy_flag BOOL DEFAULT false);"
        self.assertEqual(kinds(plan_migration(BASE, target)), ["drop_table"])


class TestPlanProperties(unittest.TestCase):
    def test_every_operation_has_known_risk_and_forward_sql(self) -> None:
        target = (
            "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT NOT NULL, extra INT);"
            " CREATE TABLE audit (id INT PRIMARY KEY, user_id BIGINT REFERENCES users (id));"
            " CREATE INDEX users_email_idx ON users (email);"
        )
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.reason)

    def test_plan_is_deterministic_regardless_of_statement_order(self) -> None:
        target = (
            "CREATE TABLE z (id INT PRIMARY KEY); CREATE TABLE y (id INT PRIMARY KEY);"
            " CREATE INDEX z_idx ON z (id); CREATE INDEX y_idx ON y (id);"
        )
        reordered = (
            "CREATE TABLE y (id INT PRIMARY KEY); CREATE INDEX z_idx ON z (id);"
            " CREATE INDEX y_idx ON y (id); CREATE TABLE z (id INT PRIMARY KEY);"
        )
        first = plan_migration(BASE, target)
        self.assertEqual(first, plan_migration(BASE, target))
        self.assertEqual(first.forward_sql, plan_migration(BASE, reordered).forward_sql)

    def test_no_changes_yields_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.max_risk, SAFE)

    def test_constraint_changes_on_existing_table(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE RESTRICT")
        plan = plan_migration(BASE, target)
        self.assertEqual(plan.forward_sql, (
            "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
            "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id)"
            " REFERENCES users (id) ON DELETE RESTRICT;",
        ))
        self.assertEqual(plan.rollback_sql, (
            "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
            "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id)"
            " REFERENCES users (id) ON DELETE CASCADE;",
        ))
        self.assertTrue(all(op.risk == LOCK_WARNING for op in plan.operations))


if __name__ == "__main__":
    unittest.main()
