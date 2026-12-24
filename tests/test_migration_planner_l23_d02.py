import unittest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_d02 import (
    Column,
    Constraint,
    DDLParseError,
    Index,
    Schema,
    SchemaError,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_schema,
)

BASE = """
-- users and their orders
CREATE TABLE users (
    id BIGINT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    name text
);
CREATE TABLE orders (
    id bigint,
    user_id bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    total numeric(10,2) DEFAULT 0,
    CONSTRAINT orders_pkey PRIMARY KEY (id),
    CHECK (total >= 0)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_constraints_and_indexes(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual(schema.table_names, ("orders", "users"))
        users = schema.table("users")
        self.assertEqual(users.column_names, ("id", "email", "name"))
        self.assertEqual(users.column("id"), Column("id", "BIGINT", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(100)", nullable=False))
        self.assertEqual(users.column("name"), Column("name", "TEXT"))
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_email_key", "unique", ("email",)),
                Constraint("users_pkey", "primary_key", ("id",)),
            ),
        )
        orders = schema.table("orders")
        self.assertEqual(orders.column("total").default, "0")
        self.assertEqual(
            orders.constraint("orders_user_id_fkey"),
            Constraint(
                "orders_user_id_fkey", "foreign_key", ("user_id",), ref_table="users", ref_columns=("id",),
                on_delete="CASCADE",
            ),
        )
        self.assertEqual(orders.constraint("orders_check").expression, "total >= 0")
        self.assertEqual(schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_normalization_makes_equivalent_ddl_equal(self) -> None:
        a = parse_schema('CREATE TABLE "T" (Id INT NOT NULL, label Character Varying(5) DEFAULT LOWER(\'X\'));')
        b = parse_schema("create table \"T\" (id integer not null, LABEL varchar( 5 ) default lower ( 'X' ))")
        self.assertEqual(a, b)
        self.assertEqual(a.table_names, ("T",))
        self.assertEqual(a.table("T").column("label").default, "lower('X')")

    def test_normalize_type_folds_aliases(self) -> None:
        self.assertEqual(normalize_type("int"), "INTEGER")
        self.assertEqual(normalize_type("decimal(12, 4)"), "NUMERIC(12,4)")
        self.assertEqual(normalize_type("double precision"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("timestamp with time zone"), "TIMESTAMPTZ")

    def test_render_round_trips_through_parser(self) -> None:
        schema = parse_schema(BASE)
        ddl = "\n".join([t.to_sql() for t in schema.tables] + [i.to_sql() for i in schema.indexes])
        self.assertEqual(parse_schema(ddl), schema)

    def test_unsupported_or_malformed_ddl_fails_closed(self) -> None:
        for sql in (
            "DROP TABLE users;",
            "CREATE TABLE t (id INT AUTO_INCREMENT);",
            "CREATE TABLE t (id INT,);",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT REFERENCES u);",
            "CREATE INDEX i ON t (a) WHERE a > 0;",
            "CREATE TABLE t (note TEXT DEFAULT 'oops);",
        ):
            with self.subTest(sql=sql), self.assertRaises(DDLParseError):
                parse_schema(sql)


class TestValidation(unittest.TestCase):
    def assert_code(self, sql: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(sql)
        self.assertEqual(caught.exception.code, code)
        self.assertIsInstance(caught.exception, SchemaError)
        return caught.exception

    def test_duplicate_table(self) -> None:
        error = self.assert_code("CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table")
        self.assertEqual(error.table, "a")

    def test_duplicate_column(self) -> None:
        error = self.assert_code("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")
        self.assertEqual((error.table, error.column), ("a", "id"))

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_code("CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);", "duplicate_index")
        self.assert_code(
            "CREATE TABLE a (id INT, CONSTRAINT k UNIQUE (id), CONSTRAINT k CHECK (id > 0));", "duplicate_constraint"
        )

    def test_unknown_table_and_column(self) -> None:
        self.assert_code("CREATE INDEX i ON missing (id);", "unknown_table")
        self.assert_code("CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);", "unknown_column")
        self.assert_code("CREATE TABLE a (id INT, PRIMARY KEY (nope));", "unknown_column")

    def test_invalid_foreign_key_targets(self) -> None:
        parent = "CREATE TABLE p (id INT PRIMARY KEY, code TEXT);"
        self.assert_code("CREATE TABLE c (pid INT REFERENCES missing (id));", "invalid_foreign_key")
        self.assert_code(parent + "CREATE TABLE c (pid INT REFERENCES p (nope));", "invalid_foreign_key")
        self.assert_code(parent + "CREATE TABLE c (pid INT REFERENCES p (code));", "invalid_foreign_key")
        self.assert_code(
            parent + "CREATE TABLE c (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p (id));", "invalid_foreign_key"
        )

    def test_foreign_key_may_target_unique_index(self) -> None:
        schema = parse_schema(
            "CREATE TABLE p (code TEXT); CREATE UNIQUE INDEX p_code ON p (code);"
            "CREATE TABLE c (code TEXT REFERENCES p (code));"
        )
        self.assertEqual(schema.table("c").constraints[0].ref_table, "p")

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            Schema(tables=(Table("a", (Column("id", "INTEGER"),)), Table("a", (Column("id", "INTEGER"),))))
        self.assertEqual(caught.exception.code, "duplicate_table")

    def test_planner_rejects_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(BASE, "CREATE TABLE a (id INT, id INT);")
        self.assertEqual(caught.exception.code, "duplicate_column")


class TestPlanner(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.is_reversible)

    def test_additive_changes_are_safe_and_reversible(self) -> None:
        target = BASE + """
        CREATE TABLE tags (id INT PRIMARY KEY, user_id BIGINT REFERENCES users (id));
        CREATE INDEX tags_user_idx ON tags (user_id);
        """
        target = target.replace("name text", "name text, nickname text")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "tags", "tags"),
                ("add_column", "users", "nickname"),
                ("create_index", "tags", "tags_user_idx"),
                ("add_constraint", "tags", "tags_user_id_fkey"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (id INTEGER NOT NULL, user_id BIGINT, CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN nickname TEXT;",
                "CREATE INDEX tags_user_idx ON tags (user_id);",
                "ALTER TABLE tags ADD CONSTRAINT tags_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;",
                "DROP INDEX tags_user_idx;",
                "ALTER TABLE users DROP COLUMN nickname;",
                "DROP TABLE tags;",
            ),
        )
        self.assertTrue(plan.is_reversible)

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        plan = plan_migration(BASE, BASE.replace("name text", "name text, age INT NOT NULL"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_column", LOCK_WARNING))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD COLUMN age INTEGER NOT NULL;",))

    def test_destructive_column_drop_has_no_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    name text", ""))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.table, op.name, op.risk), ("drop_column", "users", "name", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN name;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_drop_table_takes_its_constraints_and_indexes_with_it(self) -> None:
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, name text);"
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_table", "orders", "orders")])
        self.assertEqual(plan.operations[0].risk, DESTRUCTIVE)

    def test_dropped_tables_go_referencing_first(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE other (id INT);")
        self.assertEqual(
            kinds(plan),
            [("create_table", "other", "other"), ("drop_table", "orders", "orders"), ("drop_table", "users", "users")],
        )

    def test_column_type_changes(self) -> None:
        widened = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(255)"))
        (op,) = widened.operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", LOCK_WARNING))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",))
        self.assertEqual(widened.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",))

        narrowed = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(10)"))
        (op,) = narrowed.operations
        self.assertEqual((op.kind, op.risk, op.rollback_sql), ("alter_column_type", DESTRUCTIVE, None))

    def test_nullability_and_default_changes(self) -> None:
        target = BASE.replace("name text", "name text NOT NULL").replace("DEFAULT 0", "DEFAULT 1")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [("alter_column_default", "total", SAFE), ("alter_column_nullability", "name", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN name DROP NOT NULL;",
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",
            ),
        )

    def test_index_rebuild_drops_then_recreates(self) -> None:
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE INDEX orders_user_idx ON orders (user_id, total);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "orders", "orders_user_idx"), ("create_index", "orders", "orders_user_idx")],
        )
        self.assertTrue(all(op.risk == LOCK_WARNING for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id, total);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_index_add_and_drop(self) -> None:
        added = plan_migration(BASE, BASE + "CREATE UNIQUE INDEX users_name_idx ON users (name);")
        (op,) = added.operations
        self.assertEqual((op.kind, op.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(op.forward_sql, ("CREATE UNIQUE INDEX users_name_idx ON users (name);",))

        dropped = plan_migration(BASE, BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", ""))
        (op,) = dropped.operations
        self.assertEqual((op.kind, op.risk), ("drop_index", SAFE))
        self.assertEqual(dropped.rollback_sql, ("CREATE INDEX orders_user_idx ON orders (user_id);",))

    def test_constraint_change_is_rebuilt(self) -> None:
        plan = plan_migration(BASE, BASE.replace("ON DELETE CASCADE", "ON DELETE RESTRICT"))
        self.assertEqual(
            kinds(plan),
            [("drop_constraint", "orders", "orders_user_id_fkey"), ("add_constraint", "orders", "orders_user_id_fkey")],
        )
        self.assertEqual(
            plan.forward_sql[1],
            "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id) "
            "ON DELETE RESTRICT;",
        )
        self.assertEqual(plan.rollback_sql[0], "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;")

    def test_mixed_plan_is_ordered_by_phase(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT NOT NULL, handle TEXT);
        CREATE UNIQUE INDEX users_handle_idx ON users (handle);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "users", "users_email_key"),
                ("add_column", "users", "handle"),
                ("alter_column_type", "users", "email"),
                ("drop_column", "users", "name"),
                ("create_index", "users", "users_handle_idx"),
                ("drop_table", "orders", "orders"),
            ],
        )

    def test_diff_is_deterministic(self) -> None:
        target = BASE.replace("name text", "z text, a text") + "CREATE TABLE b (id INT); CREATE TABLE a (id INT);"
        first = plan_migration(BASE, target)
        second = plan_migration(parse_schema(BASE), parse_schema(target))
        self.assertEqual(first, second)
        self.assertEqual(diff_schemas(BASE, target), first.operations)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(
            [op.name for op in first.operations],
            ["a", "b", "z", "a", "name"],
        )

    def test_rejects_non_schema_input(self) -> None:
        with self.assertRaises(TypeError):
            plan_migration(42, BASE)  # type: ignore[arg-type]


class TestWidening(unittest.TestCase):
    def test_widening_rules(self) -> None:
        for old, new in (
            ("SMALLINT", "INTEGER"),
            ("INTEGER", "BIGINT"),
            ("VARCHAR(10)", "VARCHAR(20)"),
            ("VARCHAR(10)", "TEXT"),
            ("VARCHAR(10)", "VARCHAR"),
            ("NUMERIC(10,2)", "NUMERIC(12,2)"),
            ("NUMERIC(10,2)", "NUMERIC"),
            ("REAL", "DOUBLE PRECISION"),
        ):
            with self.subTest(old=old, new=new):
                self.assertTrue(is_widening(old, new))

    def test_non_widening(self) -> None:
        for old, new in (
            ("BIGINT", "INTEGER"),
            ("VARCHAR(20)", "VARCHAR(10)"),
            ("TEXT", "VARCHAR(10)"),
            ("NUMERIC(10,2)", "NUMERIC(10,3)"),
            ("INTEGER", "TEXT"),
            ("TEXT", "TEXT"),
        ):
            with self.subTest(old=old, new=new):
                self.assertFalse(is_widening(old, new))


if __name__ == "__main__":
    unittest.main()
