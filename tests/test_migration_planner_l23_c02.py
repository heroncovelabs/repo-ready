"""Tests for the SQL schema model, DDL parser and migration planner."""

import unittest

from repo_ready.migration_planner_l23_c02 import MigrationPlan, plan_migration
from repo_ready.sql_schema_model_l23_c02 import (
    Column,
    Schema,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_ddl,
)

USERS = "CREATE TABLE users (id INTEGER PRIMARY KEY, name VARCHAR(50) NOT NULL);"


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_keys(self) -> None:
        schema = parse_ddl(
            "-- comment\n"
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name varchar (50) NOT NULL);\n"
            "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER, "
            "PRIMARY KEY (id), CONSTRAINT fk_user FOREIGN KEY (user_id) REFERENCES users (id));\n"
            "CREATE UNIQUE INDEX idx_users_name ON users (name);"
        )
        users = schema.table_map()["users"]
        self.assertEqual(users.primary_key, ("id",))
        self.assertEqual(users.column_map()["name"], Column("name", "VARCHAR(50)", False))
        orders = schema.table_map()["orders"]
        self.assertEqual(orders.foreign_keys[0].ref_table, "users")
        self.assertEqual(orders.foreign_keys[0].columns, ("user_id",))
        index = schema.index_map()["idx_users_name"]
        self.assertTrue(index.unique)
        self.assertEqual(index.columns, ("name",))

    def test_empty_input_gives_empty_schema(self) -> None:
        self.assertEqual(parse_ddl("  \n -- nothing\n"), Schema())

    def test_identifiers_are_lower_cased(self) -> None:
        schema = parse_ddl("CREATE TABLE Users (ID Integer);")
        self.assertEqual(schema.tables[0].name, "users")
        self.assertEqual(schema.tables[0].columns[0].name, "id")

    def test_normalize_type(self) -> None:
        self.assertEqual(normalize_type(" numeric ( 10 ,2 ) "), "NUMERIC(10,2)")
        self.assertEqual(normalize_type("double precision"), "DOUBLE PRECISION")

    def test_rejects_unsupported_statement(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("DROP TABLE users;")

    def test_rejects_malformed_identifier(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE 1bad (x INTEGER);")

    def test_rejects_unbalanced_parentheses(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER;")

    def test_rejects_unsupported_check_constraint(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER, CHECK (x > 0));")

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl(None)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_duplicate_table_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER); CREATE TABLE a (y INTEGER);")

    def test_duplicate_column_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER, x TEXT);")

    def test_duplicate_index_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl(
                "CREATE TABLE a (x INTEGER);"
                "CREATE INDEX ix ON a (x); CREATE INDEX ix ON a (x);"
            )

    def test_foreign_key_to_unknown_table_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER, FOREIGN KEY (x) REFERENCES missing (id));")

    def test_foreign_key_to_unknown_column_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl(
                "CREATE TABLE p (id INTEGER PRIMARY KEY);"
                "CREATE TABLE c (x INTEGER, FOREIGN KEY (x) REFERENCES p (nope));"
            )

    def test_foreign_key_arity_mismatch_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl(
                "CREATE TABLE p (id INTEGER PRIMARY KEY, b INTEGER);"
                "CREATE TABLE c (x INTEGER, y INTEGER, "
                "FOREIGN KEY (x, y) REFERENCES p (id));"
            )

    def test_column_with_empty_type_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            Column("a", "   ")

    def test_table_without_columns_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            Table("empty", ())

    def test_index_on_unknown_column_is_rejected(self) -> None:
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE a (x INTEGER); CREATE INDEX ix ON a (y);")

    def test_plan_rejects_non_schema_input(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration("CREATE TABLE a (x INTEGER);", Schema())  # type: ignore[arg-type]

    def test_plan_rejects_foreign_key_change_on_shared_table(self) -> None:
        base = parse_ddl(
            "CREATE TABLE p (id INTEGER PRIMARY KEY);"
            "CREATE TABLE c (x INTEGER);"
        )
        target = parse_ddl(
            "CREATE TABLE p (id INTEGER PRIMARY KEY);"
            "CREATE TABLE c (x INTEGER, FOREIGN KEY (x) REFERENCES p (id));"
        )
        with self.assertRaises(SchemaValidationError):
            plan_migration(base, target)


class TestAdditiveChanges(unittest.TestCase):
    def test_nullable_column_add_is_safe_and_reversible(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name VARCHAR(50) NOT NULL, "
            "email VARCHAR(120));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(plan.forward_sql, ("ALTER TABLE users ADD COLUMN email VARCHAR(120)",))
        self.assertTrue(plan.is_reversible)
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users DROP COLUMN email",))

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        base = parse_ddl("CREATE TABLE users (id INTEGER PRIMARY KEY);")
        target = parse_ddl(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, age INTEGER NOT NULL);"
        )
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "lock_warning")
        self.assertEqual(plan.operations[0].kind, "column_add")

    def test_table_create_orders_referenced_table_first(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(
            USERS
            + "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER, "
            "PRIMARY KEY (id), FOREIGN KEY (user_id) REFERENCES users (id));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER, "
                "PRIMARY KEY (id), FOREIGN KEY (user_id) REFERENCES users (id))",
            ),
        )
        self.assertEqual(plan.rollback_sql, ("DROP TABLE orders",))

    def test_new_tables_referenced_by_each_other_follow_dependency_order(self) -> None:
        target = parse_ddl(
            "CREATE TABLE child (id INTEGER PRIMARY KEY, pid INTEGER, "
            "FOREIGN KEY (pid) REFERENCES parent (id));"
            "CREATE TABLE parent (id INTEGER PRIMARY KEY);"
        )
        plan = plan_migration(Schema(), target)
        names = [op.target for op in plan.operations]
        self.assertEqual(names, ["parent", "child"])

    def test_default_added_is_safe(self) -> None:
        base = parse_ddl("CREATE TABLE t (a INTEGER);")
        target = parse_ddl("CREATE TABLE t (a INTEGER DEFAULT 0);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(plan.forward_sql, ("ALTER TABLE t ALTER COLUMN a SET DEFAULT 0",))
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE t ALTER COLUMN a DROP DEFAULT",))

    def test_identical_schemas_produce_empty_plan(self) -> None:
        schema = parse_ddl(USERS)
        plan = plan_migration(schema, schema)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.risk, "safe")
        self.assertTrue(plan.is_reversible)
        self.assertEqual(plan.rollback_sql, ())


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        base = parse_ddl(
            "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(120));"
        )
        target = parse_ddl("CREATE TABLE users (id INTEGER PRIMARY KEY);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "destructive")
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.forward_sql, ("ALTER TABLE users DROP COLUMN email",))
        self.assertEqual(len(plan.irreversible_operations), 1)
        self.assertEqual(plan.irreversible_operations[0].kind, "column_drop")

    def test_table_drop_orders_referencing_table_first(self) -> None:
        base = parse_ddl(
            USERS
            + "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, "
            "FOREIGN KEY (user_id) REFERENCES users (id));"
        )
        plan = plan_migration(base, Schema())
        self.assertEqual(plan.risk, "destructive")
        self.assertEqual(plan.forward_sql, ("DROP TABLE orders", "DROP TABLE users"))
        self.assertEqual(plan.rollback_sql, ())

    def test_narrowing_type_change_is_destructive(self) -> None:
        base = parse_ddl("CREATE TABLE t (a BIGINT);")
        target = parse_ddl("CREATE TABLE t (a INTEGER);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "destructive")
        self.assertEqual(plan.forward_sql, ("ALTER TABLE t ALTER COLUMN a TYPE INTEGER",))
        self.assertFalse(plan.is_reversible)

    def test_widening_type_change_is_lock_warning_and_reversible(self) -> None:
        base = parse_ddl("CREATE TABLE t (a INTEGER);")
        target = parse_ddl("CREATE TABLE t (a BIGINT);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "lock_warning")
        self.assertEqual(plan.forward_sql, ("ALTER TABLE t ALTER COLUMN a TYPE BIGINT",))
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE t ALTER COLUMN a TYPE INTEGER",))

    def test_table_drop_of_unrelated_table_is_destructive(self) -> None:
        base = parse_ddl(USERS + "CREATE TABLE audit (id INTEGER PRIMARY KEY);")
        target = parse_ddl(USERS)
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "destructive")
        self.assertEqual(plan.forward_sql, ("DROP TABLE audit",))


class TestIndexChanges(unittest.TestCase):
    def test_index_rebuild_drops_then_recreates(self) -> None:
        base = parse_ddl(USERS + "CREATE INDEX idx_users_name ON users (name);")
        target = parse_ddl(USERS + "CREATE UNIQUE INDEX idx_users_name ON users (name);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "lock_warning")
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX idx_users_name",
                "CREATE UNIQUE INDEX idx_users_name ON users (name)",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX idx_users_name",
                "CREATE INDEX idx_users_name ON users (name)",
            ),
        )

    def test_added_plain_index_is_safe(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(USERS + "CREATE INDEX idx_users_name ON users (name);")
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(plan.forward_sql, ("CREATE INDEX idx_users_name ON users (name)",))
        self.assertEqual(plan.rollback_sql, ("DROP INDEX idx_users_name",))

    def test_added_unique_index_is_lock_warning(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(USERS + "CREATE UNIQUE INDEX idx_users_name ON users (name);")
        self.assertEqual(plan_migration(base, target).risk, "lock_warning")

    def test_dropped_index_is_safe_and_rollback_recreates_it(self) -> None:
        base = parse_ddl(USERS + "CREATE INDEX idx_users_name ON users (name);")
        target = parse_ddl(USERS)
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(plan.forward_sql, ("DROP INDEX idx_users_name",))
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX idx_users_name ON users (name)",))

    def test_index_drop_precedes_column_drop(self) -> None:
        base = parse_ddl(
            "CREATE TABLE t (a INTEGER, b INTEGER); CREATE INDEX ix_b ON t (b);"
        )
        target = parse_ddl("CREATE TABLE t (a INTEGER);")
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX ix_b", "ALTER TABLE t DROP COLUMN b"),
        )


class TestPlanModel(unittest.TestCase):
    def test_plan_is_deterministic(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(
            "CREATE TABLE users (id BIGINT PRIMARY KEY, name VARCHAR(80), extra TEXT);"
        )
        first = plan_migration(base, target)
        second = plan_migration(base, target)
        self.assertEqual(first, second)
        self.assertIsInstance(first, MigrationPlan)

    def test_rollback_is_reverse_of_forward_for_reversible_plan(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(
            USERS
            + "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, "
            "FOREIGN KEY (user_id) REFERENCES users (id));"
            + "CREATE INDEX idx_orders_user ON orders (user_id);"
        )
        plan = plan_migration(base, target)
        self.assertEqual(plan.risk, "safe")
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX idx_orders_user",
                "DROP TABLE orders",
            ),
        )

    def test_operations_expose_description_and_flags(self) -> None:
        base = parse_ddl(USERS)
        target = parse_ddl(USERS + "CREATE TABLE audit (id INTEGER PRIMARY KEY);")
        op = plan_migration(base, target).operations[0]
        self.assertEqual(op.kind, "table_create")
        self.assertEqual(op.table, "audit")
        self.assertEqual(op.description, "create table audit")
        self.assertTrue(op.reversible)


if __name__ == "__main__":
    unittest.main()
