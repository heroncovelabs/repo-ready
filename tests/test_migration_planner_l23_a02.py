import unittest

from repo_ready.migration_planner_l23_a02 import (
    MigrationPlan,
    Risk,
    diff_schemas,
    is_widening,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_a02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaParseError,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_schema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    legacy_flag BOOL DEFAULT FALSE
);
CREATE INDEX users_email_idx ON users (email);
"""


def by_kind(plan: MigrationPlan, kind: str):
    return [op for op in plan.operations if op.kind == kind]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(
            """
            -- users table
            CREATE TABLE IF NOT EXISTS "Users" (
                id integer NOT NULL,
                name character varying(40) DEFAULT 'anon',
                balance decimal(10, 2) DEFAULT -1 CHECK (balance >= -1),
                CONSTRAINT users_pk PRIMARY KEY (id)
            );
            /* unique lookup */
            CREATE UNIQUE INDEX users_name_idx ON "Users" (name);
            """
        )
        table = schema.table("Users")
        assert table is not None
        self.assertEqual(table.column_names, ("id", "name", "balance"))
        self.assertEqual(table.column("name"), Column("name", "VARCHAR(40)", True, "'anon'"))
        self.assertEqual(table.column("balance").data_type, "NUMERIC(10,2)")
        self.assertEqual(table.column("balance").default, "-1")
        self.assertEqual(table.primary_key, Constraint(PRIMARY_KEY, ("id",), "users_pk"))
        check = next(c for c in table.constraints if c.kind == CHECK)
        self.assertEqual(check.expression, "balance >= -1")
        self.assertEqual(schema.index("users_name_idx"), Index("users_name_idx", "Users", ("name",), True))

    def test_inline_and_table_level_constraints_normalize_equal(self) -> None:
        inline = parse_schema(
            "CREATE TABLE a (id INT PRIMARY KEY, code TEXT UNIQUE);"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a ON DELETE NO ACTION);"
        )
        explicit = parse_schema(
            "create table b (ID integer not null, A_ID int4, primary key (id), "
            "foreign key (a_id) references a (id));"
            "create table a (id integer, code text, unique (code), primary key (id));"
        )
        self.assertEqual(inline, explicit)
        self.assertEqual(inline.table_names, ("a", "b"))
        fk = next(c for c in inline.table("b").constraints if c.kind == FOREIGN_KEY)
        self.assertEqual((fk.ref_table, fk.ref_columns, fk.on_delete), ("a", ("id",), None))

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalize_type("int"), "INTEGER")
        self.assertEqual(normalize_type("double  precision"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("timestamp(3) with time zone"), "TIMESTAMPTZ(3)")
        self.assertEqual(normalize_type("numeric (10, 2)"), "NUMERIC(10,2)")

    def test_table_to_sql_round_trips(self) -> None:
        schema = parse_schema(
            'CREATE TABLE t (id INT PRIMARY KEY, "Mixed" TEXT, "order" INT CHECK ("order" > 0));'
        )
        table = schema.table("t")
        self.assertEqual(
            table.to_sql(),
            'CREATE TABLE t (id INTEGER NOT NULL, "Mixed" TEXT, "order" INTEGER, '
            'CHECK ("order" > 0), PRIMARY KEY (id));',
        )
        self.assertEqual(parse_schema(table.to_sql()), schema)

    def test_unsupported_statements_fail_closed(self) -> None:
        for ddl in (
            "ALTER TABLE t ADD COLUMN x INT;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (id INT COLLATE x);",
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (lower(id));",
            "CREATE TABLE t (id INT) /* unterminated",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(SchemaParseError):
                parse_schema(ddl)


class TestValidation(unittest.TestCase):
    def assert_code(self, ddl: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        error = self.assert_code("CREATE TABLE t (id INT); CREATE TABLE T (id INT);", "duplicate_table")
        self.assertEqual(error.subject, "t")

    def test_duplicate_column_is_case_insensitive(self) -> None:
        error = self.assert_code("CREATE TABLE t (id INT, ID TEXT);", "duplicate_column")
        self.assertEqual(error.subject, "t.id")

    def test_duplicate_index(self) -> None:
        self.assert_code(
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);",
            "duplicate_index",
        )

    def test_foreign_key_to_unknown_table(self) -> None:
        error = self.assert_code("CREATE TABLE t (id INT, x INT REFERENCES missing (id));", "invalid_foreign_key")
        self.assertIn("missing", error.message)

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assert_code(
            "CREATE TABLE a (id INT PRIMARY KEY); CREATE TABLE b (a_id INT REFERENCES a (nope));",
            "invalid_foreign_key",
        )

    def test_foreign_key_without_unique_target(self) -> None:
        self.assert_code(
            "CREATE TABLE a (id INT, code TEXT); CREATE TABLE b (a_code TEXT REFERENCES a (code));",
            "invalid_foreign_key",
        )
        self.assert_code(
            "CREATE TABLE a (id INT); CREATE TABLE b (a_id INT REFERENCES a);",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_unique_index_is_valid(self) -> None:
        schema = parse_schema(
            "CREATE TABLE a (code TEXT); CREATE UNIQUE INDEX a_code ON a (code);"
            "CREATE TABLE b (a_code TEXT REFERENCES a (code));"
        )
        self.assertEqual(schema.table_names, ("a", "b"))

    def test_foreign_key_column_count_mismatch(self) -> None:
        self.assert_code(
            "CREATE TABLE a (x INT, y INT, PRIMARY KEY (x, y));"
            "CREATE TABLE b (x INT, FOREIGN KEY (x) REFERENCES a (x, y));",
            "invalid_foreign_key",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_code("CREATE TABLE t (id INT, PRIMARY KEY (nope));", "unknown_column")
        self.assert_code("CREATE TABLE t (id INT); CREATE INDEX i ON t (nope);", "unknown_column")
        self.assert_code("CREATE INDEX i ON nope (id);", "unknown_table")

    def test_multiple_primary_keys(self) -> None:
        self.assert_code("CREATE TABLE t (id INT PRIMARY KEY, k INT, PRIMARY KEY (k));", "multiple_primary_keys")

    def test_direct_construction_is_validated(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            Schema((Table("t", (Column("a", "int"), Column("a", "text"))),))
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError) as ctx:
            Schema((Table("t", (Column("a", "int"),), (Constraint(UNIQUE, ("a",)),)),
                    Table("t", (Column("b", "int"),))))
        self.assertEqual(ctx.exception.code, "duplicate_table")

    def test_invalid_target_blocks_planning(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, "CREATE TABLE users (id INT, ref INT REFERENCES ghosts (id));")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, Risk.SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_add_table_and_columns_are_safe_and_reversible(self) -> None:
        target = BASE.replace(
            "legacy_flag BOOL DEFAULT FALSE",
            "legacy_flag BOOL DEFAULT FALSE, nickname TEXT, active BOOLEAN NOT NULL DEFAULT TRUE",
        ) + (
            "CREATE TABLE orders (id BIGINT PRIMARY KEY, user_id INT NOT NULL REFERENCES users (id));"
            "CREATE INDEX orders_user_idx ON orders (user_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                ("create_table", "orders", Risk.SAFE),
                ("add_column", "nickname", Risk.SAFE),
                ("add_column", "active", Risk.SAFE),
                ("create_index", "orders_user_idx", Risk.SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE orders (id BIGINT NOT NULL, user_id INTEGER NOT NULL, "
                "FOREIGN KEY (user_id) REFERENCES users (id), PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN nickname TEXT;",
                "ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT true;",
                "CREATE INDEX orders_user_idx ON orders (user_id);",
            ),
        )
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX orders_user_idx;",
                "ALTER TABLE users DROP COLUMN active;",
                "ALTER TABLE users DROP COLUMN nickname;",
                "DROP TABLE orders;",
            ),
        )

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(BASE, BASE.replace("legacy_flag BOOL DEFAULT FALSE", "legacy_flag BOOL, tier INT NOT NULL"))
        add = by_kind(plan, "add_column")[0]
        self.assertEqual(add.risk, Risk.LOCK_WARNING)
        self.assertEqual(add.rollback_sql, ("ALTER TABLE users DROP COLUMN tier;",))

    def test_new_tables_are_created_in_dependency_order(self) -> None:
        target = BASE + (
            "CREATE TABLE a_items (id INT PRIMARY KEY, z_id INT REFERENCES z_orders (id));"
            "CREATE TABLE z_orders (id INT PRIMARY KEY, user_id INT REFERENCES users (id));"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.name for op in by_kind(plan, "create_table")], ["z_orders", "a_items"])
        self.assertEqual(plan.rollback_sql, ("DROP TABLE a_items;", "DROP TABLE z_orders;"))

    def test_index_on_existing_table_warns_about_locks(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE INDEX users_flag_idx ON users (legacy_flag);")
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("create_index", Risk.LOCK_WARNING))
        self.assertEqual(op.rollback_sql, ("DROP INDEX users_flag_idx;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    legacy_flag BOOL DEFAULT FALSE", ""))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.table, op.name, op.risk), ("drop_column", "users", "legacy_flag", Risk.DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy_flag;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, Risk.DESTRUCTIVE)

    def test_dropping_indexed_column_drops_index_first(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, legacy_flag BOOL DEFAULT FALSE);"
        plan = plan_migration(BASE, target)
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX users_email_idx;", "ALTER TABLE users DROP COLUMN email;"),
        )
        self.assertEqual(by_kind(plan, "drop_index")[0].rollback_sql, ("CREATE INDEX users_email_idx ON users (email);",))

    def test_table_drops_run_last_referencing_tables_first(self) -> None:
        base = BASE + (
            "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users (id));"
            "CREATE TABLE audit (id INT, order_id INT REFERENCES orders (id));"
        )
        plan = plan_migration(base, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT NOT NULL, legacy_flag BOOL DEFAULT FALSE);")
        self.assertEqual(
            [(op.kind, op.name) for op in plan.operations],
            [
                ("drop_index", "users_email_idx"),
                ("alter_column_type", "email"),
                ("drop_table", "audit"),
                ("drop_table", "orders"),
            ],
        )
        self.assertTrue(all(op.risk == Risk.DESTRUCTIVE for op in by_kind(plan, "drop_table")))

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(20)"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", Risk.DESTRUCTIVE))
        self.assertIsNone(op.rollback_sql)

    def test_widening_type_change_warns_and_rolls_back(self) -> None:
        plan = plan_migration(BASE, BASE.replace("id INT", "id BIGINT").replace("VARCHAR(100)", "TEXT"))
        self.assertEqual([(op.name, op.risk) for op in plan.operations], [("id", Risk.LOCK_WARNING), ("email", Risk.LOCK_WARNING)])
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
            ),
        )

    def test_is_widening(self) -> None:
        self.assertTrue(is_widening("SMALLINT", "BIGINT"))
        self.assertTrue(is_widening("VARCHAR(10)", "VARCHAR(20)"))
        self.assertTrue(is_widening("VARCHAR(10)", "VARCHAR"))
        self.assertTrue(is_widening("NUMERIC(5,2)", "NUMERIC(7,3)"))
        self.assertFalse(is_widening("NUMERIC(5,2)", "NUMERIC(5,3)"))
        self.assertFalse(is_widening("BIGINT", "INTEGER"))
        self.assertFalse(is_widening("TEXT", "VARCHAR(10)"))
        self.assertFalse(is_widening("INTEGER", "TEXT"))


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_definition_is_rebuilt(self) -> None:
        target = BASE.replace(
            "CREATE INDEX users_email_idx ON users (email);",
            "CREATE UNIQUE INDEX users_email_idx ON users (email, legacy_flag);",
        )
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("rebuild_index", Risk.LOCK_WARNING))
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX users_email_idx;", "CREATE UNIQUE INDEX users_email_idx ON users (email, legacy_flag);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )

    def test_rebuild_runs_after_columns_it_needs_are_added(self) -> None:
        target = BASE.replace("legacy_flag BOOL DEFAULT FALSE", "legacy_flag BOOL DEFAULT FALSE, tenant INT").replace(
            "ON users (email)", "ON users (tenant, email)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], ["add_column", "rebuild_index"])

    def test_removed_index_is_reversible(self) -> None:
        plan = plan_migration(BASE, BASE.replace("CREATE INDEX users_email_idx ON users (email);", ""))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("drop_index", Risk.LOCK_WARNING))
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX users_email_idx ON users (email);",))


class TestRollbackGeneration(unittest.TestCase):
    def test_column_alterations_round_trip(self) -> None:
        target = BASE.replace("email VARCHAR(100) NOT NULL", "email VARCHAR(100)").replace(
            "legacy_flag BOOL DEFAULT FALSE", "legacy_flag BOOL NOT NULL"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                ("alter_column_nullability", "email", Risk.SAFE),
                ("alter_column_default", "legacy_flag", Risk.SAFE),
                ("alter_column_nullability", "legacy_flag", Risk.LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ALTER COLUMN email DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN legacy_flag DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN legacy_flag SET NOT NULL;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN legacy_flag DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN legacy_flag SET DEFAULT false;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
            ),
        )

    def test_constraint_changes_use_resolved_names(self) -> None:
        base = BASE + "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT, CONSTRAINT orders_user_fk FOREIGN KEY (user_id) REFERENCES users (id));"
        target = BASE + "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users (id) ON DELETE CASCADE, UNIQUE (user_id));"
        plan = plan_migration(base, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                ("drop_constraint", "orders_user_fk", Risk.SAFE),
                ("add_constraint", "orders_user_id_fkey", Risk.LOCK_WARNING),
                ("add_constraint", "orders_user_id_key", Risk.LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_user_fk;",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) "
                "REFERENCES users (id) ON DELETE CASCADE;",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_key UNIQUE (user_id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_key;",
                "ALTER TABLE orders DROP CONSTRAINT orders_user_id_fkey;",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_fk FOREIGN KEY (user_id) REFERENCES users (id);",
            ),
        )

    def test_renaming_a_constraint_alone_is_not_a_change(self) -> None:
        base = "CREATE TABLE t (id INT, CONSTRAINT a_pk PRIMARY KEY (id));"
        self.assertEqual(plan_migration(base, "CREATE TABLE t (id INT PRIMARY KEY);").operations, ())

    def test_plan_is_deterministic_and_serializable(self) -> None:
        target = (
            "CREATE TABLE zeta (id INT); CREATE TABLE alpha (id INT);"
            "CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT);"
        )
        shuffled = (
            "CREATE TABLE users (email TEXT, id BIGINT PRIMARY KEY);"
            "CREATE TABLE alpha (id INT); CREATE TABLE zeta (id INT);"
        )
        first = plan_migration(BASE, target)
        self.assertEqual(first, plan_migration(BASE, target))
        self.assertEqual(first, diff_schemas(parse_schema(BASE), parse_schema(target)))
        self.assertEqual([op.name for op in by_kind(first, "create_table")], ["alpha", "zeta"])
        data = first.to_dict()
        self.assertEqual(data["max_risk"], "destructive")
        self.assertFalse(data["reversible"])
        self.assertIsNone(data["rollback_sql"])
        self.assertEqual(data["forward_sql"], list(first.forward_sql))
        self.assertEqual(data["operations"][0]["risk"], first.operations[0].risk.value)
        # Statement and column order alone never produce operations.
        self.assertEqual(plan_migration(target, shuffled).operations, ())


if __name__ == "__main__":
    unittest.main()
