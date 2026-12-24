import json
import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    OPERATION_KINDS,
    PHASES,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening_type_change,
    plan_migration,
    render_plan,
)
from repo_ready.sql_schema_model_l23_c02 import (
    CHECK,
    ERROR_CODES,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    Column,
    DdlParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    normalize_type,
    parse_schema,
    quote_ident,
    validate_schema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    legacy TEXT
);
CREATE TABLE logs (id INT PRIMARY KEY, msg TEXT);
CREATE INDEX users_email_idx ON users (email);
"""


def ops_of(plan, kind):
    return [op for op in plan.operations if op.kind == kind]


def only(plan, kind):
    found = ops_of(plan, kind)
    assert len(found) == 1, (kind, found)
    return found[0]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_constraints(self):
        schema = parse_schema(
            """
            -- comment
            create table Users (
                id serial primary key,
                email character varying(255) not null unique,
                "Name" text default 'a''b' not null,
                created_at timestamptz default now() not null,
                check (length(email) > 3)
            );
            /* block */
            CREATE TABLE orders (
                id bigint,
                user_id int references users on delete cascade,
                total decimal( 10 , 2 ) default 0,
                CONSTRAINT orders_pk PRIMARY KEY (id)
            );
            """
        )
        self.assertEqual(schema.table_names, ("orders", "users"))
        users = schema.table("users")
        self.assertEqual(users.column_names, ("id", "email", "Name", "created_at"))
        self.assertEqual(users.column("id"), Column("id", "SERIAL", False, None))
        self.assertEqual(users.column("email").data_type, "VARCHAR(255)")
        self.assertEqual(users.column("Name").default, "'a''b'")
        self.assertFalse(users.column("Name").nullable)
        self.assertEqual(users.column("created_at").data_type, "TIMESTAMP WITH TIME ZONE")
        self.assertEqual(users.column("created_at").default, "NOW()")
        kinds = [(c.kind, c.name) for c in users.constraints]
        self.assertEqual(kinds, [(PRIMARY_KEY, "users_pkey"), (UNIQUE, "users_email_key"), (CHECK, "users_check")])
        self.assertEqual(users.constraint("users_check").expression, "length(email) > 3")

        orders = schema.table("orders")
        self.assertFalse(orders.column("id").nullable)
        self.assertEqual(orders.column("total").data_type, "NUMERIC(10,2)")
        fk = orders.foreign_keys[0]
        self.assertEqual(
            (fk.kind, fk.name, fk.columns, fk.ref_table, fk.ref_columns, fk.on_delete),
            (FOREIGN_KEY, "orders_user_id_fkey", ("user_id",), "users", ("id",), "CASCADE"),
        )
        self.assertEqual(orders.primary_key.name, "orders_pk")

    def test_equivalent_spellings_compare_equal(self):
        a = parse_schema("CREATE TABLE t (a INT NOT NULL, b BOOL, PRIMARY KEY (a)); CREATE INDEX i ON t (b DESC);")
        b = parse_schema('create table "t" (a integer primary key, b boolean); create index I on T (B desc)')
        self.assertEqual(a, b)
        self.assertEqual(a.index("i").columns, ("b DESC",))

    def test_round_trip_through_to_sql(self):
        schema = parse_schema(BASE + "CREATE UNIQUE INDEX logs_msg ON logs USING btree (msg) WHERE msg IS NOT NULL;")
        self.assertEqual(parse_schema(schema.to_sql()), schema)
        self.assertIn("WHERE msg IS NOT NULL", schema.index("logs_msg").to_sql())
        self.assertEqual(schema.index("logs_msg").method, "btree")

    def test_type_normalization(self):
        self.assertEqual(normalize_type("int"), "INTEGER")
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("character  varying ( 20 )"), "VARCHAR(20)")
        self.assertEqual(normalize_type("timestamp without time zone"), "TIMESTAMP")
        self.assertEqual(normalize_type("text []"), "TEXT[]")
        self.assertEqual(normalize_type("double precision"), "DOUBLE PRECISION")

    def test_quote_ident(self):
        self.assertEqual(quote_ident("users"), "users")
        self.assertEqual(quote_ident("Users"), '"Users"')
        self.assertEqual(quote_ident("order"), '"order"')
        self.assertEqual(quote_ident('a"b'), '"a""b"')

    def test_parse_errors_fail_closed(self):
        cases = {
            "DROP TABLE users;": "unsupported_statement",
            "CREATE VIEW v AS SELECT 1;": "unsupported_statement",
            "CREATE TABLE t (id INT BOGUS);": "parse_error",
            "CREATE TABLE t (id INT;": "parse_error",
            "CREATE TABLE t ();": "parse_error",
            "CREATE INDEX ON t (a);": "parse_error",
            "CREATE TABLE t (id INT) ENGINE = InnoDB;": "parse_error",
            "CREATE TABLE t (id INT NULL PRIMARY KEY);": "parse_error",
            "CREATE TABLE t (a INT, b INT, PRIMARY KEY (a), PRIMARY KEY (b));": "duplicate_primary_key",
        }
        for ddl, code in cases.items():
            with self.subTest(ddl=ddl):
                with self.assertRaises(SchemaValidationError) as ctx:
                    parse_schema(ddl)
                self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(DdlParseError):
            parse_schema("CREATE TABLE t (id INT ~);")
        with self.assertRaises(TypeError):
            parse_schema(None)

    def test_empty_ddl_is_empty_schema(self):
        self.assertEqual(parse_schema("-- nothing\n;"), Schema())


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl, code):
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_duplicate_table(self):
        err = self.assertCode("CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table")
        self.assertEqual(err.table, "a")

    def test_duplicate_column(self):
        err = self.assertCode("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")
        self.assertEqual((err.table, err.column), ("a", "id"))

    def test_duplicate_index_and_constraint(self):
        self.assertCode("CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);", "duplicate_index")
        self.assertCode(
            "CREATE TABLE a (id INT, CONSTRAINT c UNIQUE (id), CONSTRAINT c CHECK (id > 0));", "duplicate_constraint"
        )

    def test_unknown_references(self):
        self.assertCode("CREATE TABLE a (id INT); CREATE INDEX i ON b (id);", "unknown_table")
        self.assertCode("CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);", "unknown_column")
        self.assertCode("CREATE TABLE a (id INT, UNIQUE (nope));", "unknown_column")

    def test_invalid_foreign_key_targets(self):
        cases = [
            "CREATE TABLE a (id INT, b_id INT REFERENCES b(id));",
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (b_id INT REFERENCES b(nope));",
            "CREATE TABLE b (id INT PRIMARY KEY, x INT); CREATE TABLE a (b_id INT REFERENCES b(x));",
            "CREATE TABLE b (id INT); CREATE TABLE a (b_id INT REFERENCES b);",
            "CREATE TABLE b (id INT, x INT, PRIMARY KEY (id, x)); CREATE TABLE a (b_id INT REFERENCES b(id));",
            "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (p INT, q INT, FOREIGN KEY (p, q) REFERENCES b (id));",
        ]
        for ddl in cases:
            with self.subTest(ddl=ddl):
                err = self.assertCode(ddl, "invalid_foreign_key")
                self.assertEqual(err.table, "a")

    def test_foreign_key_to_unique_index_is_valid(self):
        schema = parse_schema(
            "CREATE TABLE b (id INT, code TEXT); CREATE UNIQUE INDEX b_code ON b (code);"
            "CREATE TABLE a (c TEXT REFERENCES b (code));"
        )
        self.assertEqual(schema.table("a").foreign_keys[0].ref_columns, ("code",))

    def test_validate_hand_built_schema(self):
        bad = Schema((Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_schema(bad)
        self.assertEqual(ctx.exception.code, "duplicate_column")
        dup = Schema((Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), dup)
        self.assertEqual(ctx.exception.code, "duplicate_table")
        idx = Schema((Table("t", (Column("a", "INTEGER"),)),), (Index("i", "t", ("zz",)),))
        with self.assertRaises(SchemaValidationError):
            diff_schemas(idx, Schema())

    def test_planner_rejects_invalid_target_before_planning(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, "CREATE TABLE users (id INT PRIMARY KEY, x INT REFERENCES ghost(id));")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")

    def test_error_codes_are_known(self):
        self.assertIn("invalid_foreign_key", ERROR_CODES)
        with self.assertRaises(ValueError):
            SchemaValidationError("bogus", "x")
        with self.assertRaises(TypeError):
            plan_migration(42, BASE)


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self):
        plan = plan_migration(BASE, BASE)
        self.assertTrue(plan.is_empty)
        self.assertEqual(plan.forward_sql, ())
        self.assertEqual(plan.rollback_sql, ())
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.max_risk, SAFE)

    def test_create_table_and_nullable_column_are_safe(self):
        target = BASE.replace("legacy TEXT", "legacy TEXT, nickname TEXT, score INT NOT NULL DEFAULT 0") + (
            "CREATE TABLE posts (id INT PRIMARY KEY, user_id INT NOT NULL REFERENCES users(id), body TEXT);"
            "CREATE INDEX posts_user_idx ON posts (user_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [op.kind for op in plan.operations],
            ["create_table", "add_column", "add_column", "create_index", "add_constraint"],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertTrue(plan.reversible)
        self.assertEqual(
            list(plan.forward_sql),
            [
                "CREATE TABLE posts (\n  id INTEGER NOT NULL,\n  user_id INTEGER NOT NULL,\n  body TEXT,\n"
                "  CONSTRAINT posts_pkey PRIMARY KEY (id)\n)",
                "ALTER TABLE users ADD COLUMN nickname TEXT",
                "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0",
                "CREATE INDEX posts_user_idx ON posts (user_id)",
                "ALTER TABLE posts ADD CONSTRAINT posts_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id)",
            ],
        )

    def test_not_null_column_without_default_warns(self):
        plan = plan_migration(BASE, BASE.replace("legacy TEXT", "legacy TEXT, age INT NOT NULL"))
        op = only(plan, "add_column")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP COLUMN age",))

    def test_new_tables_with_mutual_dependencies(self):
        target = (
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b(id));"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a(id));"
        )
        plan = plan_migration("", target)
        self.assertEqual(
            [(op.kind, op.target) for op in plan.operations],
            [("create_table", "a"), ("create_table", "b"), ("add_constraint", "a_b_id_fkey"),
             ("add_constraint", "b_a_id_fkey")],
        )
        self.assertNotIn("REFERENCES", plan.forward_sql[0])

    def test_new_index_on_existing_table_warns(self):
        plan = plan_migration(BASE, BASE + "CREATE INDEX users_legacy_idx ON users (legacy);")
        op = only(plan, "create_index")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("DROP INDEX users_legacy_idx",))

    def test_add_constraint_on_existing_table_warns(self):
        target = BASE.replace("legacy TEXT", "legacy TEXT, CONSTRAINT legacy_len CHECK (length(legacy) < 10)")
        plan = plan_migration(BASE, target)
        op = only(plan, "add_constraint")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD CONSTRAINT legacy_len CHECK (length(legacy) < 10)",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP CONSTRAINT legacy_len",))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_and_irreversible(self):
        plan = plan_migration(BASE, BASE.replace(",\n    legacy TEXT", ""))
        op = only(plan, "drop_column")
        self.assertEqual((op.table, op.target, op.risk), ("users", "legacy", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_drop_table_is_destructive(self):
        plan = plan_migration(BASE, BASE.replace("CREATE TABLE logs (id INT PRIMARY KEY, msg TEXT);", ""))
        op = only(plan, "drop_table")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("DROP TABLE logs",))
        self.assertIsNone(op.rollback_sql)

    def test_dropped_tables_ordered_referencing_first(self):
        base = (
            "CREATE TABLE parent (id INT PRIMARY KEY);"
            "CREATE TABLE child (id INT PRIMARY KEY, parent_id INT REFERENCES parent(id));"
        )
        plan = plan_migration(base, "")
        self.assertEqual(plan.forward_sql, ("DROP TABLE child", "DROP TABLE parent"))

    def test_dropped_table_cycle_breaks_foreign_key_first(self):
        base = (
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b(id));"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a(id));"
        )
        plan = plan_migration(base, "")
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE a DROP CONSTRAINT a_b_id_fkey", "DROP TABLE b", "DROP TABLE a"),
        )

    def test_type_changes(self):
        widen = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(200)"))
        op = only(widen, "alter_column_type")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(200)",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100)",))

        narrow = plan_migration(BASE, BASE.replace("VARCHAR(100)", "VARCHAR(20)"))
        op = only(narrow, "alter_column_type")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertIsNone(op.rollback_sql)
        self.assertEqual(dict(op.details), {"old_type": "VARCHAR(100)", "new_type": "VARCHAR(20)"})

        incompatible = plan_migration(BASE, BASE.replace("legacy TEXT", "legacy INTEGER"))
        self.assertEqual(only(incompatible, "alter_column_type").risk, DESTRUCTIVE)

    def test_widening_rules(self):
        self.assertTrue(is_widening_type_change("INTEGER", "BIGINT"))
        self.assertFalse(is_widening_type_change("BIGINT", "INTEGER"))
        self.assertTrue(is_widening_type_change("VARCHAR(10)", "TEXT"))
        self.assertTrue(is_widening_type_change("VARCHAR(10)", "VARCHAR"))
        self.assertFalse(is_widening_type_change("VARCHAR", "VARCHAR(10)"))
        self.assertTrue(is_widening_type_change("NUMERIC(10,2)", "NUMERIC(12,2)"))
        self.assertFalse(is_widening_type_change("NUMERIC(10,2)", "NUMERIC(10,4)"))
        self.assertTrue(is_widening_type_change("INTEGER", "NUMERIC(12,0)"))
        self.assertFalse(is_widening_type_change("TEXT", "VARCHAR(10)"))
        self.assertFalse(is_widening_type_change("TIMESTAMP", "TIMESTAMP WITH TIME ZONE"))

    def test_nullability_and_default_changes(self):
        target = BASE.replace("legacy TEXT", "legacy TEXT NOT NULL DEFAULT 'n/a'").replace(
            "email VARCHAR(100) NOT NULL", "email VARCHAR(100)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.target, op.risk) for op in plan.operations],
            [("drop_not_null", "email", SAFE), ("set_default", "legacy", SAFE), ("set_not_null", "legacy", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN legacy DROP NOT NULL",
                "ALTER TABLE users ALTER COLUMN legacy DROP DEFAULT",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL",
            ),
        )
        back = plan_migration(target, BASE)
        self.assertEqual(only(back, "drop_default").rollback_sql, ("ALTER TABLE users ALTER COLUMN legacy SET DEFAULT 'n/a'",))


class TestIndexes(unittest.TestCase):
    def test_index_rebuild_when_definition_changes(self):
        target = BASE.replace("CREATE INDEX users_email_idx ON users (email)", "CREATE UNIQUE INDEX users_email_idx ON users (email, id)")
        plan = plan_migration(BASE, target)
        op = only(plan, "rebuild_index")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql, ("DROP INDEX users_email_idx", "CREATE UNIQUE INDEX users_email_idx ON users (email, id)")
        )
        self.assertEqual(op.rollback_sql, ("DROP INDEX users_email_idx", "CREATE INDEX users_email_idx ON users (email)"))
        self.assertEqual(dict(op.details)["changed"], ("columns", "unique"))

    def test_rebuild_after_column_added(self):
        target = BASE.replace("legacy TEXT", "legacy TEXT, tenant INT").replace(
            "ON users (email)", "ON users (tenant, email)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], ["add_column", "rebuild_index"])

    def test_drop_index_is_reversible_and_runs_before_column_drop(self):
        target = BASE.replace("CREATE INDEX users_email_idx ON users (email);", "").replace(
            "email VARCHAR(100) NOT NULL,", ""
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], ["drop_index", "drop_column"])
        drop = plan.operations[0]
        self.assertEqual(drop.risk, LOCK_WARNING)
        self.assertEqual(drop.rollback_sql, ("CREATE INDEX users_email_idx ON users (email)",))

    def test_indexes_of_dropped_table_go_with_it(self):
        base = BASE + "CREATE INDEX logs_msg_idx ON logs (msg);"
        target = BASE.replace("CREATE TABLE logs (id INT PRIMARY KEY, msg TEXT);", "")
        self.assertEqual([op.kind for op in plan_migration(base, target).operations], ["drop_table"])


class TestRollbackAndOrdering(unittest.TestCase):
    TARGET = """
    CREATE TABLE users (
        id BIGINT PRIMARY KEY,
        email VARCHAR(200) NOT NULL,
        nick TEXT DEFAULT 'x'
    );
    CREATE TABLE posts (id INT PRIMARY KEY, user_id BIGINT NOT NULL REFERENCES users (id));
    CREATE UNIQUE INDEX users_email_idx ON users (email);
    """

    def test_full_plan_ordering_and_rollback(self):
        plan = plan_migration(BASE, self.TARGET)
        phases = [op.phase for op in plan.operations]
        self.assertEqual(phases, sorted(phases, key=PHASES.index))
        self.assertEqual(
            [(op.kind, op.target) for op in plan.operations],
            [
                ("create_table", "posts"),
                ("add_column", "nick"),
                ("alter_column_type", "id"),
                ("alter_column_type", "email"),
                ("rebuild_index", "users_email_idx"),
                ("add_constraint", "posts_user_id_fkey"),
                ("drop_column", "legacy"),
                ("drop_table", "logs"),
            ],
        )
        self.assertEqual(plan.summary(), {SAFE: 3, LOCK_WARNING: 3, DESTRUCTIVE: 2})
        self.assertFalse(plan.reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey",
                "DROP INDEX users_email_idx",
                "CREATE INDEX users_email_idx ON users (email)",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100)",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER",
                "ALTER TABLE users DROP COLUMN nick",
                "DROP TABLE posts",
            ),
        )
        for op in plan.operations:
            self.assertIn(op.kind, OPERATION_KINDS)
            self.assertIn(op.risk, RISK_LEVELS)

    def test_reversible_plan_rollback_restores_base(self):
        target = BASE.replace("legacy TEXT", "legacy TEXT, extra INT") + "CREATE TABLE tags (id INT PRIMARY KEY);"
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.reversible)
        reverse = plan_migration(target, BASE)
        # The rollback undoes exactly what the forward plan did.
        self.assertEqual(
            plan.rollback_sql, ("ALTER TABLE users DROP COLUMN extra", "DROP TABLE tags")
        )
        self.assertEqual(set(plan.rollback_sql), set(reverse.forward_sql))

    def test_foreign_key_dropped_before_referenced_table(self):
        base = (
            "CREATE TABLE parent (id INT PRIMARY KEY);"
            "CREATE TABLE child (id INT PRIMARY KEY, parent_id INT REFERENCES parent(id));"
        )
        target = "CREATE TABLE child (id INT PRIMARY KEY, parent_id INT);"
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE child DROP CONSTRAINT child_parent_id_fkey", "DROP TABLE parent"),
        )
        self.assertEqual(plan.operations[0].risk, SAFE)
        self.assertEqual(
            plan.operations[0].rollback_sql,
            ("ALTER TABLE child ADD CONSTRAINT child_parent_id_fkey FOREIGN KEY (parent_id) REFERENCES parent (id)",),
        )

    def test_changed_constraint_is_dropped_then_added(self):
        base = "CREATE TABLE t (a INT, CONSTRAINT a_pos CHECK (a > 0));"
        target = "CREATE TABLE t (a INT, CONSTRAINT a_pos CHECK (a >= 0));"
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE t DROP CONSTRAINT a_pos", "ALTER TABLE t ADD CONSTRAINT a_pos CHECK (a >= 0)"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE t DROP CONSTRAINT a_pos", "ALTER TABLE t ADD CONSTRAINT a_pos CHECK (a > 0)"),
        )

    def test_deterministic_output(self):
        shuffled = """
        CREATE UNIQUE INDEX users_email_idx ON users (email);
        CREATE TABLE posts (id INT PRIMARY KEY, user_id BIGINT NOT NULL REFERENCES users (id));
        CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(200) NOT NULL, nick TEXT DEFAULT 'x');
        """
        a = plan_migration(BASE, self.TARGET)
        b = plan_migration(BASE, shuffled)
        self.assertEqual(a.operations, b.operations)
        self.assertEqual(a.to_json(), b.to_json())
        self.assertEqual(a.digest, b.digest)
        self.assertEqual(diff_schemas(BASE, self.TARGET), a.operations)

    def test_serialization_and_render(self):
        plan = plan_migration(BASE, self.TARGET)
        self.assertIsInstance(plan, MigrationPlan)
        data = json.loads(plan.to_json())
        self.assertEqual(data["max_risk"], DESTRUCTIVE)
        self.assertEqual(data["irreversible"], ["drop_column:legacy", "drop_table:logs"])
        self.assertEqual(len(data["operations"]), len(plan.operations))
        text = render_plan(plan)
        self.assertIn("[destructive] drop_table logs [irreversible]", text)
        self.assertIn("-- rollback", text)
        self.assertTrue(plan.forward_script().endswith(";\n"))
        self.assertEqual(len(plan.operations_by_risk(DESTRUCTIVE)), 2)
        with self.assertRaises(ValueError):
            plan.operations_by_risk("bogus")


if __name__ == "__main__":
    unittest.main()
