import pickle
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.migration_planner_l23_c02 import (
    ADD_COLUMN,
    ADD_CONSTRAINT,
    ALTER_COLUMN_DEFAULT,
    ALTER_COLUMN_NULLABILITY,
    ALTER_COLUMN_TYPE,
    CREATE_INDEX,
    CREATE_TABLE,
    DESTRUCTIVE,
    DROP_COLUMN,
    DROP_CONSTRAINT,
    DROP_INDEX,
    DROP_TABLE,
    LOCK_WARNING,
    PHASES,
    REBUILD_INDEX,
    RISK_LEVELS,
    SAFE,
    MigrationBlockedError,
    classify_type_change,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    CHECK,
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    VALIDATION_CODES,
    Column,
    Constraint,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_ddl,
    quote_identifier,
    validate_schema,
)

BASE = """
-- base schema
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    age SMALLINT DEFAULT -1,
    legacy TEXT
);
CREATE INDEX idx_users_email ON users (email);
"""


def kinds(plan):
    return [op.kind for op in plan.operations]


def op_for(plan, kind, name):
    matches = [op for op in plan.operations if op.kind == kind and op.name == name]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} {name}, found {matches}")
    return matches[0]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_inline_constraints(self) -> None:
        schema = parse_ddl(BASE)
        users = schema.table("users")
        self.assertIsNotNone(users)
        self.assertEqual(users.column_names, ("id", "email", "age", "legacy"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email").type, "VARCHAR(100)")
        self.assertFalse(users.column("email").nullable)
        self.assertEqual(users.column("age").default, "-1")
        self.assertTrue(users.column("legacy").nullable)
        self.assertEqual(users.primary_key, ("id",))
        self.assertEqual(
            users.constraint("uq_users_email"), Constraint("uq_users_email", UNIQUE, ("email",))
        )
        self.assertEqual(schema.indexes, (Index("idx_users_email", "users", ("email",)),))

    def test_table_level_constraints_and_foreign_keys(self) -> None:
        schema = parse_ddl(
            """
            CREATE TABLE IF NOT EXISTS public.accounts (id BIGINT, code CHAR(3),
                CONSTRAINT accounts_pk PRIMARY KEY (id), UNIQUE (code));
            CREATE TABLE entries (
                id BIGINT NOT NULL,
                account_id BIGINT,
                amount NUMERIC(12, 2) NOT NULL DEFAULT 0,
                PRIMARY KEY (id),
                CONSTRAINT entries_account_fk FOREIGN KEY (account_id)
                    REFERENCES accounts (id) ON DELETE SET NULL,
                CHECK (amount <> 0)
            );
            """
        )
        accounts = schema.table("accounts")
        self.assertEqual(accounts.primary_key, ("id",))
        self.assertFalse(accounts.column("id").nullable)
        self.assertIsNotNone(accounts.constraint("uq_accounts_code"))
        entries = schema.table("entries")
        fk = entries.constraint("entries_account_fk")
        self.assertEqual(fk.kind, FOREIGN_KEY)
        self.assertEqual((fk.columns, fk.ref_table, fk.ref_columns), (("account_id",), "accounts", ("id",)))
        self.assertEqual(entries.column("amount").type, "NUMERIC(12,2)")
        self.assertEqual(entries.column("amount").default, "0")
        check = entries.constraint("ck_entries_1")
        self.assertEqual(check.kind, CHECK)
        self.assertEqual(check.expression, "amount <> 0")
        self.assertEqual(entries.primary_key, ("id",))
        self.assertEqual([c.kind for c in entries.constraints], [PRIMARY_KEY, FOREIGN_KEY, CHECK])

    def test_identifier_and_type_normalization(self) -> None:
        schema = parse_ddl(
            'create table "Mixed" ("Id" int4, Name character varying(20), flag bool, '
            "ts timestamp with time zone, n int(11), f float8);"
        )
        table = schema.table("Mixed")
        self.assertEqual(table.column_names, ("Id", "name", "flag", "ts", "n", "f"))
        self.assertEqual(
            [c.type for c in table.columns],
            ["INTEGER", "VARCHAR(20)", "BOOLEAN", "TIMESTAMPTZ", "INTEGER", "DOUBLE PRECISION"],
        )
        self.assertEqual(normalize_type("decimal( 10 , 2 )"), "NUMERIC(10,2)")
        self.assertEqual(quote_identifier("Mixed"), '"Mixed"')
        self.assertEqual(quote_identifier("user"), '"user"')
        self.assertEqual(quote_identifier("plain_name"), "plain_name")

    def test_comments_strings_and_function_defaults(self) -> None:
        schema = parse_ddl(
            "/* block; comment */ CREATE TABLE t (\n"
            "  id INT, -- trailing; comment\n"
            "  label TEXT DEFAULT 'a;b' NOT NULL,\n"
            "  created TIMESTAMP DEFAULT now()\n"
            ");"
        )
        table = schema.table("t")
        self.assertEqual(table.column("label").default, "'a;b'")
        self.assertFalse(table.column("label").nullable)
        self.assertEqual(table.column("created").default, "now()")

    def test_equivalent_ddl_parses_equal(self) -> None:
        a = parse_ddl("CREATE TABLE b (x INT); CREATE TABLE a (y TEXT);")
        b = parse_ddl("create table A (Y text);\ncreate table B (X integer);")
        self.assertEqual(a, b)
        self.assertEqual(a.table_names, ("a", "b"))

    def test_unique_index_and_unknown_statements(self) -> None:
        schema = parse_ddl(
            "CREATE TABLE t (a INT, b INT); CREATE UNIQUE INDEX IF NOT EXISTS t_ab ON t (a, b DESC);"
        )
        self.assertEqual(schema.index("t_ab"), Index("t_ab", "t", ("a", "b"), unique=True))
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl("DROP TABLE t;")
        self.assertEqual(ctx.exception.code, "parse_error")
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE t (a INT")
        with self.assertRaises(SchemaValidationError):
            parse_ddl("CREATE TABLE t (a);")

    def test_model_is_immutable(self) -> None:
        col = Column("a", "int")
        self.assertEqual(col.type, "INTEGER")
        with self.assertRaises(FrozenInstanceError):
            col.name = "b"  # type: ignore[misc]


class TestValidationErrors(unittest.TestCase):
    def assertCode(self, code: str, ddl: str) -> SchemaValidationError:
        self.assertIn(code, VALIDATION_CODES)
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        err = self.assertCode("duplicate_table", "CREATE TABLE t (a INT); CREATE TABLE T (b INT);")
        self.assertEqual(err.subject, "t")

    def test_duplicate_column(self) -> None:
        err = self.assertCode("duplicate_column", "CREATE TABLE t (a INT, A TEXT);")
        self.assertEqual(err.subject, "t.a")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assertCode(
            "duplicate_index",
            "CREATE TABLE t (a INT, b INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (b);",
        )
        self.assertCode(
            "duplicate_constraint",
            "CREATE TABLE t (a INT, CONSTRAINT c UNIQUE (a), CONSTRAINT c CHECK (a > 0));",
        )
        self.assertCode("multiple_primary_keys", "CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b));")

    def test_foreign_key_to_unknown_table(self) -> None:
        err = self.assertCode("invalid_foreign_key", "CREATE TABLE c (pid INT REFERENCES missing (id));")
        self.assertEqual(err.subject, "fk_c_pid")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assertCode(
            "invalid_foreign_key",
            "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (pid INT REFERENCES p (nope));",
        )

    def test_foreign_key_without_target_primary_key_or_arity_mismatch(self) -> None:
        self.assertCode(
            "invalid_foreign_key",
            "CREATE TABLE p (id INT); CREATE TABLE c (pid INT REFERENCES p);",
        )
        self.assertCode(
            "invalid_foreign_key",
            "CREATE TABLE p (a INT, b INT, PRIMARY KEY (a, b)); CREATE TABLE c (x INT REFERENCES p);",
        )

    def test_foreign_key_to_implicit_primary_key_is_valid(self) -> None:
        schema = parse_ddl("CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (pid INT REFERENCES p);")
        self.assertEqual(schema.table("c").constraint("fk_c_pid").ref_columns, ())

    def test_index_and_constraint_on_unknown_objects(self) -> None:
        self.assertCode("unknown_table", "CREATE TABLE t (a INT); CREATE INDEX i ON nope (a);")
        self.assertCode("unknown_column", "CREATE TABLE t (a INT); CREATE INDEX i ON t (b);")
        self.assertCode("unknown_column", "CREATE TABLE t (a INT, UNIQUE (b));")

    def test_hand_built_schema_is_validated(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([Table("t", (Column("a", "INT"), Column("a", "TEXT")))])
        self.assertEqual(ctx.exception.code, "duplicate_column")
        bad = Schema(tables=(Table("t", (Column("a", "INT"),), (Constraint("f", FOREIGN_KEY, ("a",), "x"),)),))
        with self.assertRaises(SchemaValidationError) as ctx:
            validate_schema(bad)
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(bad, "CREATE TABLE t (a INT);")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, BASE + "CREATE TABLE users (x INT);")
        self.assertEqual(ctx.exception.code, "duplicate_table")
        with self.assertRaises(SchemaValidationError) as ctx:
            diff_schemas(BASE, "CREATE TABLE o (uid INT REFERENCES users (id));")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")

    def test_error_is_picklable(self) -> None:
        err = SchemaValidationError("duplicate_table", "boom", "t")
        copy = pickle.loads(pickle.dumps(err))
        self.assertEqual((copy.code, copy.subject, str(copy)), ("duplicate_table", "t", "boom"))


class TestDiff(unittest.TestCase):
    def test_identical_schemas_have_empty_diff_and_plan(self) -> None:
        diff = diff_schemas(BASE, BASE.replace("INT PRIMARY KEY", "integer primary key"))
        self.assertTrue(diff.is_empty)
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.risk, SAFE)
        self.assertEqual(plan.forward_script(), "")
        self.assertTrue(plan.is_fully_reversible)

    def test_detects_every_change_category(self) -> None:
        target = """
        CREATE TABLE users (
            id INT PRIMARY KEY,
            email VARCHAR(255) NOT NULL UNIQUE,
            age SMALLINT DEFAULT -1,
            nickname TEXT
        );
        CREATE UNIQUE INDEX idx_users_email ON users (email);
        CREATE TABLE teams (id INT PRIMARY KEY);
        CREATE INDEX idx_teams_id ON teams (id);
        """
        diff = diff_schemas(BASE, target)
        self.assertEqual([t.name for t in diff.added_tables], ["teams"])
        self.assertEqual(diff.dropped_tables, ())
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "nickname")])
        self.assertEqual([(t, c.name) for t, c in diff.dropped_columns], [("users", "legacy")])
        self.assertEqual([(c.table, c.name) for c in diff.changed_columns], [("users", "email")])
        self.assertTrue(diff.changed_columns[0].type_changed)
        self.assertEqual([i.name for i in diff.added_indexes], ["idx_teams_id"])
        self.assertEqual([c.name for c in diff.changed_indexes], ["idx_users_email"])
        self.assertEqual(diff.dropped_indexes, ())

    def test_detects_table_drops_and_index_drops(self) -> None:
        diff = diff_schemas(BASE + "CREATE TABLE extra (x INT);", "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, age SMALLINT DEFAULT -1, legacy TEXT);")
        self.assertEqual([t.name for t in diff.dropped_tables], ["extra"])
        self.assertEqual([i.name for i in diff.dropped_indexes], ["idx_users_email"])

    def test_diff_is_deterministic(self) -> None:
        target = "CREATE TABLE z (a INT); CREATE TABLE y (b INT); CREATE TABLE users (id INT PRIMARY KEY);"
        first = plan_migration(BASE, target).to_dict()
        for _ in range(3):
            self.assertEqual(plan_migration(BASE, target).to_dict(), first)


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_with_indexes_and_foreign_key_is_safe(self) -> None:
        target = BASE + """
        CREATE TABLE orders (
            id BIGINT PRIMARY KEY,
            user_id INT NOT NULL REFERENCES users (id),
            total NUMERIC(10, 2) DEFAULT 0
        );
        CREATE INDEX idx_orders_user ON orders (user_id);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [CREATE_TABLE, CREATE_INDEX, ADD_CONSTRAINT])
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(plan.risk, SAFE)
        create = op_for(plan, CREATE_TABLE, "orders")
        self.assertIn("CREATE TABLE orders (", create.forward_sql[0])
        self.assertIn("CONSTRAINT pk_orders PRIMARY KEY (id)", create.forward_sql[0])
        self.assertNotIn("REFERENCES", create.forward_sql[0])
        self.assertEqual(
            op_for(plan, ADD_CONSTRAINT, "fk_orders_user_id").forward_sql,
            ("ALTER TABLE orders ADD CONSTRAINT fk_orders_user_id FOREIGN KEY (user_id) REFERENCES users (id);",),
        )
        self.assertEqual(
            op_for(plan, CREATE_INDEX, "idx_orders_user").forward_sql,
            ("CREATE INDEX idx_orders_user ON orders (user_id);",),
        )
        self.assertTrue(plan.is_fully_reversible)

    def test_new_tables_are_created_in_dependency_order(self) -> None:
        target = BASE + """
        CREATE TABLE a_child (id INT PRIMARY KEY, parent_id INT REFERENCES z_parent (id));
        CREATE TABLE z_parent (id INT PRIMARY KEY, self_id INT REFERENCES z_parent (id));
        """
        plan = plan_migration(BASE, target)
        creates = [op.name for op in plan.operations if op.kind == CREATE_TABLE]
        self.assertEqual(creates, ["z_parent", "a_child"])
        self.assertIn("REFERENCES z_parent (id)", op_for(plan, CREATE_TABLE, "a_child").forward_sql[0])
        self.assertIn("REFERENCES z_parent (id)", op_for(plan, CREATE_TABLE, "z_parent").forward_sql[0])
        self.assertEqual(plan.rollback_sql[-2:], ("DROP TABLE a_child;", "DROP TABLE z_parent;"))

    def test_cyclic_new_tables_defer_foreign_keys(self) -> None:
        target = BASE + """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [CREATE_TABLE, CREATE_TABLE, ADD_CONSTRAINT])
        self.assertEqual(op_for(plan, ADD_CONSTRAINT, "fk_a_b_id").risk, SAFE)

    def test_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace(
            "legacy TEXT", "legacy TEXT, nickname TEXT, score INT NOT NULL DEFAULT 0"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [ADD_COLUMN, ADD_COLUMN])
        self.assertEqual([op.name for op in plan.operations], ["nickname", "score"])
        self.assertEqual(plan.risk, SAFE)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN nickname TEXT;",
                "ALTER TABLE users ADD COLUMN score INTEGER DEFAULT 0 NOT NULL;",
            ),
        )

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        target = BASE.replace("legacy TEXT", "legacy TEXT, tenant INT NOT NULL")
        plan = plan_migration(BASE, target)
        op = op_for(plan, ADD_COLUMN, "tenant")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP COLUMN tenant;",))

    def test_index_on_existing_table_is_lock_warning(self) -> None:
        target = BASE + "CREATE INDEX idx_users_age ON users (age);"
        plan = plan_migration(BASE, target)
        op = op_for(plan, CREATE_INDEX, "idx_users_age")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, ("DROP INDEX idx_users_age;",))

    def test_new_constraint_on_existing_table_is_lock_warning(self) -> None:
        target = BASE.replace("legacy TEXT", "legacy TEXT, CONSTRAINT age_positive CHECK (age > 0)")
        plan = plan_migration(BASE, target)
        op = op_for(plan, ADD_CONSTRAINT, "age_positive")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD CONSTRAINT age_positive CHECK (age > 0);",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP CONSTRAINT age_positive;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    legacy TEXT", "")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [DROP_COLUMN])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(op.reversible)
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertFalse(plan.is_fully_reversible)
        self.assertEqual(plan.rollback_sql, ())

    def test_dropping_indexed_column_drops_index_first(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, age SMALLINT DEFAULT -1, legacy TEXT);"
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [DROP_CONSTRAINT, DROP_INDEX, DROP_COLUMN])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users DROP CONSTRAINT uq_users_email;",
                "DROP INDEX idx_users_email;",
                "ALTER TABLE users DROP COLUMN email;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "CREATE INDEX idx_users_email ON users (email);",
                "ALTER TABLE users ADD CONSTRAINT uq_users_email UNIQUE (email);",
            ),
        )

    def test_table_drop_orders_referencing_tables_first(self) -> None:
        base = BASE + """
        CREATE TABLE orders (id INT PRIMARY KEY, user_id INT REFERENCES users (id));
        CREATE TABLE lines (id INT PRIMARY KEY, order_id INT REFERENCES orders (id));
        CREATE INDEX idx_lines_order ON lines (order_id);
        """
        plan = plan_migration(base, BASE)
        self.assertEqual(kinds(plan), [DROP_TABLE, DROP_TABLE])
        self.assertEqual(plan.forward_sql, ("DROP TABLE lines;", "DROP TABLE orders;"))
        self.assertTrue(all(op.risk == DESTRUCTIVE and op.rollback_sql is None for op in plan.operations))

    def test_cyclic_table_drop_breaks_foreign_keys(self) -> None:
        base = BASE + """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT);
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
        """
        # Introduce the cycle with an explicit hand-built constraint on a.
        schema = parse_ddl(base)
        a = schema.table("a")
        a = Table("a", a.columns, a.constraints + (Constraint("fk_a_b", FOREIGN_KEY, ("b_id",), "b", ("id",)),))
        cyclic = build_schema([a, schema.table("b"), schema.table("users")], schema.indexes)
        plan = plan_migration(cyclic, BASE)
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE a DROP CONSTRAINT fk_a_b;", "DROP TABLE b;", "DROP TABLE a;"),
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("VARCHAR(100)", "VARCHAR(50)")
        plan = plan_migration(BASE, target)
        op = op_for(plan, ALTER_COLUMN_TYPE, "email")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertIsNone(op.rollback_sql)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);",))

    def test_cross_family_type_change_is_destructive(self) -> None:
        target = BASE.replace("legacy TEXT", "legacy INTEGER")
        op = op_for(plan_migration(BASE, target), ALTER_COLUMN_TYPE, "legacy")
        self.assertEqual(op.risk, DESTRUCTIVE)

    def test_blocks_destructive_plans_when_requested(self) -> None:
        target = BASE.replace(",\n    legacy TEXT", "")
        with self.assertRaises(MigrationBlockedError) as ctx:
            plan_migration(BASE, target, allow_destructive=False)
        self.assertEqual([op.kind for op in ctx.exception.operations], [DROP_COLUMN])
        self.assertIn("drop_column users.legacy", str(ctx.exception))
        safe_target = BASE.replace("legacy TEXT", "legacy TEXT, extra TEXT")
        self.assertEqual(plan_migration(BASE, safe_target, allow_destructive=False).risk, SAFE)


class TestIndexRebuilds(unittest.TestCase):
    def test_index_column_change_rebuilds(self) -> None:
        target = BASE.replace("ON users (email)", "ON users (email, age)")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [REBUILD_INDEX])
        op = plan.operations[0]
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX idx_users_email;", "CREATE INDEX idx_users_email ON users (email, age);"),
        )
        self.assertEqual(
            op.rollback_sql,
            ("DROP INDEX idx_users_email;", "CREATE INDEX idx_users_email ON users (email);"),
        )
        self.assertIn("columns (email) -> (email, age)", op.reason)

    def test_uniqueness_change_rebuilds(self) -> None:
        target = BASE.replace("CREATE INDEX", "CREATE UNIQUE INDEX")
        op = op_for(plan_migration(BASE, target), REBUILD_INDEX, "idx_users_email")
        self.assertEqual(op.forward_sql[1], "CREATE UNIQUE INDEX idx_users_email ON users (email);")
        self.assertIn("unique", op.reason)

    def test_rebuild_runs_after_new_column_and_before_column_drop(self) -> None:
        target = """
        CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE,
                            age SMALLINT DEFAULT -1, tenant INT);
        CREATE INDEX idx_users_email ON users (tenant, email);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [ADD_COLUMN, REBUILD_INDEX, DROP_COLUMN])

    def test_dropped_index_is_safe_and_reversible(self) -> None:
        target = BASE.replace("CREATE INDEX idx_users_email ON users (email);", "")
        plan = plan_migration(BASE, target)
        op = op_for(plan, DROP_INDEX, "idx_users_email")
        self.assertEqual(op.risk, SAFE)
        self.assertEqual(op.rollback_sql, ("CREATE INDEX idx_users_email ON users (email);",))

    def test_changed_constraint_is_dropped_then_added(self) -> None:
        base = BASE.replace("legacy TEXT", "legacy TEXT, CONSTRAINT age_ck CHECK (age > 0)")
        target = BASE.replace("legacy TEXT", "legacy TEXT, CONSTRAINT age_ck CHECK (age >= 0)")
        plan = plan_migration(base, target)
        self.assertEqual(kinds(plan), [DROP_CONSTRAINT, ADD_CONSTRAINT])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users DROP CONSTRAINT age_ck;",
                "ALTER TABLE users ADD CONSTRAINT age_ck CHECK (age >= 0);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users DROP CONSTRAINT age_ck;",
                "ALTER TABLE users ADD CONSTRAINT age_ck CHECK (age > 0);",
            ),
        )


class TestRollbackGeneration(unittest.TestCase):
    def test_widening_type_change_is_reversible_lock_warning(self) -> None:
        target = BASE.replace("VARCHAR(100)", "VARCHAR(255)").replace("SMALLINT", "BIGINT")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [ALTER_COLUMN_TYPE, ALTER_COLUMN_TYPE])
        self.assertTrue(all(op.risk == LOCK_WARNING for op in plan.operations))
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users ALTER COLUMN age TYPE SMALLINT;",
            ),
        )

    def test_nullability_and_default_changes(self) -> None:
        target = BASE.replace("age SMALLINT DEFAULT -1", "age SMALLINT DEFAULT 18 NOT NULL").replace(
            "email VARCHAR(100) NOT NULL", "email VARCHAR(100)"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan), [ALTER_COLUMN_NULLABILITY, ALTER_COLUMN_NULLABILITY, ALTER_COLUMN_DEFAULT]
        )
        self.assertEqual(op_for(plan, ALTER_COLUMN_NULLABILITY, "age").risk, LOCK_WARNING)
        self.assertEqual(op_for(plan, ALTER_COLUMN_NULLABILITY, "email").risk, SAFE)
        self.assertEqual(op_for(plan, ALTER_COLUMN_DEFAULT, "age").risk, SAFE)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ALTER COLUMN age SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN age SET DEFAULT 18;",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN age SET DEFAULT -1;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN age DROP NOT NULL;",
            ),
        )

    def test_dropped_default_rolls_back_to_old_default(self) -> None:
        target = BASE.replace(" DEFAULT -1", "")
        op = op_for(plan_migration(BASE, target), ALTER_COLUMN_DEFAULT, "age")
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN age DROP DEFAULT;",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users ALTER COLUMN age SET DEFAULT -1;",))

    def test_rollback_reverses_full_additive_plan(self) -> None:
        target = BASE.replace("legacy TEXT", "legacy TEXT, nickname TEXT") + """
        CREATE TABLE teams (id INT PRIMARY KEY, owner_id INT REFERENCES users (id));
        CREATE INDEX idx_teams_owner ON teams (owner_id);
        """
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_fully_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE teams DROP CONSTRAINT fk_teams_owner_id;",
                "DROP INDEX idx_teams_owner;",
                "ALTER TABLE users DROP COLUMN nickname;",
                "DROP TABLE teams;",
            ),
        )
        self.assertEqual(plan.rollback_script(), "\n".join(plan.rollback_sql) + "\n")
        # The reverse plan drops the same objects; the new table's index and
        # foreign key vanish together with the table itself.
        reverse = plan_migration(target, BASE)
        self.assertEqual([op.kind for op in reverse.operations], [DROP_COLUMN, DROP_TABLE])

    def test_mixed_plan_rolls_back_only_lossless_operations(self) -> None:
        target = BASE.replace("legacy TEXT", "nickname TEXT")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [ADD_COLUMN, DROP_COLUMN])
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertEqual([op.name for op in plan.irreversible_operations], ["legacy"])
        data = plan.to_dict()
        self.assertEqual(data["risk"], DESTRUCTIVE)
        self.assertFalse(data["fully_reversible"])
        self.assertIsNone(data["operations"][1]["rollback_sql"])


class TestRiskClassification(unittest.TestCase):
    def test_every_operation_has_known_risk_and_phase_order(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email VARCHAR(10) UNIQUE, nickname TEXT NOT NULL);
        CREATE UNIQUE INDEX idx_users_email ON users (email);
        CREATE TABLE teams (id INT PRIMARY KEY);
        """
        plan = plan_migration(BASE + "CREATE TABLE gone (x INT);", target)
        self.assertTrue(all(op.risk in RISK_LEVELS for op in plan.operations))
        phases = [PHASES.index(op.kind) for op in plan.operations]
        self.assertEqual(phases, sorted(phases))
        self.assertEqual(plan.risk, DESTRUCTIVE)
        self.assertEqual(
            {op.kind for op in plan.operations_by_risk(DESTRUCTIVE)},
            {ALTER_COLUMN_TYPE, DROP_COLUMN, DROP_TABLE},
        )
        with self.assertRaises(ValueError):
            plan.operations_by_risk("unknown")

    def test_classify_type_change(self) -> None:
        cases = {
            ("INTEGER", "BIGINT"): "widening",
            ("BIGINT", "INTEGER"): "lossy",
            ("VARCHAR(10)", "VARCHAR(20)"): "widening",
            ("VARCHAR(10)", "TEXT"): "widening",
            ("TEXT", "VARCHAR(10)"): "lossy",
            ("NUMERIC(10,2)", "NUMERIC(12,2)"): "widening",
            ("NUMERIC(10,2)", "NUMERIC(10,3)"): "lossy",
            ("INTEGER", "NUMERIC(12,2)"): "widening",
            ("REAL", "DOUBLE PRECISION"): "widening",
            ("TEXT", "INTEGER"): "lossy",
            ("TEXT", "TEXT"): "same",
        }
        for (old, new), expected in cases.items():
            with self.subTest(old=old, new=new):
                self.assertEqual(classify_type_change(old, new), expected)

    def test_rejects_non_schema_inputs(self) -> None:
        with self.assertRaises(TypeError):
            plan_migration(42, BASE)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
