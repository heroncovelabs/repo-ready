import unittest

from repo_ready.migration_planner_l23_c02 import (
    ADD_COLUMN,
    ADD_CONSTRAINT,
    ALTER_COLUMN_TYPE,
    CREATE_INDEX,
    CREATE_TABLE,
    DESTRUCTIVE,
    DROP_COLUMN,
    DROP_CONSTRAINT,
    DROP_INDEX,
    DROP_NOT_NULL,
    DROP_TABLE,
    LOCK_WARNING,
    REBUILD_INDEX,
    RISK_LEVELS,
    SAFE,
    SET_DEFAULT,
    SET_NOT_NULL,
    TYPE,
    diff_schemas,
    is_lossless_type_change,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    DUPLICATE_COLUMN,
    DUPLICATE_CONSTRAINT,
    DUPLICATE_INDEX,
    DUPLICATE_PRIMARY_KEY,
    DUPLICATE_TABLE,
    FOREIGN_KEY,
    INVALID_FOREIGN_KEY,
    PARSE_ERROR,
    PRIMARY_KEY,
    UNIQUE,
    UNKNOWN_COLUMN,
    UNKNOWN_TABLE,
    Column,
    DDLParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_schema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email varchar(100) NOT NULL UNIQUE
);
CREATE INDEX users_email_idx ON users (email);
"""


def kinds(plan):
    return [(op.kind, op.table, op.name) for op in plan.operations]


def op_named(plan, kind, name):
    matches = [op for op in plan.operations if op.kind == kind and op.name == name]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} {name}, got {kinds(plan)}")
    return matches[0]


class TestParser(unittest.TestCase):
    def test_normalizes_names_types_and_constraints(self):
        schema = parse_schema(
            """
            -- comment
            CREATE TABLE IF NOT EXISTS Accounts (
                ID int,
                "DisplayName" character varying ( 64 ) NULL,
                balance decimal(10, 2) DEFAULT 0 NOT NULL,
                active BOOL DEFAULT TRUE,
                /* table constraints */
                CONSTRAINT accounts_pk PRIMARY KEY (id),
                CHECK (balance >= 0)
            );
            """
        )
        table = schema.table("accounts")
        self.assertIsNotNone(table)
        self.assertEqual(table.column_names, ("id", "DisplayName", "balance", "active"))
        self.assertEqual(table.column("id"), Column("id", "INTEGER", False, None))
        self.assertEqual(table.column("DisplayName").data_type, "VARCHAR(64)")
        self.assertEqual(table.column("balance"), Column("balance", "NUMERIC(10,2)", False, "0"))
        self.assertEqual(table.column("active").default, "TRUE")
        self.assertEqual(table.primary_key.name, "accounts_pk")
        self.assertEqual([c.name for c in table.constraints], ["accounts_check", "accounts_pk"])
        self.assertEqual(table.constraint("accounts_check").expression, "balance >= 0")

    def test_inline_constraints_get_deterministic_names(self):
        schema = parse_schema(
            "CREATE TABLE a (id integer primary key);"
            "CREATE TABLE b (id int PRIMARY KEY, a_id int REFERENCES a ON DELETE CASCADE,"
            " code text UNIQUE);"
        )
        table = schema.table("b")
        self.assertEqual(
            [(c.name, c.kind) for c in table.constraints],
            [("b_a_id_fkey", FOREIGN_KEY), ("b_code_key", UNIQUE), ("b_pkey", PRIMARY_KEY)],
        )
        fk = table.constraint("b_a_id_fkey")
        self.assertEqual((fk.ref_table, fk.ref_columns, fk.on_delete), ("a", ("id",), "CASCADE"))

    def test_indexes_parsed(self):
        schema = parse_schema(
            BASE + "CREATE UNIQUE INDEX IF NOT EXISTS u2 ON users USING btree (email DESC, id)"
            " WHERE id > 10;"
        )
        idx = schema.index("u2")
        self.assertEqual(idx, Index("u2", "users", ("email DESC", "id"), True, "btree", "id > 10"))
        self.assertEqual(idx.column_names, ("email", "id"))
        self.assertEqual([i.name for i in schema.indexes_for("users")], ["u2", "users_email_idx"])

    def test_order_independent_and_round_trips(self):
        one = parse_schema(
            "CREATE TABLE b (id int primary key); CREATE TABLE a (x text, y int);"
            "CREATE INDEX z ON a (x); CREATE INDEX y ON b (id);"
        )
        two = parse_schema(
            "CREATE INDEX y ON b (id); CREATE TABLE a (x TEXT, y INTEGER);"
            "CREATE INDEX z ON a (x); CREATE TABLE b (id INT, PRIMARY KEY (id));"
        )
        self.assertEqual(one, two)
        self.assertEqual(one.table_names, ("a", "b"))
        self.assertEqual(parse_schema(one.to_sql()), one)

    def test_primary_key_columns_become_not_null(self):
        schema = parse_schema("CREATE TABLE t (a int, b int NULL, PRIMARY KEY (a, b));")
        self.assertFalse(schema.table("t").column("a").nullable)
        self.assertFalse(schema.table("t").column("b").nullable)

    def test_normalize_type(self):
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("double   precision"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("varchar ( 255 )"), "VARCHAR(255)")
        self.assertEqual(normalize_type("timestamp with time zone"), "TIMESTAMPTZ")


class TestValidation(unittest.TestCase):
    def assertCode(self, code, ddl):
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        return ctx.exception

    def test_duplicate_table(self):
        err = self.assertCode(DUPLICATE_TABLE, "CREATE TABLE t (a int); CREATE TABLE T (b int);")
        self.assertEqual(err.table, "t")

    def test_duplicate_column_case_insensitive(self):
        self.assertCode(DUPLICATE_COLUMN, "CREATE TABLE t (a int, A text);")

    def test_duplicate_index_and_constraint(self):
        self.assertCode(DUPLICATE_INDEX, "CREATE TABLE t (a int); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);")
        self.assertCode(
            DUPLICATE_CONSTRAINT,
            "CREATE TABLE t (a int, CONSTRAINT c UNIQUE (a), CONSTRAINT c CHECK (a > 0));",
        )
        self.assertCode(DUPLICATE_PRIMARY_KEY, "CREATE TABLE t (a int PRIMARY KEY, b int PRIMARY KEY);")

    def test_invalid_foreign_key_targets(self):
        self.assertCode(INVALID_FOREIGN_KEY, "CREATE TABLE t (a int REFERENCES missing (id));")
        self.assertCode(
            INVALID_FOREIGN_KEY,
            "CREATE TABLE p (id int PRIMARY KEY); CREATE TABLE t (a int REFERENCES p (nope));",
        )
        self.assertCode(
            INVALID_FOREIGN_KEY,
            "CREATE TABLE p (id int); CREATE TABLE t (a int REFERENCES p);",
        )
        self.assertCode(
            INVALID_FOREIGN_KEY,
            "CREATE TABLE p (id int, k int); CREATE TABLE t (a int, FOREIGN KEY (a) REFERENCES p (id, k));",
        )

    def test_unknown_columns_and_tables(self):
        self.assertCode(UNKNOWN_COLUMN, "CREATE TABLE t (a int, UNIQUE (b));")
        self.assertCode(UNKNOWN_COLUMN, "CREATE TABLE t (a int); CREATE INDEX i ON t (b);")
        self.assertCode(UNKNOWN_TABLE, "CREATE INDEX i ON nowhere (b);")

    def test_parse_errors_fail_closed(self):
        for ddl in (
            "DROP TABLE t;",
            "CREATE TABLE t (a int",
            "CREATE TABLE t (a);",
            "CREATE TABLE t (a int) ENGINE=InnoDB;",
            "CREATE TABLE t (a int COLLATE de);",
            "CREATE INDEX ON t (a);",
            "CREATE TABLE t (a int @);",
        ):
            with self.subTest(ddl=ddl):
                with self.assertRaises(DDLParseError) as ctx:
                    parse_schema(ddl)
                self.assertEqual(ctx.exception.code, PARSE_ERROR)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_hand_built_schema_is_validated(self):
        bad = Schema((Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "TEXT"),))))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(bad, bad)
        self.assertEqual(ctx.exception.code, DUPLICATE_TABLE)
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))])
        self.assertEqual(ctx.exception.code, DUPLICATE_COLUMN)

    def test_invalid_target_blocks_planning(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, "CREATE TABLE users (id int, team_id int REFERENCES teams (id));")
        self.assertEqual(ctx.exception.code, INVALID_FOREIGN_KEY)

    def test_rejects_non_schema_input(self):
        with self.assertRaises(TypeError):
            plan_migration(None, BASE)


class TestDiff(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self):
        diff = diff_schemas(BASE, BASE.lower())
        self.assertTrue(diff.is_empty)
        plan = plan_migration(BASE, BASE)
        self.assertTrue(plan.is_empty)
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.forward_sql, ())
        self.assertTrue(plan.is_reversible)

    def test_detects_every_change_category(self):
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email varchar(100), nickname text);
        CREATE UNIQUE INDEX users_email_idx ON users (email);
        CREATE INDEX users_nick_idx ON users (nickname);
        CREATE TABLE teams (id int PRIMARY KEY);
        """
        diff = diff_schemas(BASE, target)
        self.assertEqual([t.name for t in diff.added_tables], ["teams"])
        self.assertEqual(diff.dropped_tables, ())
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "nickname")])
        self.assertEqual(
            [(c.column, c.attribute, c.old, c.new) for c in diff.column_changes],
            [("email", "nullable", False, True), ("id", "type", "INTEGER", "BIGINT")],
        )
        self.assertEqual([c.column for c in diff.type_changes], ["id"])
        self.assertEqual([i.name for i in diff.added_indexes], ["users_nick_idx"])
        self.assertEqual([(a.unique, b.unique) for a, b in diff.changed_indexes], [(False, True)])
        self.assertEqual([c.name for _, c in diff.dropped_constraints], ["users_email_key"])
        self.assertEqual(diff.added_constraints, ())

    def test_dropped_table_carries_its_indexes(self):
        diff = diff_schemas(BASE + "CREATE TABLE logs (id int); CREATE INDEX logs_idx ON logs (id);", BASE)
        self.assertEqual([t.name for t in diff.dropped_tables], ["logs"])
        self.assertEqual(diff.dropped_indexes, ())

    def test_diff_is_deterministic(self):
        target_a = "CREATE TABLE z (a int); CREATE TABLE y (b int); " + BASE
        target_b = BASE + " CREATE TABLE y (b int); CREATE TABLE z (a int);"
        self.assertEqual(plan_migration(BASE, target_a), plan_migration(BASE, target_b))
        self.assertEqual(diff_schemas(BASE, target_a), diff_schemas(parse_schema(BASE), parse_schema(target_b)))


class TestAdditiveChanges(unittest.TestCase):
    def test_create_table_with_foreign_keys_and_indexes(self):
        target = BASE + """
        CREATE TABLE posts (
            id serial PRIMARY KEY,
            author_id int NOT NULL REFERENCES users (id),
            parent_id int REFERENCES posts (id)
        );
        CREATE INDEX posts_author_idx ON posts (author_id);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                (CREATE_TABLE, "posts", "posts"),
                (CREATE_INDEX, "posts", "posts_author_idx"),
                (ADD_CONSTRAINT, "posts", "posts_author_id_fkey"),
                (ADD_CONSTRAINT, "posts", "posts_parent_id_fkey"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        create = plan.operations[0]
        self.assertEqual(
            create.forward_sql,
            ("CREATE TABLE posts (id SERIAL NOT NULL, author_id INTEGER NOT NULL, parent_id INTEGER, "
             "CONSTRAINT posts_pkey PRIMARY KEY (id));",),
        )
        self.assertNotIn("REFERENCES", create.forward_sql[0])
        self.assertEqual(
            plan.operations[2].forward_sql,
            ("ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) REFERENCES users (id);",),
        )
        self.assertTrue(plan.is_reversible)
        self.assertEqual(plan.max_risk, SAFE)

    def test_add_columns_risk(self):
        target = """
        CREATE TABLE users (
            id INT PRIMARY KEY, email varchar(100) NOT NULL UNIQUE,
            bio text, score int NOT NULL DEFAULT 0, tenant int NOT NULL
        );
        CREATE INDEX users_email_idx ON users (email);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual([op.name for op in plan.operations], ["bio", "score", "tenant"])
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE, LOCK_WARNING])
        self.assertEqual(
            plan.operations[1].forward_sql,
            ("ALTER TABLE users ADD COLUMN score INTEGER DEFAULT 0 NOT NULL;",),
        )
        self.assertEqual(plan.operations[2].rollback_sql, ("ALTER TABLE users DROP COLUMN tenant;",))
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_add_constraint_to_existing_table_is_lock_warning(self):
        base = "CREATE TABLE teams (id int PRIMARY KEY); CREATE TABLE users (id int, team_id int);"
        target = (
            "CREATE TABLE teams (id int PRIMARY KEY);"
            "CREATE TABLE users (id int PRIMARY KEY, team_id int REFERENCES teams, CHECK (id > 0));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            [(op.kind, op.name) for op in plan.operations],
            [
                (SET_NOT_NULL, "id"),
                (ADD_CONSTRAINT, "users_check"),
                (ADD_CONSTRAINT, "users_pkey"),
                (ADD_CONSTRAINT, "users_team_id_fkey"),
            ],
        )
        self.assertTrue(all(op.risk == LOCK_WARNING for op in plan.operations))
        # Primary key (and its NOT NULL) exist before the foreign key.
        self.assertEqual(
            plan.forward_sql[-1],
            "ALTER TABLE users ADD CONSTRAINT users_team_id_fkey FOREIGN KEY (team_id) REFERENCES teams (id);",
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_and_irreversible(self):
        target = "CREATE TABLE users (id INT PRIMARY KEY); "
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                (DROP_CONSTRAINT, "users", "users_email_key"),
                (DROP_INDEX, "users", "users_email_idx"),
                (DROP_COLUMN, "users", "email"),
            ],
        )
        drop = op_named(plan, DROP_COLUMN, "email")
        self.assertEqual(drop.risk, DESTRUCTIVE)
        self.assertEqual(drop.forward_sql, ("ALTER TABLE users DROP COLUMN email;",))
        self.assertIsNone(drop.rollback_sql)
        self.assertFalse(drop.reversible)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.irreversible_operations, (drop,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertEqual(plan.risk_counts, {SAFE: 1, LOCK_WARNING: 1, DESTRUCTIVE: 1})
        self.assertEqual(plan.operations_with_risk(DESTRUCTIVE), (drop,))

    def test_drop_tables_in_dependency_order(self):
        base = BASE + """
        CREATE TABLE orders (id int PRIMARY KEY, user_id int REFERENCES users);
        CREATE TABLE items (id int PRIMARY KEY, order_id int REFERENCES orders);
        CREATE TABLE audit (id int);
        """
        plan = plan_migration(base, BASE)
        self.assertEqual(
            [(op.kind, op.name) for op in plan.operations],
            [(DROP_TABLE, "audit"), (DROP_TABLE, "items"), (DROP_TABLE, "orders")],
        )
        self.assertTrue(all(op.risk == DESTRUCTIVE and op.rollback_sql is None for op in plan.operations))
        self.assertEqual(plan.rollback_sql, ())

    def test_drop_table_cycle_breaks_foreign_keys_first(self):
        base = (
            "CREATE TABLE a (id int PRIMARY KEY, b_id int);"
            "CREATE TABLE b (id int PRIMARY KEY, a_id int REFERENCES a);"
        )
        cyclic = (
            "CREATE TABLE a (id int PRIMARY KEY, b_id int REFERENCES b);"
            "CREATE TABLE b (id int PRIMARY KEY, a_id int REFERENCES a);"
        )
        plan = plan_migration(cyclic, "CREATE TABLE keep (id int);")
        self.assertEqual(
            kinds(plan)[:2],
            [(DROP_CONSTRAINT, "a", "a_b_id_fkey"), (DROP_CONSTRAINT, "b", "b_a_id_fkey")],
        )
        self.assertEqual([op.name for op in plan.operations[-2:]], ["a", "b"])
        self.assertEqual(kinds(plan)[2], (CREATE_TABLE, "keep", "keep"))
        self.assertTrue(plan_migration(base, cyclic).is_reversible)

    def test_narrowing_type_is_destructive(self):
        target = BASE.replace("varchar(100)", "varchar(20)")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk, op.rollback_sql), (ALTER_COLUMN_TYPE, DESTRUCTIVE, None))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(20);",))


class TestColumnChanges(unittest.TestCase):
    def test_widening_and_nullability_and_default(self):
        base = "CREATE TABLE t (id int, name varchar(10) NOT NULL, flag boolean, n int DEFAULT 1);"
        target = "CREATE TABLE t (id bigint, name text, flag boolean NOT NULL, n int DEFAULT 2);"
        plan = plan_migration(base, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [
                (SET_NOT_NULL, "flag", LOCK_WARNING),
                (ALTER_COLUMN_TYPE, "id", LOCK_WARNING),
                (SET_DEFAULT, "n", SAFE),
                (ALTER_COLUMN_TYPE, "name", LOCK_WARNING),
                (DROP_NOT_NULL, "name", SAFE),
            ],
        )
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t ALTER COLUMN name SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN name TYPE VARCHAR(10);",
                "ALTER TABLE t ALTER COLUMN n SET DEFAULT 1;",
                "ALTER TABLE t ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE t ALTER COLUMN flag DROP NOT NULL;",
            ),
        )

    def test_drop_default_rollback_restores_it(self):
        plan = plan_migration("CREATE TABLE t (a int DEFAULT 5);", "CREATE TABLE t (a int);")
        (op,) = plan.operations
        self.assertEqual(op.forward_sql, ("ALTER TABLE t ALTER COLUMN a DROP DEFAULT;",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE t ALTER COLUMN a SET DEFAULT 5;",))

    def test_lossless_type_rules(self):
        for old, new, expected in (
            ("INTEGER", "BIGINT", True),
            ("BIGINT", "INTEGER", False),
            ("VARCHAR(10)", "VARCHAR(20)", True),
            ("VARCHAR(20)", "VARCHAR(10)", False),
            ("VARCHAR(20)", "TEXT", True),
            ("TEXT", "VARCHAR(20)", False),
            ("NUMERIC(10,2)", "NUMERIC(12,2)", True),
            ("NUMERIC(10,2)", "NUMERIC(10,3)", False),
            ("REAL", "DOUBLE PRECISION", True),
            ("TEXT", "INTEGER", False),
        ):
            with self.subTest(old=old, new=new):
                self.assertEqual(is_lossless_type_change(old, new), expected)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt_with_reversible_rollback(self):
        target = BASE.replace("CREATE INDEX users_email_idx ON users (email)",
                              "CREATE UNIQUE INDEX users_email_idx ON users (email, id)")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), (REBUILD_INDEX, LOCK_WARNING))
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX users_email_idx;", "CREATE UNIQUE INDEX users_email_idx ON users (email, id);"),
        )
        self.assertEqual(
            op.rollback_sql,
            ("DROP INDEX users_email_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )
        self.assertIn("unique", op.reason)

    def test_create_and_drop_index_on_existing_table(self):
        target = BASE.replace("CREATE INDEX users_email_idx ON users (email);",
                              "CREATE INDEX users_id_idx ON users (id DESC);")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.name, op.risk) for op in plan.operations],
            [(DROP_INDEX, "users_email_idx", LOCK_WARNING), (CREATE_INDEX, "users_id_idx", LOCK_WARNING)],
        )
        self.assertEqual(plan.forward_sql[1], "CREATE INDEX users_id_idx ON users (id DESC);")
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_id_idx;", "CREATE INDEX users_email_idx ON users (email);"),
        )

    def test_index_on_new_column_comes_after_column(self):
        target = BASE + "CREATE INDEX users_age_idx ON users (age);"
        target = target.replace("UNIQUE\n);", "UNIQUE, age int\n);")
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], [ADD_COLUMN, CREATE_INDEX])


class TestRollback(unittest.TestCase):
    def test_full_rollback_reverses_forward_order(self):
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email varchar(255) NOT NULL UNIQUE, name text);
        CREATE INDEX users_email_idx ON users (email, name);
        CREATE TABLE teams (id int PRIMARY KEY, owner_id bigint REFERENCES users);
        """
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE teams (id INTEGER NOT NULL, owner_id BIGINT, CONSTRAINT teams_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN name TEXT;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(255);",
                "ALTER TABLE users ALTER COLUMN id TYPE BIGINT;",
                "DROP INDEX users_email_idx;",
                "CREATE INDEX users_email_idx ON users (email, name);",
                "ALTER TABLE teams ADD CONSTRAINT teams_owner_id_fkey FOREIGN KEY (owner_id) REFERENCES users (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE teams DROP CONSTRAINT teams_owner_id_fkey;",
                "DROP INDEX users_email_idx;",
                "CREATE INDEX users_email_idx ON users (email);",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN name;",
                "DROP TABLE teams;",
            ),
        )
        self.assertEqual(plan.render_rollback(), "\n".join(plan.rollback_sql))
        self.assertEqual(plan.render_forward(), "\n".join(plan.forward_sql))

    def test_rollback_applied_returns_to_base(self):
        """Planning target -> base yields the inverse of planning base -> target."""
        target = BASE + "CREATE TABLE extra (id int PRIMARY KEY);"
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(forward.rollback_sql, ("DROP TABLE extra;",))
        self.assertEqual(backward.forward_sql, ("DROP TABLE extra;",))
        self.assertFalse(backward.is_reversible)

    def test_partial_rollback_skips_lossy_operations(self):
        target = "CREATE TABLE users (id INT PRIMARY KEY, x int);"
        plan = plan_migration(BASE, target)
        self.assertFalse(plan.is_reversible)
        self.assertEqual([op.kind for op in plan.irreversible_operations], [DROP_COLUMN])
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users DROP COLUMN x;",
                "CREATE INDEX users_email_idx ON users (email);",
                "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
            ),
        )

    def test_dropped_constraint_rollback_readds_it(self):
        base = "CREATE TABLE p (id int PRIMARY KEY); CREATE TABLE c (id int, p_id int REFERENCES p ON DELETE CASCADE);"
        target = "CREATE TABLE p (id int PRIMARY KEY); CREATE TABLE c (id int, p_id int);"
        (op,) = plan_migration(base, target).operations
        self.assertEqual((op.kind, op.risk), (DROP_CONSTRAINT, SAFE))
        self.assertEqual(
            op.rollback_sql,
            ("ALTER TABLE c ADD CONSTRAINT c_p_id_fkey FOREIGN KEY (p_id) REFERENCES p (id) ON DELETE CASCADE;",),
        )

    def test_every_operation_has_a_known_risk(self):
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, extra text NOT NULL); CREATE TABLE n (a int);"
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.reason)
            self.assertEqual(op.reversible, op.rollback_sql is not None)
            self.assertEqual(op.rollback_sql is None, op.risk == DESTRUCTIVE)
        with self.assertRaises(ValueError):
            plan.operations_with_risk("bogus")


if __name__ == "__main__":
    unittest.main()
