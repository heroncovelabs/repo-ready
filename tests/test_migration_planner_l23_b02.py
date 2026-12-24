import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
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
    parse_schema,
    quote_ident,
)

USERS = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    name TEXT
);
CREATE INDEX users_name_idx ON users (name);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.subject) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_constraints_and_indexes(self) -> None:
        schema = parse_schema(
            USERS
            + """
            CREATE TABLE IF NOT EXISTS "Orders" (
                id BIGINT,
                user_id INTEGER CONSTRAINT orders_owner REFERENCES users (id) ON DELETE CASCADE,
                total DECIMAL(10,2) DEFAULT 0 CHECK (total >= 0),
                PRIMARY KEY (id)
            );
            CREATE UNIQUE INDEX IF NOT EXISTS orders_user_idx ON "Orders" (user_id, id);
            """
        )
        self.assertEqual(schema.table_names, ("orders", "users"))
        orders = schema.table("orders")
        assert orders is not None
        self.assertEqual(
            orders.columns,
            (
                Column("id", "BIGINT", nullable=False),
                Column("user_id", "INTEGER"),
                Column("total", "NUMERIC(10, 2)", default="0"),
            ),
        )
        self.assertEqual(
            orders.constraints,
            (
                Constraint("orders_pkey", PRIMARY_KEY, ("id",)),
                Constraint("orders_total_check", CHECK, ("total",), expression="total >= 0"),
                Constraint(
                    "orders_owner",
                    FOREIGN_KEY,
                    ("user_id",),
                    "users",
                    ("id",),
                    actions="ON DELETE CASCADE",
                ),
            ),
        )
        self.assertEqual(orders.indexes, (Index("orders_user_idx", "orders", ("user_id", "id"), True),))
        users = schema.table("users")
        assert users is not None
        self.assertIn(Constraint("users_email_key", UNIQUE, ("email",)), users.constraints)
        self.assertEqual([ix.name for ix in schema.indexes], ["orders_user_idx", "users_name_idx"])

    def test_normalizes_equivalent_spellings(self) -> None:
        loose = parse_schema(
            "create table T (ID int primary key, flag bool default null, /* c */ n character varying(5));"
        )
        strict = parse_schema(
            "CREATE TABLE t (id INTEGER NOT NULL, flag BOOLEAN, n VARCHAR(5), PRIMARY KEY (id))"
        )
        self.assertEqual(loose, strict)

    def test_foreign_key_without_columns_targets_primary_key(self) -> None:
        schema = parse_schema(
            "CREATE TABLE a (id INT REFERENCES b); CREATE TABLE b (code TEXT PRIMARY KEY);"
        )
        table = schema.table("a")
        assert table is not None
        self.assertEqual(table.foreign_keys[0].ref_columns, ("code",))

    def test_unnamed_constraint_names_do_not_collide(self) -> None:
        schema = parse_schema("CREATE TABLE t (a INT, CHECK (a > 0), CHECK (a < 9))")
        table = schema.table("t")
        assert table is not None
        self.assertEqual([c.name for c in table.constraints], ["t_check", "t_check1"])

    def test_create_sql_round_trips(self) -> None:
        schema = parse_schema(USERS)
        table = schema.table("users")
        assert table is not None
        sql = table.create_sql() + ";" + "".join(f"{ix.create_sql()};" for ix in table.indexes)
        self.assertEqual(parse_schema(sql), schema)

    def test_quote_ident_only_when_needed(self) -> None:
        self.assertEqual(quote_ident("users"), "users")
        self.assertEqual(quote_ident("order"), '"order"')
        self.assertEqual(quote_ident("my col"), '"my col"')

    def test_rejects_unsupported_syntax(self) -> None:
        for sql in (
            "ALTER TABLE t ADD COLUMN a INT",
            "CREATE TABLE t (a INT COLLATE x)",
            "CREATE TABLE t (a INT",
            "CREATE TABLE t (a INT) WITHOUT ROWID",
            "CREATE TABLE t (a VARCHAR(x))",
            "CREATE TABLE t (a INT DEFAULT 'unterminated)",
        ):
            with self.subTest(sql=sql), self.assertRaises(SchemaParseError):
                parse_schema(sql)


class TestValidation(unittest.TestCase):
    def assert_invalid(self, sql: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(sql)
        self.assertEqual(ctx.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assert_invalid('CREATE TABLE t (a INT, "A" TEXT)', "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assert_invalid(
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);",
            "duplicate_index",
        )
        self.assert_invalid(
            "CREATE TABLE t (a INT CONSTRAINT c UNIQUE, b INT CONSTRAINT c UNIQUE)",
            "duplicate_constraint",
        )

    def test_unknown_columns_and_tables(self) -> None:
        self.assert_invalid("CREATE TABLE t (a INT, PRIMARY KEY (b))", "unknown_column")
        self.assert_invalid("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assert_invalid("CREATE TABLE t (a INT); CREATE INDEX i ON u (a);", "unknown_table")
        self.assert_invalid("CREATE TABLE t (a INT PRIMARY KEY, PRIMARY KEY (a))", "duplicate_primary_key")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE t (a INT REFERENCES missing (id))",
            "unknown column": "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES u (nope))",
            "no primary key": "CREATE TABLE u (id INT); CREATE TABLE t (a INT REFERENCES u)",
            "not unique": "CREATE TABLE u (id INT PRIMARY KEY, x INT); CREATE TABLE t (a INT REFERENCES u (x))",
            "arity": (
                "CREATE TABLE u (id INT PRIMARY KEY); "
                "CREATE TABLE t (a INT, b INT, FOREIGN KEY (a, b) REFERENCES u (id))"
            ),
        }
        for label, sql in cases.items():
            with self.subTest(label):
                self.assert_invalid(sql, "invalid_foreign_key")

    def test_unique_index_backs_foreign_key(self) -> None:
        parse_schema(
            "CREATE TABLE u (id INT, x INT); CREATE UNIQUE INDEX ux ON u (x);"
            "CREATE TABLE t (a INT REFERENCES u (x));"
        )

    def test_planner_fails_closed_on_hand_built_schemas(self) -> None:
        bad = Schema((Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(Schema(), bad)
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError) as ctx:
            diff_schemas("CREATE TABLE t (a INT REFERENCES gone (id))", "")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")


class TestDiff(unittest.TestCase):
    def test_identical_schemas_produce_empty_diff_and_plan(self) -> None:
        self.assertTrue(diff_schemas(USERS, USERS).is_empty)
        plan = plan_migration(USERS, USERS)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.is_reversible)

    def test_detects_table_column_and_index_changes(self) -> None:
        target = """
        CREATE TABLE users (id INT PRIMARY KEY, email TEXT NOT NULL UNIQUE, age INT);
        CREATE INDEX users_name_idx ON users (email);
        CREATE INDEX users_age_idx ON users (age);
        CREATE TABLE tags (id INT PRIMARY KEY);
        """
        diff = diff_schemas(USERS, target)
        self.assertEqual([t.name for t in diff.added_tables], ["tags"])
        self.assertEqual(diff.dropped_tables, ())
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "age")])
        self.assertEqual([(t, c.name) for t, c in diff.dropped_columns], [("users", "name")])
        self.assertEqual(
            [(c.before.data_type, c.after.data_type) for c in diff.changed_columns],
            [("VARCHAR(100)", "TEXT")],
        )
        self.assertEqual([ix.name for ix in diff.added_indexes], ["users_age_idx"])
        self.assertEqual([c.after.columns for c in diff.changed_indexes], [("email",)])
        self.assertEqual(diff.dropped_indexes, ())

    def test_diff_and_plan_are_deterministic(self) -> None:
        base = USERS + "CREATE TABLE z (id INT); CREATE TABLE a (id INT);"
        target = "CREATE TABLE b (id INT); CREATE TABLE y (id INT);" + USERS
        self.assertEqual(diff_schemas(base, target), diff_schemas(base, target))
        self.assertEqual(plan_migration(base, target), plan_migration(base, target))
        self.assertEqual(
            kinds(plan_migration(base, target)),
            [
                ("drop_table", "a", "a"),
                ("drop_table", "z", "z"),
                ("create_table", "b", "b"),
                ("create_table", "y", "y"),
            ],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_new_table_with_index_and_nullable_column_is_safe(self) -> None:
        target = (
            USERS.replace("name TEXT", "name TEXT, bio TEXT, score INT NOT NULL DEFAULT 0")
            + """
            CREATE TABLE posts (id INT PRIMARY KEY, author_id INT REFERENCES users (id));
            CREATE INDEX posts_author_idx ON posts (author_id);
            """
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "posts", "posts"),
                ("add_column", "users", "bio"),
                ("add_column", "users", "score"),
                ("create_index", "posts", "posts_author_idx"),
            ],
        )
        self.assertEqual({op.risk for op in plan.operations}, {SAFE})
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE posts (id INTEGER NOT NULL, author_id INTEGER, "
                "CONSTRAINT posts_pkey PRIMARY KEY (id), "
                "CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) REFERENCES users (id))",
                "ALTER TABLE users ADD COLUMN bio TEXT",
                "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0",
                "CREATE INDEX posts_author_idx ON posts (author_id)",
            ),
        )
        self.assertTrue(plan.is_reversible)

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(USERS, USERS.replace("name TEXT", "name TEXT, code TEXT NOT NULL"))
        (op,) = plan.operations
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.rollback_sql, "ALTER TABLE users DROP COLUMN code")

    def test_new_tables_created_in_dependency_order(self) -> None:
        target = """
        CREATE TABLE a_child (id INT PRIMARY KEY, parent INT REFERENCES z_parent (id));
        CREATE TABLE z_parent (id INT PRIMARY KEY);
        """
        self.assertEqual(
            [op.subject for op in plan_migration("", target).operations], ["z_parent", "a_child"]
        )

    def test_foreign_key_cycle_is_deferred_and_safe(self) -> None:
        target = """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
        """
        plan = plan_migration("", target)
        self.assertEqual(
            kinds(plan),
            [("create_table", "a", "a"), ("create_table", "b", "b"), ("add_constraint", "a", "a_b_id_fkey")],
        )
        self.assertNotIn("REFERENCES", plan.forward_sql[0])
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE a DROP CONSTRAINT a_b_id_fkey", "DROP TABLE b", "DROP TABLE a"),
        )

    def test_added_constraints_follow_columns_and_foreign_keys_come_last(self) -> None:
        base = "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (id INT);"
        target = (
            "CREATE TABLE u (id INT PRIMARY KEY);"
            "CREATE TABLE t (id INT, u_id INT REFERENCES u (id), CHECK (id > 0));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("add_column", "t", "u_id"),
                ("add_constraint", "t", "t_check"),
                ("add_constraint", "t", "t_u_id_fkey"),
            ],
        )
        self.assertEqual(
            [op.risk for op in plan.operations], [SAFE, LOCK_WARNING, LOCK_WARNING]
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_without_rollback(self) -> None:
        target = USERS.replace(",\n    name TEXT", "").replace(
            "CREATE INDEX users_name_idx ON users (name);", ""
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "users", "users_name_idx"), ("drop_column", "users", "name")],
        )
        drop = plan.operations[1]
        self.assertEqual(drop.risk, DESTRUCTIVE)
        self.assertEqual(drop.forward_sql, "ALTER TABLE users DROP COLUMN name")
        self.assertIsNone(drop.rollback_sql)
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.irreversible_operations, (drop,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX users_name_idx ON users (name)",))

    def test_table_drops_remove_referencing_tables_first(self) -> None:
        base = USERS + "CREATE TABLE posts (id INT, author INT REFERENCES users (id));"
        plan = plan_migration(base, "CREATE TABLE keep (id INT);")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_table", "posts", "posts"),
                ("drop_table", "users", "users"),
                ("create_table", "keep", "keep"),
            ],
        )
        self.assertEqual(
            [op.risk for op in plan.operations], [DESTRUCTIVE, DESTRUCTIVE, SAFE]
        )
        self.assertEqual(plan.rollback_sql, ("DROP TABLE keep",))

    def test_dropping_cyclic_tables_breaks_the_cycle_first(self) -> None:
        base = """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
        """
        plan = plan_migration(base, "")
        self.assertEqual(
            plan.forward_sql,
            ("ALTER TABLE b DROP CONSTRAINT b_a_id_fkey", "DROP TABLE a", "DROP TABLE b"),
        )
        self.assertEqual({op.risk for op in plan.operations}, {DESTRUCTIVE})

    def test_foreign_key_dropped_before_referenced_key(self) -> None:
        base = USERS + "CREATE TABLE posts (id INT, email VARCHAR(100) REFERENCES users (email));"
        target = (
            USERS.replace("NOT NULL UNIQUE", "NOT NULL")
            + "CREATE TABLE posts (id INT, email VARCHAR(100));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "posts", "posts_email_fkey"),
                ("drop_constraint", "users", "users_email_key"),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email)",
                "ALTER TABLE posts ADD CONSTRAINT posts_email_fkey FOREIGN KEY (email) REFERENCES users (email)",
            ),
        )

    def test_type_narrowing_is_destructive_and_widening_is_reversible(self) -> None:
        cases = [
            ("VARCHAR(100)", "VARCHAR(200)", LOCK_WARNING),
            ("VARCHAR(100)", "TEXT", LOCK_WARNING),
            ("SMALLINT", "BIGINT", LOCK_WARNING),
            ("NUMERIC(8, 2)", "NUMERIC(10, 3)", LOCK_WARNING),
            ("REAL", "DOUBLE PRECISION", LOCK_WARNING),
            ("VARCHAR(100)", "VARCHAR(10)", DESTRUCTIVE),
            ("TEXT", "VARCHAR(10)", DESTRUCTIVE),
            ("BIGINT", "INTEGER", DESTRUCTIVE),
            ("NUMERIC(8, 2)", "NUMERIC(8, 3)", DESTRUCTIVE),
            ("TEXT", "INTEGER", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                (op,) = plan_migration(
                    f"CREATE TABLE t (c {old})", f"CREATE TABLE t (c {new})"
                ).operations
                self.assertEqual(op.kind, "alter_column_type")
                self.assertEqual(op.risk, risk)
                self.assertEqual(op.forward_sql, f"ALTER TABLE t ALTER COLUMN c TYPE {new}")
                expected = None if risk == DESTRUCTIVE else f"ALTER TABLE t ALTER COLUMN c TYPE {old}"
                self.assertEqual(op.rollback_sql, expected)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = USERS.replace("CREATE INDEX users_name_idx ON users (name)",
                               "CREATE UNIQUE INDEX users_name_idx ON users (name, email)")
        plan = plan_migration(USERS, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "users", "users_name_idx"), ("create_index", "users", "users_name_idx")],
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertTrue(all("rebuilds" in op.reason for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "DROP INDEX users_name_idx",
                "CREATE UNIQUE INDEX users_name_idx ON users (name, email)",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_name_idx", "CREATE INDEX users_name_idx ON users (name)"),
        )

    def test_index_added_and_dropped_on_existing_table(self) -> None:
        target = USERS.replace("users_name_idx ON users (name)", "users_email_idx ON users (email)")
        plan = plan_migration(USERS, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "users", "users_name_idx"), ("create_index", "users", "users_email_idx")],
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertNotIn("rebuilds", plan.operations[0].reason)


class TestRollback(unittest.TestCase):
    def test_nullability_and_default_changes_round_trip(self) -> None:
        base = "CREATE TABLE t (a INT NOT NULL, b TEXT DEFAULT 'x')"
        target = "CREATE TABLE t (a INT DEFAULT 1, b TEXT NOT NULL)"
        plan = plan_migration(base, target)
        self.assertEqual(
            [(op.kind, op.subject, op.risk) for op in plan.operations],
            [
                ("alter_column_nullability", "a", SAFE),
                ("alter_column_default", "a", SAFE),
                ("alter_column_nullability", "b", LOCK_WARNING),
                ("alter_column_default", "b", SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_script(),
            "ALTER TABLE t ALTER COLUMN a DROP NOT NULL;\n"
            "ALTER TABLE t ALTER COLUMN a SET DEFAULT 1;\n"
            "ALTER TABLE t ALTER COLUMN b SET NOT NULL;\n"
            "ALTER TABLE t ALTER COLUMN b DROP DEFAULT;\n",
        )
        self.assertEqual(
            plan.rollback_script(),
            "ALTER TABLE t ALTER COLUMN b SET DEFAULT 'x';\n"
            "ALTER TABLE t ALTER COLUMN b DROP NOT NULL;\n"
            "ALTER TABLE t ALTER COLUMN a DROP DEFAULT;\n"
            "ALTER TABLE t ALTER COLUMN a SET NOT NULL;\n",
        )
        self.assertTrue(plan.is_reversible)

    def test_rollback_of_full_plan_matches_reverse_plan_for_lossless_changes(self) -> None:
        target = (
            USERS.replace("name TEXT", "name TEXT, bio TEXT")
            + "CREATE TABLE tags (id INT PRIMARY KEY); CREATE INDEX tags_id_idx ON tags (id);"
        )
        plan = plan_migration(USERS, target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX tags_id_idx",
                "ALTER TABLE users DROP COLUMN bio",
                "DROP TABLE tags",
            ),
        )

    def test_risk_helpers(self) -> None:
        self.assertEqual(RISK_LEVELS, (SAFE, LOCK_WARNING, DESTRUCTIVE))
        plan = plan_migration(USERS, "CREATE TABLE users (id INT PRIMARY KEY, email TEXT NOT NULL UNIQUE)")
        self.assertEqual(
            [op.subject for op in plan.operations_with_risk(DESTRUCTIVE)], ["name"]
        )
        self.assertEqual(
            [op.subject for op in plan.operations_with_risk(LOCK_WARNING)],
            ["users_name_idx", "email"],
        )
        self.assertEqual(plan.operations_with_risk(SAFE), ())


if __name__ == "__main__":
    unittest.main()
