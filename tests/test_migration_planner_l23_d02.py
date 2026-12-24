import unittest

from repo_ready.migration_planner_l23_d02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    PHASES,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_d02 import (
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
    validate_schema,
)

USERS = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email varchar(100) NOT NULL UNIQUE,
    nickname TEXT
);
CREATE INDEX users_nickname_idx ON users (nickname);
"""


def operations(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(step.operation, step.name, step.risk) for step in plan.steps]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_inline_constraints(self) -> None:
        schema = parse_schema(
            """
            -- comment
            CREATE TABLE IF NOT EXISTS "Orders" (
                id integer,
                total decimal( 10 , 2 ) DEFAULT 0 CHECK (total >= 0),
                user_id INT CONSTRAINT orders_user_fk REFERENCES users ON DELETE SET NULL,
                PRIMARY KEY (id)
            );
            CREATE TABLE users (id BIGINT PRIMARY KEY, email CHARACTER VARYING(50) UNIQUE);
            CREATE UNIQUE INDEX orders_total_idx ON orders (total DESC, id);
            """
        )
        self.assertEqual([table.name for table in schema.tables], ["orders", "users"])
        orders = schema.table("orders")
        assert orders is not None
        self.assertEqual(
            orders.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("total", "NUMERIC(10,2)", default="0"),
                Column("user_id", "INTEGER"),
            ),
        )
        self.assertEqual(
            orders.constraints,
            (
                Constraint("orders_check", CHECK, expression="total >= 0"),
                Constraint("orders_pkey", PRIMARY_KEY, ("id",)),
                Constraint("orders_user_fk", FOREIGN_KEY, ("user_id",), "users", ("id",), on_delete="SET NULL"),
            ),
        )
        users = schema.table("users")
        assert users is not None
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(50)"))
        self.assertEqual(
            [(c.name, c.kind) for c in users.constraints],
            [("users_email_key", UNIQUE), ("users_pkey", PRIMARY_KEY)],
        )
        self.assertEqual(schema.indexes, (Index("orders_total_idx", "orders", ("total DESC", "id"), unique=True),))

    def test_default_expressions_are_canonical(self) -> None:
        schema = parse_schema("CREATE TABLE t (a TIMESTAMP DEFAULT NOW( ), b TEXT DEFAULT 'x' NOT NULL);")
        table = schema.table("t")
        assert table is not None
        self.assertEqual(table.column("a"), Column("a", "TIMESTAMP", default="now()"))
        self.assertEqual(table.column("b"), Column("b", "TEXT", nullable=False, default="'x'"))

    def test_parse_is_order_independent(self) -> None:
        first = "CREATE TABLE b (id INT PRIMARY KEY); CREATE TABLE a (id INT PRIMARY KEY);"
        second = "CREATE TABLE a (id INT PRIMARY KEY); CREATE TABLE b (id INT PRIMARY KEY);"
        self.assertEqual(parse_schema(first), parse_schema(second))

    def test_unsupported_and_malformed_sql_raise_parse_error(self) -> None:
        for sql in (
            "CREATE VIEW v AS SELECT 1;",
            "DROP TABLE users;",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT) garbage",
            "CREATE TABLE t (id INT ?);",
        ):
            with self.subTest(sql=sql), self.assertRaises(SchemaParseError):
                parse_schema(sql)

    def test_non_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_schema(b"CREATE TABLE t (id INT);")  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def assertCode(self, sql: str, code: str) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            parse_schema(sql)
        self.assertEqual(caught.exception.code, code)

    def test_duplicate_table(self) -> None:
        self.assertCode("CREATE TABLE t (id INT); CREATE TABLE T (id INT);", "duplicate_table")

    def test_duplicate_column(self) -> None:
        self.assertCode("CREATE TABLE t (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_index_and_constraint(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, b INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (b);", "duplicate_index")
        self.assertCode("CREATE TABLE t (a INT CONSTRAINT c UNIQUE, b INT CONSTRAINT c UNIQUE);", "duplicate_constraint")

    def test_unknown_references(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, UNIQUE (b));", "unknown_column")
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON missing (a);", "unknown_table")
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assertCode("CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b));", "multiple_primary_keys")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE t (a INT REFERENCES missing (id));",
            "unknown column": "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES p (nope));",
            "no primary key": "CREATE TABLE p (id INT); CREATE TABLE t (a INT REFERENCES p);",
            "not unique": "CREATE TABLE p (id INT PRIMARY KEY, x INT); CREATE TABLE t (a INT REFERENCES p (x));",
            "arity": "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE t (a INT, b INT, FOREIGN KEY (a, b) REFERENCES p (id));",
        }
        for label, sql in cases.items():
            with self.subTest(label):
                self.assertCode(sql, "invalid_foreign_key")

    def test_foreign_key_to_unique_index_is_valid(self) -> None:
        schema = parse_schema(
            "CREATE TABLE p (id INT PRIMARY KEY, code TEXT); CREATE UNIQUE INDEX p_code ON p (code);"
            "CREATE TABLE t (c TEXT REFERENCES p (code));"
        )
        self.assertEqual(len(schema.tables), 2)

    def test_hand_built_schema_is_validated(self) -> None:
        table = Table("t", (Column("id", "INTEGER"), Column("id", "TEXT")))
        with self.assertRaises(SchemaValidationError) as caught:
            validate_schema(Schema(tables=(table,)))
        self.assertEqual(caught.exception.code, "duplicate_column")

    def test_planner_fails_closed_on_invalid_inputs(self) -> None:
        with self.assertRaises(SchemaValidationError) as caught:
            plan_migration(USERS, "CREATE TABLE users (id INT); CREATE TABLE users (id INT);")
        self.assertEqual(caught.exception.code, "duplicate_table")
        bad = Schema(tables=(Table("t", (Column("a", "INTEGER"),), (Constraint("fk", FOREIGN_KEY, ("a",), "x", ("id",)),)),))
        with self.assertRaises(SchemaValidationError) as caught:
            diff_schemas(bad, USERS)
        self.assertEqual(caught.exception.code, "invalid_foreign_key")
        with self.assertRaises(TypeError):
            plan_migration(None, USERS)  # type: ignore[arg-type]


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(USERS, USERS)
        self.assertEqual(plan.steps, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.rollback_sql, ())

    def test_new_table_with_foreign_key_and_index(self) -> None:
        target = USERS + (
            "CREATE TABLE orders (id INT PRIMARY KEY, user_id INT NOT NULL REFERENCES users (id));"
            "CREATE INDEX orders_user_idx ON orders (user_id);"
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            operations(plan),
            [
                ("create_table", "orders", SAFE),
                ("add_foreign_key", "orders_user_id_fkey", SAFE),
                ("create_index", "orders_user_idx", SAFE),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE orders (id INTEGER NOT NULL, user_id INTEGER NOT NULL, CONSTRAINT orders_pkey PRIMARY KEY (id));",
                "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id);",
                "CREATE INDEX orders_user_idx ON orders (user_id);",
            ),
        )

    def test_add_columns_in_declared_order(self) -> None:
        target = USERS.replace("nickname TEXT", "nickname TEXT, zeta TEXT DEFAULT 'z', alpha INT NOT NULL")
        plan = plan_migration(USERS, target)
        self.assertEqual(
            operations(plan),
            [("add_column", "zeta", SAFE), ("add_column", "alpha", LOCK_WARNING)],
        )
        self.assertEqual(plan.steps[0].forward_sql, "ALTER TABLE users ADD COLUMN zeta TEXT DEFAULT 'z';")
        self.assertEqual(plan.steps[1].rollback_sql, "ALTER TABLE users DROP COLUMN alpha;")

    def test_new_index_on_existing_table_warns_about_locks(self) -> None:
        target = USERS + "CREATE UNIQUE INDEX users_email_idx ON users (email);"
        (step,) = diff_schemas(USERS, target)
        self.assertEqual((step.operation, step.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(step.forward_sql, "CREATE UNIQUE INDEX users_email_idx ON users (email);")


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_and_irreversible(self) -> None:
        target = USERS.replace(",\n    nickname TEXT", "").replace(
            "CREATE INDEX users_nickname_idx ON users (nickname);", ""
        )
        plan = plan_migration(USERS, target)
        self.assertEqual(
            operations(plan),
            [("drop_index", "users_nickname_idx", SAFE), ("drop_column", "nickname", DESTRUCTIVE)],
        )
        self.assertEqual(plan.steps[1].forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(plan.steps[1].rollback_sql)
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)

    def test_table_drop_removes_foreign_keys_first(self) -> None:
        base = USERS + (
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT);"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a, u INT REFERENCES users);"
            "CREATE INDEX a_b_idx ON a (b_id);"
        )
        plan = plan_migration(base, USERS)
        self.assertEqual(
            operations(plan),
            [
                ("drop_foreign_key", "b_a_id_fkey", SAFE),
                ("drop_foreign_key", "b_u_fkey", SAFE),
                ("drop_table", "a", DESTRUCTIVE),
                ("drop_table", "b", DESTRUCTIVE),
            ],
        )

    def test_type_changes_classified_by_widening(self) -> None:
        cases = [
            ("INT", "BIGINT", LOCK_WARNING),
            ("varchar(10)", "varchar(20)", LOCK_WARNING),
            ("varchar(10)", "text", LOCK_WARNING),
            ("numeric(10,2)", "numeric(12,2)", LOCK_WARNING),
            ("real", "double precision", LOCK_WARNING),
            ("BIGINT", "INT", DESTRUCTIVE),
            ("varchar(20)", "varchar(10)", DESTRUCTIVE),
            ("numeric(10,2)", "numeric(10,4)", DESTRUCTIVE),
            ("text", "integer", DESTRUCTIVE),
        ]
        for old, new, risk in cases:
            with self.subTest(old=old, new=new):
                (step,) = diff_schemas(f"CREATE TABLE t (c {old});", f"CREATE TABLE t (c {new});")
                self.assertEqual((step.operation, step.risk), ("alter_column_type", risk))
                self.assertEqual(step.reversible, risk == LOCK_WARNING)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = USERS.replace("users_nickname_idx ON users (nickname)", "users_nickname_idx ON users (nickname, email)")
        plan = plan_migration(USERS, target)
        self.assertEqual(
            operations(plan),
            [("drop_index", "users_nickname_idx", SAFE), ("create_index", "users_nickname_idx", LOCK_WARNING)],
        )
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX users_nickname_idx;", "CREATE INDEX users_nickname_idx ON users (nickname, email);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX users_nickname_idx;", "CREATE INDEX users_nickname_idx ON users (nickname);"),
        )

    def test_uniqueness_change_triggers_rebuild(self) -> None:
        target = USERS.replace("CREATE INDEX", "CREATE UNIQUE INDEX")
        plan = plan_migration(USERS, target)
        self.assertEqual([step.operation for step in plan.steps], ["drop_index", "create_index"])
        self.assertIn("rebuilt", plan.steps[1].reason)

    def test_index_on_dropped_table_is_not_dropped_separately(self) -> None:
        plan = plan_migration(USERS, "CREATE TABLE other (id INT);")
        self.assertNotIn("drop_index", [step.operation for step in plan.steps])


class TestRollbackGeneration(unittest.TestCase):
    def test_reversible_plan_rolls_back_in_reverse_order(self) -> None:
        target = """
        CREATE TABLE users (
            id BIGINT PRIMARY KEY,
            email varchar(255) UNIQUE DEFAULT 'none',
            nickname TEXT NOT NULL,
            bio TEXT
        );
        CREATE INDEX users_nickname_idx ON users (nickname);
        CREATE TABLE tags (id INT PRIMARY KEY, user_id BIGINT REFERENCES users);
        """
        plan = plan_migration(USERS, target)
        self.assertEqual(
            [step.operation for step in plan.steps],
            [
                "create_table",
                "add_column",
                "alter_column_type",
                "alter_column_type",
                "alter_column_nullability",
                "alter_column_nullability",
                "alter_column_default",
                "add_foreign_key",
            ],
        )
        self.assertTrue(plan.reversible)
        self.assertEqual(plan.max_risk, LOCK_WARNING)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;",
                "ALTER TABLE users ALTER COLUMN email DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )

    def test_constraint_changes_round_trip(self) -> None:
        base = "CREATE TABLE t (a INT, b INT, CONSTRAINT t_ab UNIQUE (a));"
        target = "CREATE TABLE t (a INT, b INT, CONSTRAINT t_ab UNIQUE (a, b), CONSTRAINT t_pos CHECK (b > 0));"
        plan = plan_migration(base, target)
        self.assertEqual(
            operations(plan),
            [
                ("drop_constraint", "t_ab", SAFE),
                ("add_constraint", "t_ab", LOCK_WARNING),
                ("add_constraint", "t_pos", LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT t_pos;",
                "ALTER TABLE t DROP CONSTRAINT t_ab;",
                "ALTER TABLE t ADD CONSTRAINT t_ab UNIQUE (a);",
            ),
        )

    def test_rollback_sql_migrates_target_back_to_base(self) -> None:
        target = USERS.replace("nickname TEXT", "nickname TEXT NOT NULL, bio TEXT")
        forward = plan_migration(USERS, target)
        backward = plan_migration(target, USERS)
        self.assertEqual(sorted(forward.rollback_sql or ()), sorted(backward.forward_sql))


class TestDeterminism(unittest.TestCase):
    def test_risk_levels_and_phases_are_stable(self) -> None:
        self.assertEqual(RISK_LEVELS, (SAFE, LOCK_WARNING, DESTRUCTIVE))
        self.assertEqual(PHASES[0], "drop_foreign_key")
        self.assertEqual(PHASES[-1], "create_index")

    def test_every_step_has_a_known_risk_and_repeated_runs_match(self) -> None:
        target = "CREATE TABLE users (id BIGINT PRIMARY KEY, extra INT); CREATE TABLE z (id INT); CREATE INDEX z_idx ON z (id);"
        first = plan_migration(USERS, target)
        self.assertEqual(first, plan_migration(USERS, target))
        self.assertEqual(first, plan_migration(parse_schema(USERS), parse_schema(target)))
        self.assertTrue(all(step.risk in RISK_LEVELS for step in first.steps))


if __name__ == "__main__":
    unittest.main()
