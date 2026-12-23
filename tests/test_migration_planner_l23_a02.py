import unittest

from repo_ready.migration_planner_l23_a02 import (
    ADD_COLUMN,
    ADD_INDEX,
    ADD_TABLE,
    ALTER_COLUMN_DEFAULT,
    ALTER_COLUMN_NULLABLE,
    ALTER_COLUMN_TYPE,
    DESTRUCTIVE,
    DROP_COLUMN,
    DROP_INDEX,
    DROP_TABLE,
    LOCK_WARNING,
    REBUILD_INDEX,
    RISK_LEVELS,
    SAFE,
    IrreversibleMigrationError,
    UnsupportedChangeError,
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
    DDLParseError,
    Index,
    SchemaError,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_schema,
)

BASE = """
-- base schema
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    nickname VARCHAR(30),
    created_at TIMESTAMP DEFAULT now()
);
CREATE TABLE orders (
    id BIGINT,
    user_id INTEGER NOT NULL,
    total NUMERIC(10, 2) NOT NULL DEFAULT 0,
    PRIMARY KEY (id),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def migrate(base: str, target: str):
    return plan_migration(parse_schema(base), parse_schema(target))


class ParserTests(unittest.TestCase):
    def test_parses_tables_columns_and_normalizes(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual(schema.table_names, ("orders", "users"))
        users = schema.table("users")
        self.assertEqual(users.column_names, ("id", "email", "nickname", "created_at"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(100)", nullable=False))
        self.assertEqual(users.column("created_at").default, "NOW()")
        self.assertEqual(schema.table("orders").column("total"), Column("total", "NUMERIC(10,2)", False, "0"))

    def test_inline_and_table_constraints_are_normalized(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual(
            schema.table("users").constraints,
            (Constraint(PRIMARY_KEY, ("id",)), Constraint(UNIQUE, ("email",))),
        )
        orders = schema.table("orders")
        self.assertEqual(orders.primary_key, ("id",))
        self.assertEqual(orders.column("id").nullable, False)
        fk = orders.constraints[1]
        self.assertEqual(
            (fk.kind, fk.columns, fk.ref_table, fk.ref_columns, fk.on_delete),
            (FOREIGN_KEY, ("user_id",), "users", ("id",), "CASCADE"),
        )

    def test_indexes_and_check_constraints(self) -> None:
        schema = parse_schema(
            'CREATE TABLE "Items" (Id INT PRIMARY KEY, qty int CONSTRAINT qty_pos CHECK (qty > 0));'
            "CREATE UNIQUE INDEX IF NOT EXISTS items_qty ON items (qty DESC, id);"
        )
        items = schema.table("items")
        self.assertEqual(items.column("id").data_type, "INTEGER")
        self.assertEqual(items.constraints[1], Constraint(CHECK, (), "qty_pos", expression="QTY > 0"))
        self.assertEqual(schema.indexes, (Index("items_qty", "items", ("qty DESC", "id"), unique=True),))
        self.assertEqual(schema.indexes[0].column_names, ("qty", "id"))

    def test_equivalent_ddl_parses_equal(self) -> None:
        first = parse_schema("create table t (a int not null, b varchar ( 5 ));")
        second = parse_schema('CREATE TABLE "T" ("A" INTEGER NOT NULL, B VARCHAR(5))')
        self.assertEqual(first, second)

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalize_type("character  varying (20)"), "VARCHAR(20)")
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("decimal(8, 3)"), "NUMERIC(8,3)")

    def test_unsupported_syntax_raises_parse_error(self) -> None:
        for sql in (
            "DROP TABLE users;",
            "CREATE TABLE t (a INT) ENGINE=InnoDB;",
            "CREATE TABLE t (a INT COLLATE nocase);",
            "CREATE TABLE t (a INT;",
            "CREATE INDEX i ON t (lower(a));",
            "CREATE TABLE t (a INT # 1);",
        ):
            with self.subTest(sql=sql), self.assertRaises(DDLParseError):
                parse_schema(sql)


class ValidationTests(unittest.TestCase):
    def assert_codes(self, sql: str, *codes: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(sql)
        self.assertEqual(ctx.exception.codes, tuple(sorted(codes)))
        self.assertIsInstance(ctx.exception, SchemaError)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        error = self.assert_codes("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")
        self.assertEqual(error.issues[0].table, "t")

    def test_duplicate_column_is_case_insensitive(self) -> None:
        self.assert_codes('CREATE TABLE t (a INT, "A" TEXT);', "duplicate_column")

    def test_duplicate_index_and_unknown_index_targets(self) -> None:
        self.assert_codes(
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (b);"
            "CREATE INDEX j ON missing (a);",
            "duplicate_index", "unknown_column", "unknown_table",
        )

    def test_foreign_key_to_missing_table(self) -> None:
        self.assert_codes("CREATE TABLE t (a INT REFERENCES ghost (id));", "invalid_foreign_key")

    def test_foreign_key_to_missing_column(self) -> None:
        self.assert_codes(
            "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (p_id INT REFERENCES p (nope));",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_non_unique_column(self) -> None:
        self.assert_codes(
            "CREATE TABLE p (id INT PRIMARY KEY, code TEXT); CREATE TABLE c (code TEXT REFERENCES p (code));",
            "invalid_foreign_key",
        )

    def test_foreign_key_without_target_primary_key_or_arity_mismatch(self) -> None:
        self.assert_codes("CREATE TABLE p (id INT); CREATE TABLE c (p_id INT REFERENCES p);", "invalid_foreign_key")
        self.assert_codes(
            "CREATE TABLE p (a INT, b INT, PRIMARY KEY (a, b)); CREATE TABLE c (x INT REFERENCES p);",
            "invalid_foreign_key",
        )

    def test_valid_foreign_keys(self) -> None:
        schema = parse_schema(
            "CREATE TABLE p (id INT PRIMARY KEY, code TEXT); CREATE UNIQUE INDEX p_code ON p (code);"
            "CREATE TABLE c (p_id INT REFERENCES p, code TEXT REFERENCES p (code));"
            "CREATE TABLE tree (id INT PRIMARY KEY, parent INT REFERENCES tree (id));"
        )
        self.assertEqual(schema.table_names, ("c", "p", "tree"))

    def test_constraint_on_unknown_column_and_two_primary_keys(self) -> None:
        self.assert_codes("CREATE TABLE t (a INT PRIMARY KEY, PRIMARY KEY (a), UNIQUE (b));",
                          "duplicate_primary_key", "unknown_column")

    def test_build_schema_validates_constructed_models(self) -> None:
        table = Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))
        with self.assertRaises(SchemaValidationError):
            build_schema([table])

    def test_planner_rejects_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, "CREATE TABLE t (a INT REFERENCES ghost);")


class DiffTests(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertEqual(diff_schemas(BASE, BASE), ())
        self.assertEqual(plan.steps, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.rollback_sql(), ())

    def test_diff_is_sorted_and_deterministic(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "").replace(
            "CREATE INDEX orders_user_idx", "CREATE TABLE tags (id INT PRIMARY KEY);\nCREATE INDEX orders_user_idx"
        ) + "CREATE INDEX users_nick ON users (email);"
        changes = diff_schemas(BASE, target)
        self.assertEqual(
            [(c.kind, c.table, c.name) for c in changes],
            [(ADD_TABLE, "tags", None), (DROP_COLUMN, "users", "nickname"), (ADD_INDEX, "users", "users_nick")],
        )
        self.assertEqual(changes, diff_schemas(BASE, target))

    def test_constraint_change_on_existing_table_fails_closed(self) -> None:
        target = BASE.replace("email VARCHAR(100) NOT NULL UNIQUE", "email VARCHAR(100) NOT NULL")
        with self.assertRaises(UnsupportedChangeError):
            diff_schemas(BASE, target)

    def test_foreign_key_cycle_between_new_tables_fails_closed(self) -> None:
        target = (
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b);"
            "CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a);"
        )
        with self.assertRaises(UnsupportedChangeError):
            plan_migration("", target)


class AdditiveChangeTests(unittest.TestCase):
    def test_new_tables_created_in_dependency_order(self) -> None:
        target = BASE + (
            "CREATE TABLE a_items (id INT PRIMARY KEY, order_id BIGINT REFERENCES z_parent (id));"
            "CREATE TABLE z_parent (id BIGINT PRIMARY KEY);"
            "CREATE INDEX a_items_order ON a_items (order_id);"
        )
        plan = migrate(BASE, target)
        self.assertEqual([(s.kind, s.table) for s in plan.steps],
                         [(ADD_TABLE, "z_parent"), (ADD_TABLE, "a_items"), (ADD_INDEX, "a_items")])
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE z_parent (id BIGINT NOT NULL, PRIMARY KEY (id));",
                "CREATE TABLE a_items (id INTEGER NOT NULL, order_id BIGINT, PRIMARY KEY (id), "
                "FOREIGN KEY (order_id) REFERENCES z_parent (id));",
                "CREATE INDEX a_items_order ON a_items (order_id);",
            ),
        )
        self.assertEqual({s.risk for s in plan.steps}, {SAFE})

    def test_add_nullable_and_defaulted_columns_are_safe(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "nickname VARCHAR(30), bio TEXT, score INT NOT NULL DEFAULT 0,")
        plan = migrate(BASE, target)
        self.assertEqual([(s.kind, s.name, s.risk) for s in plan.steps],
                         [(ADD_COLUMN, "bio", SAFE), (ADD_COLUMN, "score", SAFE)])
        self.assertEqual(plan.forward_sql[1], "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;")
        self.assertEqual(plan.max_risk, SAFE)

    def test_add_not_null_column_without_default_warns(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "nickname VARCHAR(30), tier TEXT NOT NULL,")
        (step,) = migrate(BASE, target).steps
        self.assertEqual(step.risk, LOCK_WARNING)

    def test_index_on_existing_table_warns(self) -> None:
        target = BASE + 'CREATE UNIQUE INDEX "Users Nick" ON users (nickname DESC);'
        (step,) = migrate(BASE, target).steps
        self.assertEqual((step.kind, step.risk), (ADD_INDEX, LOCK_WARNING))
        self.assertEqual(step.forward_sql, 'CREATE UNIQUE INDEX "users nick" ON users (nickname DESC);')
        self.assertEqual(step.rollback_sql, 'DROP INDEX "users nick";')


class DestructiveChangeTests(unittest.TestCase):
    def test_drop_column_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "")
        plan = migrate(BASE, target)
        (step,) = plan.steps
        self.assertEqual((step.kind, step.table, step.name, step.risk), (DROP_COLUMN, "users", "nickname", DESTRUCTIVE))
        self.assertEqual(step.forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(step.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        with self.assertRaises(IrreversibleMigrationError) as ctx:
            plan.rollback_sql()
        self.assertIn("users.nickname", str(ctx.exception))

    def test_drop_indexed_column_drops_index_first(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "")
        base = BASE + "CREATE INDEX users_nick ON users (nickname);"
        plan = migrate(base, target)
        self.assertEqual([s.kind for s in plan.steps], [DROP_INDEX, DROP_COLUMN])
        self.assertEqual(plan.steps[0].risk, SAFE)
        self.assertEqual(plan.steps[0].rollback_sql, "CREATE INDEX users_nick ON users (nickname);")

    def test_drop_tables_referencing_tables_first(self) -> None:
        plan = migrate(BASE, "")
        self.assertEqual([(s.kind, s.table) for s in plan.steps], [(DROP_TABLE, "orders"), (DROP_TABLE, "users")])
        self.assertEqual({s.risk for s in plan.steps}, {DESTRUCTIVE})
        self.assertEqual(plan.forward_sql, ("DROP TABLE orders;", "DROP TABLE users;"))
        self.assertEqual(len(plan.irreversible_steps), 2)

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("nickname VARCHAR(30)", "nickname VARCHAR(10)")
        (step,) = migrate(BASE, target).steps
        self.assertEqual((step.kind, step.risk, step.rollback_sql), (ALTER_COLUMN_TYPE, DESTRUCTIVE, None))
        self.assertEqual(step.forward_sql, "ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(10);")


class IndexRebuildTests(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = BASE.replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, total);",
        )
        changes = diff_schemas(BASE, target)
        self.assertEqual([(c.kind, c.name) for c in changes], [(REBUILD_INDEX, "orders_user_idx")])
        plan = migrate(BASE, target)
        self.assertEqual([(s.kind, s.risk) for s in plan.steps], [(REBUILD_INDEX, SAFE), (REBUILD_INDEX, LOCK_WARNING)])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id, total);"),
        )
        self.assertEqual(
            plan.rollback_sql(),
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_rebuild_using_new_column_runs_after_column_add(self) -> None:
        target = BASE.replace("total NUMERIC(10, 2) NOT NULL DEFAULT 0,", "total NUMERIC(10, 2) NOT NULL DEFAULT 0, status TEXT,")
        target = target.replace("orders (user_id);", "orders (user_id, status);")
        plan = migrate(BASE, target)
        self.assertEqual([s.kind for s in plan.steps], [REBUILD_INDEX, ADD_COLUMN, REBUILD_INDEX])

    def test_index_on_dropped_table_is_not_dropped_separately(self) -> None:
        target = "CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, " \
                 "nickname VARCHAR(30), created_at TIMESTAMP DEFAULT now());"
        plan = migrate(BASE, target)
        self.assertEqual([s.kind for s in plan.steps], [DROP_TABLE])


class RollbackTests(unittest.TestCase):
    def test_reversible_plan_rolls_back_in_reverse_order(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "nickname TEXT NOT NULL DEFAULT 'anon', bio TEXT,") + (
            "CREATE TABLE tags (id INT PRIMARY KEY, user_id INT REFERENCES users);"
            "CREATE INDEX users_bio ON users (bio);"
        )
        plan = migrate(BASE, target)
        self.assertEqual(
            [(s.kind, s.risk) for s in plan.steps],
            [
                (ADD_TABLE, SAFE),
                (ADD_COLUMN, SAFE),
                (ALTER_COLUMN_TYPE, LOCK_WARNING),
                (ALTER_COLUMN_NULLABLE, LOCK_WARNING),
                (ALTER_COLUMN_DEFAULT, SAFE),
                (ADD_INDEX, LOCK_WARNING),
            ],
        )
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.rollback_sql(),
            (
                "DROP INDEX users_bio;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(30);",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )
        self.assertEqual(plan.max_risk, LOCK_WARNING)

    def test_rollback_sql_round_trips_relaxed_constraints(self) -> None:
        target = BASE.replace("created_at TIMESTAMP DEFAULT now()", "created_at TIMESTAMP NOT NULL")
        base = BASE.replace("nickname VARCHAR(30)", "nickname VARCHAR(30) NOT NULL")
        target = target.replace("nickname VARCHAR(30)", "nickname VARCHAR(30) NULL")
        plan = migrate(base, target)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ALTER COLUMN created_at SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN created_at DROP DEFAULT;",
            ),
        )
        self.assertEqual([s.risk for s in plan.steps], [LOCK_WARNING, SAFE, SAFE])
        self.assertEqual(
            plan.rollback_sql(),
            (
                "ALTER TABLE users ALTER COLUMN created_at SET DEFAULT NOW();",
                "ALTER TABLE users ALTER COLUMN nickname SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN created_at DROP NOT NULL;",
            ),
        )

    def test_every_step_has_a_known_risk_and_lossless_steps_have_rollback(self) -> None:
        target = BASE.replace("nickname VARCHAR(30),", "") + "CREATE TABLE t (id INT PRIMARY KEY);"
        for step in migrate(BASE, target).steps:
            self.assertIn(step.risk, RISK_LEVELS)
            self.assertEqual(step.reversible, step.risk != DESTRUCTIVE)


class WideningTests(unittest.TestCase):
    def test_widening_rules(self) -> None:
        cases = [
            ("SMALLINT", "BIGINT", True),
            ("BIGINT", "INTEGER", False),
            ("REAL", "DOUBLE PRECISION", True),
            ("VARCHAR(10)", "VARCHAR(20)", True),
            ("VARCHAR(10)", "VARCHAR", True),
            ("VARCHAR", "VARCHAR(10)", False),
            ("VARCHAR(10)", "TEXT", True),
            ("TEXT", "VARCHAR(10)", False),
            ("NUMERIC(10,2)", "NUMERIC(12,3)", True),
            ("NUMERIC(10,2)", "NUMERIC(10,3)", False),
            ("INTEGER", "TEXT", False),
        ]
        for old, new, expected in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(is_widening(old, new), expected)


if __name__ == "__main__":
    unittest.main()
