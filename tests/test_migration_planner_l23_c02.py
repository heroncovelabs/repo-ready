import unittest

from repo_ready.migration_planner_l23_c02 import (
    CHANGE_KINDS,
    RISK_LEVELS,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    Column,
    Constraint,
    DdlParseError,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    parse_ddl,
)

BASE = """
-- application schema
CREATE TABLE users (
    id INT PRIMARY KEY,
    email character varying(100) NOT NULL UNIQUE,
    nickname VARCHAR(20),
    age SMALLINT CHECK (age >= 0)
);
CREATE TABLE orders (
    id BIGINT,
    user_id INT NOT NULL REFERENCES users ON DELETE CASCADE,
    total NUMERIC(10, 2) DEFAULT 0,
    CONSTRAINT orders_pk PRIMARY KEY (id)
);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def _plan(target_sql, base_sql=BASE):
    return plan_migration(base_sql, target_sql)


def _ops(plan):
    return [(op.kind, op.table, op.name, op.risk) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self):
        schema = parse_ddl(BASE)
        self.assertEqual([t.name for t in schema.tables], ["orders", "users"])
        users = schema.table("users")
        self.assertEqual(
            users.columns,
            (
                Column("id", "INTEGER", nullable=False),
                Column("email", "VARCHAR(100)", nullable=False),
                Column("nickname", "VARCHAR(20)"),
                Column("age", "SMALLINT"),
            ),
        )
        self.assertEqual(
            users.constraints,
            (
                Constraint("users_age_check", "check", expression="age >= 0"),
                Constraint("users_email_key", "unique", ("email",)),
                Constraint("users_pkey", "primary_key", ("id",)),
            ),
        )
        orders = schema.table("orders")
        self.assertEqual(orders.column("total"), Column("total", "NUMERIC(10,2)", default="0"))
        self.assertEqual(
            orders.constraints[1],
            Constraint(
                "orders_user_id_fkey",
                "foreign_key",
                ("user_id",),
                ref_table="users",
                ref_columns=("id",),
                on_delete="CASCADE",
            ),
        )
        self.assertEqual(schema.indexes, (Index("orders_user_idx", "orders", ("user_id",)),))

    def test_spelling_differences_parse_to_equal_schemas(self):
        compact = (
            'create table "users"(ID integer, Email VARCHAR (100) not null, nickname varchar(20), '
            "age int2 check (AGE >= 0), primary key (id), unique (email));"
            "create table orders(id int8 primary key, user_id int4 not null, total decimal(10,2) default 0, "
            "foreign key (user_id) references users (id) on delete cascade);"
            "create index orders_user_idx on orders(user_id)"
        )
        renamed = BASE.replace("orders_pk", "orders_pkey")
        self.assertEqual(parse_ddl(compact), parse_ddl(renamed))

    def test_defaults_and_quoted_identifiers(self):
        schema = parse_ddl(
            "CREATE TABLE \"Audit Log\" (at TIMESTAMP WITH TIME ZONE DEFAULT NOW(), "
            "note TEXT DEFAULT 'It''s' NOT NULL, flag BOOL DEFAULT NULL);"
        )
        table = schema.table("Audit Log")
        self.assertEqual(table.column("at"), Column("at", "TIMESTAMP WITH TIME ZONE", default="now()"))
        self.assertEqual(table.column("note"), Column("note", "TEXT", nullable=False, default="'It''s'"))
        self.assertEqual(table.column("flag"), Column("flag", "BOOLEAN", default="null"))

    def test_rejects_unsupported_sql(self):
        for sql in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INT",
            "CREATE TABLE t (id INT NOT 5);",
            "CREATE TABLE t (id INT REFERENCES u (id) ON DELETE EXPLODE);",
        ):
            with self.subTest(sql=sql), self.assertRaises(DdlParseError):
                parse_ddl(sql)

    def test_empty_script_is_empty_schema(self):
        self.assertEqual(parse_ddl("  -- nothing\n;"), Schema())


class TestValidation(unittest.TestCase):
    def assertInvalid(self, sql, code):
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(sql)
        self.assertEqual(ctx.exception.code, code)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_duplicate_table(self):
        error = self.assertInvalid("CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table")
        self.assertEqual(error.subject, "a")

    def test_duplicate_column(self):
        error = self.assertInvalid("CREATE TABLE a (id INT, ID BIGINT);", "duplicate_column")
        self.assertEqual(error.subject, "a.id")

    def test_duplicate_index_and_constraint(self):
        self.assertInvalid(
            "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);", "duplicate_index"
        )
        self.assertInvalid(
            "CREATE TABLE a (id INT CONSTRAINT c UNIQUE, x INT CONSTRAINT c UNIQUE);", "duplicate_constraint"
        )
        self.assertInvalid("CREATE TABLE a (id INT PRIMARY KEY, x INT PRIMARY KEY);", "duplicate_primary_key")

    def test_unknown_references(self):
        self.assertInvalid("CREATE TABLE a (id INT); CREATE INDEX i ON b (id);", "unknown_table")
        self.assertInvalid("CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);", "unknown_column")
        self.assertInvalid("CREATE TABLE a (id INT, PRIMARY KEY (nope));", "unknown_column")

    def test_invalid_foreign_key_targets(self):
        cases = {
            "missing table": "CREATE TABLE a (id INT REFERENCES ghost (id));",
            "missing column": "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE a (pid INT REFERENCES p (nope));",
            "no primary key": "CREATE TABLE p (id INT); CREATE TABLE a (pid INT REFERENCES p);",
            "not a key": "CREATE TABLE p (id INT PRIMARY KEY, x INT); CREATE TABLE a (px INT REFERENCES p (x));",
            "column count": (
                "CREATE TABLE p (id INT PRIMARY KEY); "
                "CREATE TABLE a (x INT, y INT, FOREIGN KEY (x, y) REFERENCES p (id));"
            ),
        }
        for label, sql in cases.items():
            with self.subTest(label):
                self.assertInvalid(sql, "invalid_foreign_key")

    def test_unique_index_is_a_valid_foreign_key_target(self):
        schema = parse_ddl(
            "CREATE TABLE p (id INT, code TEXT); CREATE UNIQUE INDEX p_code ON p (code); "
            "CREATE TABLE a (code TEXT REFERENCES p (code));"
        )
        self.assertEqual(schema.table("a").constraints[0].ref_columns, ("code",))

    def test_programmatic_schema_is_validated(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            Schema(tables=(Table("a", (Column("id", "INTEGER"),)), Table("a", (Column("id", "INTEGER"),))))
        self.assertEqual(ctx.exception.code, "duplicate_table")

    def test_planner_fails_closed_on_invalid_target(self):
        with self.assertRaises(SchemaValidationError) as ctx:
            _plan(BASE.replace("REFERENCES users", "REFERENCES customers"))
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self):
        plan = _plan(BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, "safe")
        self.assertTrue(plan.is_reversible)

    def test_add_tables_columns_and_indexes(self):
        target = BASE.replace("age SMALLINT CHECK (age >= 0)", "age SMALLINT CHECK (age >= 0), bio TEXT") + (
            "CREATE TABLE items (id INT PRIMARY KEY, order_id BIGINT REFERENCES orders (id));"
            "CREATE TABLE tags (id INT PRIMARY KEY);"
            "CREATE INDEX items_order_idx ON items (order_id);"
        )
        plan = _plan(target)
        self.assertEqual(
            _ops(plan),
            [
                ("add_table", "items", "items", "safe"),
                ("add_table", "tags", "tags", "safe"),
                ("add_column", "users", "bio", "safe"),
                ("add_index", "items", "items_order_idx", "safe"),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE items (id INTEGER NOT NULL, order_id BIGINT, "
                "CONSTRAINT items_order_id_fkey FOREIGN KEY (order_id) REFERENCES orders (id), "
                "CONSTRAINT items_pkey PRIMARY KEY (id));",
                "CREATE TABLE tags (id INTEGER NOT NULL, CONSTRAINT tags_pkey PRIMARY KEY (id));",
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "CREATE INDEX items_order_idx ON items (order_id);",
            ),
        )
        self.assertTrue(plan.is_reversible)

    def test_new_tables_are_created_in_dependency_order(self):
        target = BASE + (
            "CREATE TABLE a_child (id INT, z_id INT REFERENCES z_parent (id));"
            "CREATE TABLE z_parent (id INT PRIMARY KEY);"
        )
        plan = _plan(target)
        self.assertEqual([op.table for op in plan.operations], ["z_parent", "a_child"])
        self.assertEqual(plan.rollback_sql, ("DROP TABLE a_child;", "DROP TABLE z_parent;"))

    def test_not_null_column_without_default_warns(self):
        target = BASE.replace("nickname VARCHAR(20),", "nickname VARCHAR(20), tier TEXT NOT NULL, rank INT NOT NULL DEFAULT 1,")
        plan = _plan(target)
        self.assertEqual(
            _ops(plan),
            [
                ("add_column", "users", "rank", "safe"),
                ("add_column", "users", "tier", "lock_warning"),
            ],
        )
        self.assertEqual(plan.forward_sql[0], "ALTER TABLE users ADD COLUMN rank INTEGER NOT NULL DEFAULT 1;")

    def test_index_on_existing_table_warns(self):
        plan = _plan(BASE + "CREATE UNIQUE INDEX users_nick_idx ON users (nickname);")
        self.assertEqual(_ops(plan), [("add_index", "users", "users_nick_idx", "lock_warning")])
        self.assertEqual(plan.forward_sql, ("CREATE UNIQUE INDEX users_nick_idx ON users (nickname);",))
        self.assertEqual(plan.rollback_sql, ("DROP INDEX users_nick_idx;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self):
        plan = _plan(BASE.replace("nickname VARCHAR(20),", ""))
        self.assertEqual(_ops(plan), [("drop_column", "users", "nickname", "destructive")])
        self.assertEqual(plan.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertEqual(plan.rollback_sql, ())
        self.assertFalse(plan.is_reversible)
        self.assertEqual(plan.max_risk, "destructive")
        self.assertEqual(plan.irreversible_operations, plan.operations)

    def test_drop_indexed_column_drops_index_first(self):
        plan = _plan(
            BASE.replace("total NUMERIC(10, 2) DEFAULT 0,", "").replace("orders (user_id)", "orders (id)"),
            BASE + "CREATE INDEX orders_total_idx ON orders (total);",
        )
        self.assertEqual(
            _ops(plan),
            [
                ("drop_index", "orders", "orders_total_idx", "safe"),
                ("drop_column", "orders", "total", "destructive"),
                ("rebuild_index", "orders", "orders_user_idx", "lock_warning"),
            ],
        )

    def test_drop_tables_referencing_first(self):
        plan = _plan("CREATE TABLE other (id INT);")
        self.assertEqual(
            _ops(plan),
            [
                ("drop_table", "orders", "orders", "destructive"),
                ("drop_table", "users", "users", "destructive"),
                ("add_table", "other", "other", "safe"),
            ],
        )
        self.assertEqual(plan.rollback_sql, ("DROP TABLE other;",))
        self.assertEqual(len(plan.irreversible_operations), 2)

    def test_dropping_referenced_table_drops_foreign_key_first(self):
        target = (
            "CREATE TABLE orders (id BIGINT PRIMARY KEY, user_id INT NOT NULL, total NUMERIC(10,2) DEFAULT 0);"
            "CREATE INDEX orders_user_idx ON orders (user_id);"
        )
        plan = _plan(target)
        self.assertEqual(
            _ops(plan),
            [
                ("drop_constraint", "orders", "orders_pk", "safe"),
                ("drop_constraint", "orders", "orders_user_id_fkey", "safe"),
                ("drop_table", "users", "users", "destructive"),
                ("add_constraint", "orders", "orders_pkey", "lock_warning"),
            ],
        )

    def test_narrowing_type_change_is_destructive(self):
        plan = _plan(BASE.replace("nickname VARCHAR(20)", "nickname VARCHAR(10)"))
        self.assertEqual(_ops(plan), [("alter_column_type", "users", "nickname", "destructive")])
        self.assertEqual(plan.forward_sql, ("ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(10);",))
        self.assertEqual(plan.rollback_sql, ())


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt(self):
        plan = _plan(BASE.replace("ON orders (user_id)", "ON orders (user_id, id)"))
        self.assertEqual(_ops(plan), [("rebuild_index", "orders", "orders_user_idx", "lock_warning")])
        self.assertEqual(
            plan.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id, id);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_index_becoming_unique_is_rebuilt(self):
        plan = _plan(BASE.replace("CREATE INDEX orders_user_idx", "CREATE UNIQUE INDEX orders_user_idx"))
        self.assertEqual([op.kind for op in plan.operations], ["rebuild_index"])
        self.assertEqual(plan.forward_sql[1], "CREATE UNIQUE INDEX orders_user_idx ON orders (user_id);")

    def test_dropped_index_rolls_back_by_recreating_it(self):
        plan = _plan(BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);", ""))
        self.assertEqual(_ops(plan), [("drop_index", "orders", "orders_user_idx", "safe")])
        self.assertEqual(plan.rollback_sql, ("CREATE INDEX orders_user_idx ON orders (user_id);",))


class TestRollbackGeneration(unittest.TestCase):
    def test_widening_and_metadata_changes_roll_back_in_reverse_order(self):
        target = (
            BASE.replace("nickname VARCHAR(20)", "nickname TEXT NOT NULL")
            .replace("email character varying(100) NOT NULL", "email VARCHAR(200)")
            .replace("DEFAULT 0", "DEFAULT 1")
            .replace("age SMALLINT", "age INTEGER")
        )
        plan = _plan(target)
        self.assertEqual(
            _ops(plan),
            [
                ("alter_column_type", "users", "age", "lock_warning"),
                ("alter_column_type", "users", "email", "lock_warning"),
                ("alter_column_type", "users", "nickname", "lock_warning"),
                ("alter_column_nullability", "users", "email", "safe"),
                ("alter_column_nullability", "users", "nickname", "lock_warning"),
                ("alter_column_default", "orders", "total", "safe"),
            ],
        )
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",
                "ALTER TABLE users ALTER COLUMN nickname DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(20);",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users ALTER COLUMN age TYPE SMALLINT;",
            ),
        )

    def test_rollback_restores_base_schema_when_reversible(self):
        target = BASE.replace("nickname VARCHAR(20)", "nickname VARCHAR(40), bio TEXT") + (
            "CREATE TABLE tags (id INT PRIMARY KEY, user_id INT REFERENCES users);"
            "CREATE INDEX users_nick_idx ON users (nickname);"
        )
        plan = _plan(target)
        self.assertTrue(plan.is_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX users_nick_idx;",
                "ALTER TABLE users ALTER COLUMN nickname TYPE VARCHAR(20);",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )

    def test_constraint_changes_round_trip(self):
        target = BASE.replace("CHECK (age >= 0)", "CHECK (age >= 18)").replace("ON DELETE CASCADE", "")
        plan = _plan(target)
        self.assertEqual(
            [op.kind for op in plan.operations],
            ["drop_constraint", "drop_constraint", "add_constraint", "add_constraint"],
        )
        self.assertIn("ALTER TABLE users ADD CONSTRAINT users_age_check CHECK (age >= 18);", plan.forward_sql)
        self.assertIn(
            "ALTER TABLE orders ADD CONSTRAINT orders_user_id_fkey FOREIGN KEY (user_id) "
            "REFERENCES users (id) ON DELETE CASCADE;",
            plan.rollback_sql,
        )

    def test_dropped_default_rolls_back(self):
        plan = _plan(BASE.replace(" DEFAULT 0", ""))
        self.assertEqual(plan.forward_sql, ("ALTER TABLE orders ALTER COLUMN total DROP DEFAULT;",))
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE orders ALTER COLUMN total SET DEFAULT 0;",))


class TestDeterminism(unittest.TestCase):
    def test_diff_is_independent_of_statement_order(self):
        target = BASE.replace("nickname VARCHAR(20),", "") + "CREATE TABLE b (id INT); CREATE TABLE a (id INT);"
        statements = [s for s in target.split(";") if s.strip()]
        shuffled = ";".join(reversed(statements))
        self.assertEqual(_plan(target), _plan(shuffled))
        self.assertEqual(diff_schemas(parse_ddl(BASE), parse_ddl(target)), diff_schemas(parse_ddl(BASE), parse_ddl(shuffled)))

    def test_every_operation_has_known_kind_and_risk(self):
        plan = _plan("CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT); CREATE INDEX e ON users (email);")
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.kind, CHANGE_KINDS)
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(op.reason)
        kinds = [CHANGE_KINDS.index(op.kind) for op in plan.operations]
        self.assertEqual(kinds, sorted(kinds))


if __name__ == "__main__":
    unittest.main()
