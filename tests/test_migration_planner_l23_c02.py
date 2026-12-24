import json
import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    OPERATION_KINDS,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    diff_schemas,
    is_widening,
    plan_migration,
    render_migration_plan,
)
from repo_ready.sql_schema_model_l23_c02 import (
    FOREIGN_KEY,
    PRIMARY_KEY,
    UNIQUE,
    VALIDATION_CODES,
    Column,
    Schema,
    SchemaError,
    SchemaParseError,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_schema,
    quote_ident,
)

BASE = """
CREATE TABLE users (
    id INTEGER PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    nickname TEXT
);
CREATE TABLE orders (
    id BIGINT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    total NUMERIC(10, 2) DEFAULT 0
);
CREATE UNIQUE INDEX users_email_idx ON users (email);
CREATE INDEX orders_user_idx ON orders (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_normalizes_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual(schema.table_names, ("orders", "users"))
        users = schema.table("users")
        assert users is not None
        self.assertEqual(users.column_names, ("id", "email", "nickname"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email"), Column("email", "VARCHAR(100)", nullable=False))
        self.assertTrue(users.column("nickname").nullable)  # type: ignore[union-attr]
        self.assertEqual(users.primary_key.name, "users_pkey")  # type: ignore[union-attr]

        orders = schema.table("orders")
        assert orders is not None
        (fk,) = orders.foreign_keys
        self.assertEqual(fk.name, "orders_user_id_fkey")
        self.assertEqual(fk.kind, FOREIGN_KEY)
        self.assertEqual((fk.columns, fk.ref_table, fk.ref_columns), (("user_id",), "users", ("id",)))
        self.assertEqual(fk.on_delete, "CASCADE")
        self.assertEqual(orders.column("total").type, "NUMERIC(10,2)")  # type: ignore[union-attr]
        self.assertEqual(orders.column("total").default, "0")  # type: ignore[union-attr]

        idx = schema.index("users_email_idx")
        assert idx is not None
        self.assertTrue(idx.unique)
        self.assertEqual(idx.columns, ("email",))

    def test_case_whitespace_and_aliases_normalize_to_equal_schemas(self) -> None:
        a = parse_schema("CREATE TABLE T (Id int PRIMARY KEY, Name character varying (20), ok bool DEFAULT TRUE);")
        b = parse_schema(
            "-- comment\ncreate table t (\n id INTEGER, name VARCHAR(20), ok BOOLEAN default true,"
            " /* pk */ primary key (id)\n)"
        )
        self.assertEqual(a, b)
        self.assertTrue(diff_schemas(a, b).is_empty)
        self.assertTrue(plan_migration(a, b).is_empty)

    def test_table_constraints_and_reference_without_columns(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE a (x INT, y INT, CONSTRAINT a_pk PRIMARY KEY (x, y));
            CREATE TABLE b (
                id INT PRIMARY KEY,
                ax INT, ay INT,
                code TEXT UNIQUE,
                qty INT CHECK (qty > 0),
                FOREIGN KEY (ax, ay) REFERENCES a ON UPDATE SET NULL,
                CHECK (ax <> ay)
            );
            """
        )
        b = schema.table("b")
        assert b is not None
        names = [c.name for c in b.constraints]
        self.assertEqual(names, sorted(names))
        self.assertIn("b_code_key", names)
        self.assertIn("b_qty_check", names)
        self.assertIn("b_check", names)
        fk = b.constraint("b_ax_ay_fkey")
        assert fk is not None
        self.assertEqual(fk.ref_columns, ("x", "y"))
        self.assertEqual(fk.on_update, "SET NULL")
        self.assertEqual(b.constraint("b_qty_check").expression, "qty > 0")  # type: ignore[union-attr]
        self.assertEqual(b.constraint("b_code_key").kind, UNIQUE)  # type: ignore[union-attr]
        a = schema.table("a")
        assert a is not None
        self.assertEqual(a.primary_key.kind, PRIMARY_KEY)  # type: ignore[union-attr]
        self.assertFalse(a.column("x").nullable)  # type: ignore[union-attr]

    def test_quoted_identifiers_and_rendering(self) -> None:
        schema = parse_schema('CREATE TABLE "Order" ("Key" TEXT, "user" INT DEFAULT now());')
        tbl = schema.table("Order")
        assert tbl is not None
        self.assertEqual(tbl.column_names, ("Key", "user"))
        self.assertEqual(tbl.column("user").default, "now()")  # type: ignore[union-attr]
        self.assertEqual(quote_ident("Order"), '"Order"')
        self.assertEqual(quote_ident("user"), '"user"')
        self.assertEqual(quote_ident("public.users"), "public.users")
        self.assertIn('CREATE TABLE "Order"', tbl.create_sql())

    def test_normalize_type(self) -> None:
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("decimal( 12 , 4 )"), "NUMERIC(12,4)")
        self.assertEqual(normalize_type("timestamptz"), "TIMESTAMP WITH TIME ZONE")
        self.assertEqual(normalize_type("text [ ]"), "TEXT[]")

    def test_unsupported_statements_fail_closed(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INT WEIRD);",
            "CREATE TABLE t (id INT",
            "CREATE INDEX ON t (id);",
            "CREATE TABLE t (id INT, 'oops' TEXT);",
            "CREATE TABLE t (id INT NULL NOT NULL);",
        ):
            with self.subTest(ddl=ddl):
                with self.assertRaises(SchemaParseError):
                    parse_schema(ddl)
        self.assertTrue(issubclass(SchemaParseError, SchemaError))
        with self.assertRaises(TypeError):
            parse_schema(None)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        self.assertIn(code, VALIDATION_CODES)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        err = self.assertCode("CREATE TABLE t (id INT); CREATE TABLE T (x INT);", "duplicate_table")
        self.assertEqual(err.table, "t")

    def test_duplicate_column(self) -> None:
        err = self.assertCode("CREATE TABLE t (id INT, ID TEXT);", "duplicate_column")
        self.assertEqual((err.table, err.name), ("t", "id"))

    def test_unknown_fk_table(self) -> None:
        self.assertCode("CREATE TABLE t (id INT, u INT REFERENCES missing (id));", "unknown_fk_table")

    def test_unknown_fk_column(self) -> None:
        self.assertCode(
            "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (u INT REFERENCES u (nope));", "unknown_fk_column"
        )

    def test_fk_arity_and_missing_key(self) -> None:
        self.assertCode(
            "CREATE TABLE u (a INT, b INT); CREATE TABLE t (x INT, FOREIGN KEY (x) REFERENCES u (a, b));",
            "fk_arity_mismatch",
        )
        self.assertCode("CREATE TABLE u (a INT); CREATE TABLE t (x INT REFERENCES u);", "fk_missing_target_key")

    def test_other_structural_errors(self) -> None:
        self.assertCode("CREATE TABLE t (id INT PRIMARY KEY, x INT PRIMARY KEY);", "duplicate_primary_key")
        self.assertCode(
            "CREATE TABLE t (id INT, CONSTRAINT c UNIQUE (id), CONSTRAINT c CHECK (id > 0));", "duplicate_constraint"
        )
        self.assertCode("CREATE TABLE t (id INT, UNIQUE (nope));", "unknown_column")
        self.assertCode("CREATE TABLE t (id INT); CREATE INDEX i ON missing (id);", "unknown_index_table")
        self.assertCode("CREATE TABLE t (id INT); CREATE INDEX i ON t (nope);", "unknown_column")
        self.assertCode(
            "CREATE TABLE t (id INT); CREATE INDEX i ON t (id); CREATE INDEX i ON t (id);", "duplicate_index"
        )

    def test_model_built_schemas_are_validated_by_planner(self) -> None:
        bad = Schema(tables=(Table("t", (Column("a", "INTEGER"), Column("a", "TEXT"))),))
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(bad, "CREATE TABLE t (a INT);")
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError):
            build_schema([Table("t", (Column("a", "INTEGER"),)), Table("t", (Column("b", "INTEGER"),))])
        with self.assertRaises(TypeError):
            plan_migration(42, BASE)  # type: ignore[arg-type]

    def test_target_with_dangling_fk_fails_closed(self) -> None:
        target = "CREATE TABLE orders (id BIGINT PRIMARY KEY, user_id INT REFERENCES users (id));"
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, target)
        self.assertEqual(ctx.exception.code, "unknown_fk_table")


class TestDiff(unittest.TestCase):
    def test_detects_every_change_category(self) -> None:
        target = """
        CREATE TABLE users (
            id BIGINT PRIMARY KEY,
            email VARCHAR(100) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE invoices (id INT PRIMARY KEY, user_id BIGINT REFERENCES users (id));
        CREATE UNIQUE INDEX users_email_idx ON users (email DESC);
        CREATE INDEX invoices_user_idx ON invoices (user_id);
        """
        diff = diff_schemas(BASE, target)
        self.assertEqual([t.name for t in diff.added_tables], ["invoices"])
        self.assertEqual([t.name for t in diff.dropped_tables], ["orders"])
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "created_at")])
        self.assertEqual([(t, c.name) for t, c in diff.dropped_columns], [("users", "nickname")])
        self.assertEqual([(c.table, c.name, c.before.type, c.after.type) for c in diff.type_changes],
                         [("users", "id", "INTEGER", "BIGINT")])
        self.assertEqual([i.name for i in diff.added_indexes], ["invoices_user_idx"])
        self.assertEqual(diff.dropped_indexes, ())  # orders_user_idx goes with its table
        self.assertEqual([new.name for _, new in diff.changed_indexes], ["users_email_idx"])
        self.assertFalse(diff.is_empty)
        json.dumps(diff.to_dict())

    def test_diff_is_deterministic_and_order_independent(self) -> None:
        a = "CREATE TABLE b (id INT); CREATE TABLE a (id INT);"
        b = "CREATE TABLE a (id INT, z INT, y INT); CREATE TABLE c (id INT);"
        b_reordered = "CREATE TABLE c (id INT); CREATE TABLE a (id INT, z INT, y INT);"
        p1, p2 = plan_migration(a, b), plan_migration(a, b_reordered)
        self.assertEqual(p1.to_dict(), p2.to_dict())
        self.assertEqual(p1.forward_sql, plan_migration(a, b).forward_sql)


class TestPlanner(unittest.TestCase):
    def test_additive_changes_are_safe_and_reversible(self) -> None:
        target = BASE + """
        CREATE TABLE tags (id INT PRIMARY KEY, user_id INTEGER REFERENCES users (id), label TEXT NOT NULL);
        CREATE INDEX tags_label_idx ON tags (label);
        """
        target = target.replace("nickname TEXT", "nickname TEXT,\n    bio TEXT,\n    score INT NOT NULL DEFAULT 0")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "tags", "tags"),
                ("add_column", "users", "bio"),
                ("add_column", "users", "score"),
                ("add_constraint", "tags", "tags_user_id_fkey"),
                ("create_index", "tags", "tags_label_idx"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.reversible)
        self.assertEqual(
            plan.forward_sql[1:3],
            (
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;",
            ),
        )
        self.assertNotIn("REFERENCES", plan.forward_sql[0])
        self.assertIn("CONSTRAINT tags_pkey PRIMARY KEY (id)", plan.forward_sql[0])
        self.assertEqual(
            plan.forward_sql[3],
            "ALTER TABLE tags ADD CONSTRAINT tags_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id);",
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX tags_label_idx;",
                "ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;",
                "ALTER TABLE users DROP COLUMN score;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )

    def test_not_null_column_without_default_is_lock_warning(self) -> None:
        plan = plan_migration("CREATE TABLE t (id INT);", "CREATE TABLE t (id INT, code TEXT NOT NULL);")
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_column", LOCK_WARNING))
        self.assertTrue(op.reversible)

    def test_destructive_column_drop_has_no_rollback(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.table, op.name, op.risk), ("drop_column", "users", "nickname", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(plan.reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertIn("-- irreversible: drop_column users.nickname", render_migration_plan(plan))

    def test_drop_column_runs_after_dependent_index_and_constraint_drops(self) -> None:
        base = "CREATE TABLE t (id INT PRIMARY KEY, code TEXT UNIQUE, x INT); CREATE INDEX t_x_idx ON t (x);"
        target = "CREATE TABLE t (id INT PRIMARY KEY);"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "t", "t_x_idx"),
                ("drop_constraint", "t", "t_code_key"),
                ("drop_column", "t", "code"),
                ("drop_column", "t", "x"),
            ],
        )
        self.assertEqual(plan.risk_counts, {SAFE: 2, LOCK_WARNING: 0, DESTRUCTIVE: 2})

    def test_drop_tables_referencing_first(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE keep (id INT);")
        self.assertEqual(
            kinds(plan),
            [("create_table", "keep", "keep"), ("drop_table", "orders", "orders"), ("drop_table", "users", "users")],
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, DESTRUCTIVE, DESTRUCTIVE])

    def test_dropped_table_self_reference_needs_no_extra_step(self) -> None:
        base = "CREATE TABLE node (id INT PRIMARY KEY, parent_id INT REFERENCES node (id));"
        plan = plan_migration(base, "CREATE TABLE z (id INT);")
        self.assertEqual(kinds(plan), [("create_table", "z", "z"), ("drop_table", "node", "node")])

    def test_true_fk_cycle_drops_constraint_first(self) -> None:
        base = """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b (id));
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a (id));
        """
        plan = plan_migration(base, "CREATE TABLE z (id INT);")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "b", "b_a_id_fkey"),
                ("create_table", "z", "z"),
                ("drop_table", "a", "a"),
                ("drop_table", "b", "b"),
            ],
        )
        self.assertFalse(plan.reversible)

    def test_index_rebuild(self) -> None:
        target = BASE.replace("CREATE INDEX orders_user_idx ON orders (user_id);",
                              "CREATE INDEX orders_user_idx ON orders (user_id, total DESC);")
        plan = plan_migration(BASE, target)
        (op,) = plan.operations
        self.assertEqual((op.kind, op.name, op.risk), ("rebuild_index", "orders_user_idx", LOCK_WARNING))
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id, total DESC);"),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX orders_user_idx;", "CREATE INDEX orders_user_idx ON orders (user_id);"),
        )

    def test_unique_flag_change_rebuilds_and_add_drop_index(self) -> None:
        target = BASE.replace("CREATE UNIQUE INDEX users_email_idx", "CREATE INDEX users_email_idx").replace(
            "CREATE INDEX orders_user_idx ON orders (user_id);",
            "CREATE INDEX orders_total_idx ON orders USING btree (total) WHERE total > 0;",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_index", "orders", "orders_user_idx"),
                ("create_index", "orders", "orders_total_idx"),
                ("rebuild_index", "users", "users_email_idx"),
            ],
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, LOCK_WARNING, LOCK_WARNING])
        self.assertEqual(
            plan.operations[1].forward_sql,
            ("CREATE INDEX orders_total_idx ON orders USING btree (total) WHERE total > 0;",),
        )
        self.assertEqual(plan.rollback_sql[-1], "CREATE INDEX orders_user_idx ON orders (user_id);")  # type: ignore[index]

    def test_type_changes_widening_vs_narrowing(self) -> None:
        widen = plan_migration(
            "CREATE TABLE t (a INT, b VARCHAR(10));", "CREATE TABLE t (a BIGINT, b VARCHAR(50));"
        )
        self.assertEqual([op.risk for op in widen.operations], [LOCK_WARNING, LOCK_WARNING])
        self.assertEqual(
            widen.rollback_sql,
            ("ALTER TABLE t ALTER COLUMN b TYPE VARCHAR(10);", "ALTER TABLE t ALTER COLUMN a TYPE INTEGER;"),
        )
        narrow = plan_migration("CREATE TABLE t (a BIGINT, b TEXT);", "CREATE TABLE t (a INT, b VARCHAR(5));")
        self.assertEqual([op.risk for op in narrow.operations], [DESTRUCTIVE, DESTRUCTIVE])
        self.assertTrue(all(op.rollback_sql is None for op in narrow.operations))
        self.assertIsNone(narrow.rollback_sql)

    def test_is_widening(self) -> None:
        self.assertTrue(is_widening("SMALLINT", "BIGINT"))
        self.assertTrue(is_widening("VARCHAR(10)", "TEXT"))
        self.assertTrue(is_widening("VARCHAR(10)", "VARCHAR"))
        self.assertTrue(is_widening("NUMERIC(10,2)", "NUMERIC(12,2)"))
        self.assertTrue(is_widening("INTEGER", "NUMERIC(12,2)"))
        self.assertTrue(is_widening("REAL", "DOUBLE PRECISION"))
        self.assertFalse(is_widening("NUMERIC(10,2)", "NUMERIC(10,3)"))
        self.assertFalse(is_widening("TEXT", "VARCHAR(10)"))
        self.assertFalse(is_widening("INTEGER", "TEXT"))
        self.assertFalse(is_widening("BIGINT", "INTEGER"))

    def test_nullability_and_default_changes(self) -> None:
        plan = plan_migration(
            "CREATE TABLE t (a INT, b INT NOT NULL, c TEXT DEFAULT 'x');",
            "CREATE TABLE t (a INT NOT NULL, b INT, c TEXT DEFAULT 'y');",
        )
        self.assertEqual(
            kinds(plan),
            [("set_not_null", "t", "a"), ("drop_not_null", "t", "b"), ("change_column_default", "t", "c")],
        )
        self.assertEqual([op.risk for op in plan.operations], [LOCK_WARNING, SAFE, SAFE])
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t ALTER COLUMN a SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN b DROP NOT NULL;",
                "ALTER TABLE t ALTER COLUMN c SET DEFAULT 'y';",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t ALTER COLUMN c SET DEFAULT 'x';",
                "ALTER TABLE t ALTER COLUMN b SET NOT NULL;",
                "ALTER TABLE t ALTER COLUMN a DROP NOT NULL;",
            ),
        )

    def test_constraint_changes_are_dropped_then_readded(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE SET NULL")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_constraint", "orders", "orders_user_id_fkey"), ("add_constraint", "orders", "orders_user_id_fkey")],
        )
        self.assertEqual(plan.operations[1].risk, LOCK_WARNING)
        self.assertIn("ON DELETE SET NULL", plan.forward_sql[1])
        self.assertIn("ON DELETE CASCADE", plan.rollback_sql[-1])  # type: ignore[index]

    def test_foreign_keys_dropped_first_and_added_last(self) -> None:
        base = "CREATE TABLE p (id INT PRIMARY KEY, code TEXT); CREATE TABLE c (id INT, pid INT REFERENCES p (id));"
        target = (
            "CREATE TABLE p (id INT, code TEXT UNIQUE, PRIMARY KEY (id, code));"
            "CREATE TABLE c (id INT, pid INT, pcode TEXT, FOREIGN KEY (pid, pcode) REFERENCES p (id, code));"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "c", "c_pid_fkey"),
                ("drop_constraint", "p", "p_pkey"),
                ("add_column", "c", "pcode"),
                ("set_not_null", "p", "code"),
                ("add_constraint", "p", "p_code_key"),
                ("add_constraint", "p", "p_pkey"),
                ("add_constraint", "c", "c_pid_pcode_fkey"),
            ],
        )

    def test_every_operation_has_valid_kind_and_risk(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT, extra INT NOT NULL);
        CREATE TABLE audit (id INT, uid BIGINT REFERENCES users (id));
        CREATE INDEX audit_uid_idx ON audit (uid);
        """
        plan = plan_migration(BASE, target)
        phases = [OPERATION_KINDS.index(op.kind) for op in plan.operations]
        self.assertTrue(plan.operations)
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertTrue(op.forward_sql)
            self.assertTrue(all(sql.endswith(";") for sql in op.forward_sql))
            if op.risk == DESTRUCTIVE:
                self.assertIsNone(op.rollback_sql)
        self.assertEqual(plan.operations[-1].kind, "drop_table")
        self.assertLessEqual(phases.index(OPERATION_KINDS.index("create_table")),
                             phases.index(OPERATION_KINDS.index("drop_column")))
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(payload["max_risk"], DESTRUCTIVE)
        self.assertIsNone(payload["rollback_sql"])

    def test_render_reversible_plan(self) -> None:
        plan = plan_migration("CREATE TABLE t (id INT);", "CREATE TABLE t (id INT); CREATE INDEX t_id ON t (id);")
        text = render_migration_plan(plan)
        self.assertIn("-- [lock_warning] create_index t.t_id", text)
        self.assertIn("CREATE INDEX t_id ON t (id);", text)
        self.assertTrue(text.rstrip().endswith("DROP INDEX t_id;"))

    def test_rollback_round_trips_to_base_structure(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT").replace(
            "VARCHAR(100)", "VARCHAR(200)"
        ) + "CREATE INDEX users_bio_idx ON users (bio);"
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertTrue(forward.reversible)
        self.assertEqual(
            forward.rollback_sql,
            (
                "DROP INDEX users_bio_idx;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE users DROP COLUMN bio;",
            ),
        )
        # The reverse plan of a reversible forward plan is destructive only where data was added.
        self.assertEqual([op.kind for op in backward.operations],
                         ["drop_index", "change_column_type", "drop_column"])


if __name__ == "__main__":
    unittest.main()
