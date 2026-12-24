import json
import unittest

from repo_ready.migration_planner_l23_b02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
    classify_type_change,
    diff_schemas,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_b02 import (
    Column,
    DDLParseError,
    ForeignKey,
    Index,
    Schema,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_ddl,
    quote_ident,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email varchar(100) NOT NULL UNIQUE,
    name VARCHAR (50),
    age smallint DEFAULT -1
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    user_id INT REFERENCES users ON DELETE CASCADE,
    body TEXT
);
CREATE INDEX idx_posts_user ON posts (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.target) for op in plan.operations]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_constraints(self) -> None:
        schema = parse_ddl(BASE)
        self.assertEqual(schema.table_names, ("posts", "users"))
        users = schema.table("users")
        assert users is not None
        self.assertEqual(users.column_names, ("id", "email", "name", "age"))
        self.assertEqual(users.primary_key, ("id",))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", False, None))
        self.assertEqual(users.column("email").data_type, "VARCHAR(100)")
        self.assertFalse(users.column("email").nullable)
        self.assertEqual(users.column("name").data_type, "VARCHAR(50)")
        self.assertEqual(users.column("age").default, "-1")
        self.assertEqual(users.uniques[0].name, "uq_users_email")
        self.assertEqual(users.uniques[0].columns, ("email",))

    def test_foreign_key_resolves_to_primary_key(self) -> None:
        posts = parse_ddl(BASE).table("posts")
        assert posts is not None
        self.assertEqual(
            posts.foreign_keys,
            (
                ForeignKey(
                    name="fk_posts_user_id",
                    columns=("user_id",),
                    ref_table="users",
                    ref_columns=("id",),
                    on_delete="CASCADE",
                ),
            ),
        )

    def test_indexes_are_parsed(self) -> None:
        schema = parse_ddl(
            BASE
            + "CREATE UNIQUE INDEX IF NOT EXISTS ux_name ON users USING btree"
            " (name DESC, age ASC) WHERE name IS NOT NULL;"
        )
        self.assertEqual(
            schema.index("ux_name"),
            Index(
                name="ux_name",
                table="users",
                columns=("name DESC", "age"),
                unique=True,
                method="btree",
                where="name is not null",
            ),
        )
        self.assertEqual(schema.index("idx_posts_user").columns, ("user_id",))

    def test_table_level_constraints_and_comments(self) -> None:
        schema = parse_ddl(
            """
            /* block comment */
            CREATE TABLE IF NOT EXISTS "Orders" (
                tenant INTEGER NOT NULL, -- trailing comment
                num INTEGER NOT NULL,
                total NUMERIC(10, 2) DEFAULT 0.00 NOT NULL,
                CONSTRAINT orders_pk PRIMARY KEY (tenant, num),
                CONSTRAINT positive CHECK (total >= 0),
                UNIQUE (num)
            );
            """
        )
        orders = schema.table("Orders")
        assert orders is not None
        self.assertEqual(orders.primary_key, ("tenant", "num"))
        self.assertEqual(orders.pk_constraint_name, "orders_pk")
        self.assertEqual(orders.column("total").data_type, "NUMERIC(10,2)")
        self.assertEqual(orders.column("total").default, "0.00")
        self.assertEqual(orders.checks[0].name, "positive")
        self.assertEqual(orders.checks[0].expression, "total >= 0")
        self.assertEqual(orders.uniques[0].name, "uq_Orders_num")
        self.assertEqual(quote_ident("Orders"), '"Orders"')

    def test_normalization_makes_formatting_irrelevant(self) -> None:
        a = parse_ddl("create table t (id int primary key, v character varying(10) default 'x');")
        b = parse_ddl('CREATE TABLE T ( ID INTEGER PRIMARY KEY , V VARCHAR( 10 ) DEFAULT \'x\' ) ;')
        self.assertEqual(a, b)
        self.assertEqual(diff_schemas(a, b), ())

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalize_type("int"), "INTEGER")
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("bool"), "BOOLEAN")
        self.assertEqual(normalize_type("decimal ( 8 , 2 )"), "NUMERIC(8,2)")
        self.assertEqual(normalize_type("double   precision"), "DOUBLE PRECISION")
        self.assertEqual(normalize_type("timestamptz"), "TIMESTAMP WITH TIME ZONE")

    def test_default_null_and_function_defaults(self) -> None:
        t = parse_ddl("CREATE TABLE t (a TEXT DEFAULT NULL, b TIMESTAMP DEFAULT NOW() NOT NULL);").table("t")
        assert t is not None
        self.assertEqual(t.column("a").default, "null")
        self.assertEqual(t.column("b").default, "now()")
        self.assertFalse(t.column("b").nullable)

    def test_unsupported_ddl_is_rejected(self) -> None:
        for ddl in (
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (id INTEGER GENERATED ALWAYS);",
            "CREATE TABLE t (id INTEGER",
            "CREATE TABLE t (id);",
            "CREATE TABLE t (id INTEGER) extra;",
            "CREATE INDEX i ON t (lower(x));",
            "CREATE TABLE t (id INTEGER REFERENCES u ON DELETE EXPLODE);",
            "CREATE TABLE t (id INTEGER) ?",
        ):
            with self.subTest(ddl=ddl):
                with self.assertRaises(DDLParseError):
                    parse_ddl(ddl)


class TestValidation(unittest.TestCase):
    def assert_code(self, ddl: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(ddl)
        self.assertIn(code, ctx.exception.codes)
        self.assertIsInstance(ctx.exception, ValueError)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        err = self.assert_code(
            "CREATE TABLE a (id INT); CREATE TABLE A (x INT);", "duplicate_table"
        )
        self.assertEqual(err.code, "duplicate_table")
        self.assertIn("'a'", str(err))

    def test_duplicate_column(self) -> None:
        self.assert_code("CREATE TABLE a (id INT, ID TEXT);", "duplicate_column")

    def test_duplicate_index(self) -> None:
        self.assert_code(
            "CREATE TABLE a (id INT); CREATE INDEX i ON a (id); CREATE INDEX i ON a (id);",
            "duplicate_index",
        )

    def test_unknown_foreign_key_table(self) -> None:
        self.assert_code(
            "CREATE TABLE a (id INT, b_id INT REFERENCES b (id));",
            "invalid_foreign_key_table",
        )

    def test_unknown_foreign_key_column(self) -> None:
        self.assert_code(
            "CREATE TABLE b (id INT PRIMARY KEY);"
            "CREATE TABLE a (b_id INT REFERENCES b (nope));",
            "invalid_foreign_key_column",
        )

    def test_foreign_key_target_must_be_unique(self) -> None:
        self.assert_code(
            "CREATE TABLE b (id INT PRIMARY KEY, code INT);"
            "CREATE TABLE a (b_code INT REFERENCES b (code));",
            "invalid_foreign_key_target",
        )
        self.assert_code(
            "CREATE TABLE b (id INT);"
            "CREATE TABLE a (b_id INT REFERENCES b);",
            "invalid_foreign_key_target",
        )
        # A unique index on the target satisfies the requirement.
        schema = parse_ddl(
            "CREATE TABLE b (id INT PRIMARY KEY, code INT);"
            "CREATE UNIQUE INDEX ux_code ON b (code);"
            "CREATE TABLE a (b_code INT REFERENCES b (code));"
        )
        self.assertEqual(schema.table("a").foreign_keys[0].ref_columns, ("code",))

    def test_foreign_key_arity_and_type(self) -> None:
        self.assert_code(
            "CREATE TABLE b (x INT, y INT, PRIMARY KEY (x, y));"
            "CREATE TABLE a (x INT, FOREIGN KEY (x) REFERENCES b (x, y));",
            "invalid_foreign_key_arity",
        )
        self.assert_code(
            "CREATE TABLE b (id BIGINT PRIMARY KEY);"
            "CREATE TABLE a (b_id TEXT REFERENCES b);",
            "invalid_foreign_key_type",
        )

    def test_index_and_constraint_targets(self) -> None:
        self.assert_code("CREATE INDEX i ON missing (id);", "unknown_index_table")
        self.assert_code(
            "CREATE TABLE a (id INT); CREATE INDEX i ON a (nope);",
            "unknown_index_column",
        )
        self.assert_code("CREATE TABLE a (id INT, UNIQUE (nope));", "unknown_column")
        self.assert_code(
            "CREATE TABLE a (id INT PRIMARY KEY, x INT PRIMARY KEY);",
            "multiple_primary_keys",
        )

    def test_all_issues_are_reported_sorted(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_ddl(
                "CREATE TABLE a (id INT, id INT, z INT REFERENCES zz (id));"
                "CREATE TABLE a (q INT);"
            )
        self.assertEqual(
            ctx.exception.codes,
            ("duplicate_column", "duplicate_table", "invalid_foreign_key_table"),
        )
        self.assertEqual(ctx.exception.code, "duplicate_column")

    def test_build_schema_validates_programmatic_models(self) -> None:
        with self.assertRaises(SchemaValidationError):
            build_schema([Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))])
        schema = build_schema(
            [Table("t", (Column("a", "INTEGER"),))],
            [Index("i", "t", ("a",))],
        )
        self.assertIsInstance(schema, Schema)

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, BASE + "CREATE TABLE users (id INT);")
        self.assertEqual(ctx.exception.code, "duplicate_table")
        with self.assertRaises(SchemaValidationError):
            plan_migration(
                BASE,
                "CREATE TABLE users (id INT PRIMARY KEY);"
                "CREATE TABLE posts (id INT, user_id INT REFERENCES members (id));",
            )


class TestAdditiveChanges(unittest.TestCase):
    def test_identical_schemas_produce_empty_plan(self) -> None:
        plan = plan_migration(BASE, BASE)
        self.assertTrue(plan.is_empty)
        self.assertEqual(plan.max_risk, SAFE)
        self.assertEqual(plan.forward_sql, ())
        self.assertEqual(plan.rollback_sql, ())

    def test_add_nullable_column_is_safe_and_reversible(self) -> None:
        target = BASE.replace("age smallint DEFAULT -1", "age smallint DEFAULT -1, bio TEXT")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users", "bio")])
        op = plan.operations[0]
        self.assertEqual(op.risk, SAFE)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users ADD COLUMN bio TEXT",))
        self.assertEqual(op.rollback_sql, ("ALTER TABLE users DROP COLUMN bio",))

    def test_add_not_null_column_warns(self) -> None:
        target = BASE.replace(
            "age smallint DEFAULT -1",
            "age smallint DEFAULT -1, score INT NOT NULL, active BOOL NOT NULL DEFAULT true",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("add_column", "users", "score"), ("add_column", "users", "active")],
        )
        self.assertEqual([op.risk for op in plan.operations], [LOCK_WARNING, LOCK_WARNING])
        self.assertIn("backfill", plan.operations[0].detail)
        self.assertEqual(
            plan.operations[1].forward_sql,
            ("ALTER TABLE users ADD COLUMN active BOOLEAN NOT NULL DEFAULT true",),
        )

    def test_create_table_with_fk_and_index(self) -> None:
        target = BASE + (
            "CREATE TABLE tags (id INT PRIMARY KEY, post_id BIGINT NOT NULL"
            " REFERENCES posts (id), label TEXT UNIQUE);"
            "CREATE INDEX idx_tags_post ON tags (post_id);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "tags", "tags"),
                ("create_index", "tags", "idx_tags_post"),
                ("add_foreign_key", "tags", "fk_tags_post_id"),
            ],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (id INTEGER NOT NULL, post_id BIGINT NOT NULL, label TEXT,"
                " CONSTRAINT tags_pkey PRIMARY KEY (id), CONSTRAINT uq_tags_label UNIQUE (label))",
                "CREATE INDEX idx_tags_post ON tags (post_id)",
                "ALTER TABLE tags ADD CONSTRAINT fk_tags_post_id FOREIGN KEY (post_id)"
                " REFERENCES posts (id)",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT fk_tags_post_id",
                "DROP INDEX idx_tags_post",
                "DROP TABLE tags",
            ),
        )

    def test_fk_between_two_new_tables_is_added_after_both(self) -> None:
        target = BASE + (
            "CREATE TABLE b_child (id INT PRIMARY KEY, parent_id INT REFERENCES a_parent);"
            "CREATE TABLE a_parent (id INT PRIMARY KEY);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("create_table", "a_parent", "a_parent"),
                ("create_table", "b_child", "b_child"),
                ("add_foreign_key", "b_child", "fk_b_child_parent_id"),
            ],
        )

    def test_add_index_on_existing_table_warns(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE INDEX idx_users_name ON users (name);")
        self.assertEqual(kinds(plan), [("create_index", "users", "idx_users_name")])
        self.assertEqual(plan.operations[0].risk, LOCK_WARNING)
        self.assertEqual(plan.rollback_sql, ("DROP INDEX idx_users_name",))

    def test_add_foreign_key_and_unique_on_existing_table(self) -> None:
        base = "CREATE TABLE p (id INT PRIMARY KEY); CREATE TABLE c (id INT, p_id INT, code TEXT);"
        target = (
            "CREATE TABLE p (id INT PRIMARY KEY);"
            "CREATE TABLE c (id INT, p_id INT REFERENCES p, code TEXT UNIQUE);"
        )
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [("add_unique", "c", "uq_c_code"), ("add_foreign_key", "c", "fk_c_p_id")],
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertTrue(plan.fully_reversible)
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE c DROP CONSTRAINT fk_c_p_id",
                "ALTER TABLE c DROP CONSTRAINT uq_c_code",
            ),
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_and_irreversible(self) -> None:
        target = BASE.replace(",\n    age smallint DEFAULT -1", "")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_column", "users", "age")])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertFalse(op.reversible)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN age",))
        self.assertFalse(plan.fully_reversible)
        self.assertIsNone(plan.rollback_sql)
        self.assertIsNone(plan.render_rollback())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertEqual(plan.max_risk, DESTRUCTIVE)

    def test_drop_column_with_index_and_fk_orders_dependents_first(self) -> None:
        target = BASE.replace(
            "    user_id INT REFERENCES users ON DELETE CASCADE,\n", ""
        ).replace("CREATE INDEX idx_posts_user ON posts (user_id);", "")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_foreign_key", "posts", "fk_posts_user_id"),
                ("drop_index", "posts", "idx_posts_user"),
                ("drop_column", "posts", "user_id"),
            ],
        )
        # Dependents of a dropped column cannot be restored losslessly.
        self.assertTrue(all(not op.reversible for op in plan.operations))

    def test_drop_table_is_destructive(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, email varchar(100) NOT NULL UNIQUE," \
                 " name VARCHAR(50), age smallint DEFAULT -1);"
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_table", "posts", "posts")])
        self.assertEqual(plan.operations[0].risk, DESTRUCTIVE)
        self.assertEqual(plan.forward_sql, ("DROP TABLE posts",))
        self.assertIsNone(plan.rollback_sql)

    def test_dropping_related_tables_drops_fk_first(self) -> None:
        plan = plan_migration(BASE, "CREATE TABLE other (id INT);")
        self.assertEqual(
            kinds(plan),
            [
                ("drop_foreign_key", "posts", "fk_posts_user_id"),
                ("create_table", "other", "other"),
                ("drop_table", "posts", "posts"),
                ("drop_table", "users", "users"),
            ],
        )

    def test_narrowing_type_change_is_destructive(self) -> None:
        target = BASE.replace("name VARCHAR (50)", "name VARCHAR(20)")
        plan = plan_migration(BASE, target)
        op = plan.operations[0]
        self.assertEqual((op.kind, op.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(
            op.forward_sql,
            ("ALTER TABLE users ALTER COLUMN name TYPE VARCHAR(20) USING name::VARCHAR(20)",),
        )
        self.assertIsNone(op.rollback_sql)

    def test_widening_type_change_warns_and_is_reversible(self) -> None:
        target = BASE.replace("email varchar(100)", "email varchar(255)").replace(
            "age smallint", "age integer"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("alter_column_type", "users", "email"), ("alter_column_type", "users", "age")],
        )
        self.assertEqual({op.risk for op in plan.operations}, {LOCK_WARNING})
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE users ALTER COLUMN age TYPE SMALLINT",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100)",
            ),
        )

    def test_classify_type_change(self) -> None:
        cases = {
            ("SMALLINT", "BIGINT"): "widening",
            ("BIGINT", "INTEGER"): "narrowing",
            ("VARCHAR(10)", "TEXT"): "widening",
            ("TEXT", "VARCHAR(10)"): "narrowing",
            ("VARCHAR(10)", "VARCHAR"): "widening",
            ("NUMERIC(8,2)", "NUMERIC(12,4)"): "widening",
            ("NUMERIC(8,2)", "NUMERIC(8,4)"): "narrowing",
            ("INTEGER", "NUMERIC(12,2)"): "widening",
            ("REAL", "DOUBLE PRECISION"): "widening",
            ("INTEGER", "TEXT"): "narrowing",
            ("TEXT", "TEXT"): "identical",
        }
        for (old, new), expected in cases.items():
            with self.subTest(old=old, new=new):
                self.assertEqual(classify_type_change(old, new), expected)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_definition_is_rebuilt(self) -> None:
        target = BASE.replace(
            "CREATE INDEX idx_posts_user ON posts (user_id);",
            "CREATE UNIQUE INDEX idx_posts_user ON posts (user_id, id DESC);",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("rebuild_index", "posts", "idx_posts_user")])
        op = plan.operations[0]
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql,
            (
                "DROP INDEX IF EXISTS idx_posts_user",
                "CREATE UNIQUE INDEX idx_posts_user ON posts (user_id, id DESC)",
            ),
        )
        self.assertEqual(
            op.rollback_sql,
            (
                "DROP INDEX IF EXISTS idx_posts_user",
                "CREATE INDEX idx_posts_user ON posts (user_id)",
            ),
        )

    def test_partial_index_predicate_change_triggers_rebuild(self) -> None:
        base = BASE + "CREATE INDEX idx_body ON posts (body) WHERE body IS NOT NULL;"
        target = BASE + "CREATE INDEX idx_body ON posts (body) WHERE length(body) > 10;"
        plan = plan_migration(base, target)
        self.assertEqual(kinds(plan), [("rebuild_index", "posts", "idx_body")])
        self.assertIn("WHERE length(body) > 10", plan.operations[0].forward_sql[1])

    def test_whitespace_only_index_change_is_not_a_rebuild(self) -> None:
        base = BASE + "CREATE INDEX idx_body ON posts (body) WHERE body IS NOT NULL;"
        target = BASE + "create index IDX_BODY on POSTS(BODY asc) where body is not null;"
        self.assertEqual(diff_schemas(base, target), ())

    def test_drop_index_is_safe_and_reversible(self) -> None:
        target = BASE.replace("CREATE INDEX idx_posts_user ON posts (user_id);", "")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_index", "posts", "idx_posts_user")])
        self.assertEqual(plan.operations[0].risk, SAFE)
        self.assertEqual(
            plan.rollback_sql, ("CREATE INDEX idx_posts_user ON posts (user_id)",)
        )


class TestRollbackGeneration(unittest.TestCase):
    def test_rollback_reverses_forward_order(self) -> None:
        target = BASE.replace(
            "age smallint DEFAULT -1", "age integer DEFAULT 0 NOT NULL, bio TEXT"
        ) + "CREATE INDEX idx_users_bio ON users (bio);"
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("add_column", "users", "bio"),
                ("alter_column_type", "users", "age"),
                ("set_not_null", "users", "age"),
                ("alter_column_default", "users", "age"),
                ("create_index", "users", "idx_users_bio"),
            ],
        )
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE users ADD COLUMN bio TEXT",
                "ALTER TABLE users ALTER COLUMN age TYPE INTEGER",
                "ALTER TABLE users ALTER COLUMN age SET NOT NULL",
                "ALTER TABLE users ALTER COLUMN age SET DEFAULT 0",
                "CREATE INDEX idx_users_bio ON users (bio)",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX idx_users_bio",
                "ALTER TABLE users ALTER COLUMN age SET DEFAULT -1",
                "ALTER TABLE users ALTER COLUMN age DROP NOT NULL",
                "ALTER TABLE users ALTER COLUMN age TYPE SMALLINT",
                "ALTER TABLE users DROP COLUMN bio",
            ),
        )
        self.assertEqual(plan.max_risk, LOCK_WARNING)
        self.assertEqual(
            plan.risk_counts, {SAFE: 2, LOCK_WARNING: 3, DESTRUCTIVE: 0}
        )
        self.assertTrue(plan.render_rollback().startswith("DROP INDEX idx_users_bio;\n"))

    def test_rollback_round_trip_restores_base(self) -> None:
        """Applying forward then rollback diffs must cancel out structurally."""
        target = BASE.replace("age smallint DEFAULT -1", "age smallint")
        forward = plan_migration(BASE, target)
        backward = plan_migration(target, BASE)
        self.assertEqual(
            forward.rollback_sql,
            ("ALTER TABLE users ALTER COLUMN age SET DEFAULT -1",),
        )
        self.assertEqual(backward.forward_sql, forward.rollback_sql)

    def test_drop_default_and_nullability(self) -> None:
        base = "CREATE TABLE t (a INT NOT NULL DEFAULT 1);"
        target = "CREATE TABLE t (a INT);"
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t ALTER COLUMN a DROP NOT NULL",
                "ALTER TABLE t ALTER COLUMN a DROP DEFAULT",
            ),
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE])
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t ALTER COLUMN a SET DEFAULT 1",
                "ALTER TABLE t ALTER COLUMN a SET NOT NULL",
            ),
        )

    def test_primary_key_change(self) -> None:
        base = "CREATE TABLE t (a INT PRIMARY KEY, b INT NOT NULL);"
        target = "CREATE TABLE t (a INT NOT NULL, b INT NOT NULL, PRIMARY KEY (a, b));"
        plan = plan_migration(base, target)
        self.assertEqual(
            kinds(plan),
            [("drop_primary_key", "t", "t_pkey"), ("add_primary_key", "t", "t_pkey")],
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT t_pkey",
                "ALTER TABLE t ADD CONSTRAINT t_pkey PRIMARY KEY (a)",
            ),
        )

    def test_check_constraint_change(self) -> None:
        base = "CREATE TABLE t (a INT, CONSTRAINT pos CHECK (a > 0));"
        target = "CREATE TABLE t (a INT, CONSTRAINT pos CHECK (a >= 0));"
        plan = plan_migration(base, target)
        self.assertEqual(
            plan.forward_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT pos",
                "ALTER TABLE t ADD CONSTRAINT pos CHECK (a >= 0)",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE t DROP CONSTRAINT pos",
                "ALTER TABLE t ADD CONSTRAINT pos CHECK (a > 0)",
            ),
        )


class TestDeterminism(unittest.TestCase):
    def test_plan_is_deterministic_and_serializable(self) -> None:
        target = (
            "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(255) NOT NULL UNIQUE,"
            " name VARCHAR(20), created_at TIMESTAMP DEFAULT now() NOT NULL);"
            "CREATE TABLE comments (id BIGINT PRIMARY KEY, user_id INTEGER NOT NULL"
            " REFERENCES users(id));"
            "CREATE INDEX idx_comments_user ON comments(user_id);"
        )
        reordered = ";".join(reversed(target.rstrip(";").split(";"))) + ";"
        first = plan_migration(BASE, target)
        second = plan_migration(BASE, reordered)
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first.to_dict(), sort_keys=True),
            json.dumps(second.to_dict(), sort_keys=True),
        )
        payload = first.to_dict()
        self.assertEqual(payload["max_risk"], DESTRUCTIVE)
        self.assertFalse(payload["fully_reversible"])
        self.assertIsNone(payload["rollback_sql"])
        for op in payload["operations"]:
            self.assertIn(op["risk"], RISK_LEVELS)
        phases = [op.phase for op in first.operations]
        self.assertEqual(phases, sorted(phases))
        self.assertTrue(first.render_forward().endswith("DROP TABLE posts;\n"))

    def test_accepts_schema_objects_and_rejects_other_types(self) -> None:
        schema = parse_ddl(BASE)
        self.assertEqual(plan_migration(schema, BASE).operations, ())
        with self.assertRaises(TypeError):
            plan_migration(schema, 42)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
