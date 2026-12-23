import json
import unittest

from repo_ready.migration_planner_l23_c02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    RISK_LEVELS,
    SAFE,
    DestructiveMigrationError,
    diff_schemas,
    is_widening_type_change,
    plan_migration,
)
from repo_ready.sql_schema_model_l23_c02 import (
    CheckConstraint,
    Column,
    DdlParseError,
    ForeignKey,
    Index,
    PrimaryKey,
    SchemaModelError,
    SchemaValidationError,
    Table,
    UniqueConstraint,
    build_schema,
    normalize_type,
    parse_schema,
    render_schema,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL,
    nickname TEXT
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    author_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title VARCHAR(200)
);
CREATE INDEX posts_author_idx ON posts (author_id);
"""


def ops_by_kind(plan, kind):
    return [op for op in plan.operations if op.kind == kind]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_constraints(self) -> None:
        schema = parse_schema(BASE)
        self.assertEqual(schema.table_names, ("posts", "users"))
        users = schema.table("users")
        self.assertEqual(users.column_names, ("id", "email", "nickname"))
        self.assertEqual(users.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertEqual(users.column("email").data_type, "VARCHAR(100)")
        self.assertFalse(users.column("email").nullable)
        self.assertEqual(users.primary_key, PrimaryKey("users_pkey", ("id",)))
        fk = schema.table("posts").foreign_keys[0]
        self.assertEqual(fk.name, "posts_author_id_fkey")
        self.assertEqual(fk.ref_table, "users")
        self.assertEqual(fk.ref_columns, ("id",))
        self.assertEqual(fk.on_delete, "CASCADE")
        self.assertEqual(schema.index("posts_author_idx").columns, ("author_id",))

    def test_normalization_is_spelling_independent(self) -> None:
        a = parse_schema(
            "create table T (ID int4 not null, Price decimal( 10 , 2 ) default 0, "
            "constraint t_pk primary key (id), unique (price), check (price >= 0));"
        )
        b = parse_schema(
            "/* same */ CREATE TABLE t (\n  id INTEGER,\n  price NUMERIC(10,2) DEFAULT 0,\n"
            "  CHECK (price >= 0), UNIQUE (price), CONSTRAINT t_pk PRIMARY KEY (id) -- pk\n);"
        )
        self.assertEqual(a, b)
        table = a.table("t")
        self.assertEqual(table.column("price").data_type, "NUMERIC(10,2)")
        self.assertEqual(table.unique_constraints, (UniqueConstraint("t_price_key", ("price",)),))
        self.assertEqual(table.check_constraints, (CheckConstraint("t_check", "price >= 0"),))

    def test_statement_order_does_not_matter(self) -> None:
        first = parse_schema(
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b);"
            "CREATE TABLE b (id INT PRIMARY KEY);"
        )
        second = parse_schema(
            "CREATE TABLE b (id INT PRIMARY KEY);"
            "CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b);"
        )
        self.assertEqual(first, second)

    def test_quoted_identifiers_keep_case(self) -> None:
        schema = parse_schema('CREATE TABLE "Order" ("Id" INT, "user" TEXT);')
        table = schema.table("Order")
        self.assertEqual(table.column_names, ("Id", "user"))
        self.assertIn('CREATE TABLE "Order"', render_schema(schema))

    def test_index_parsing(self) -> None:
        schema = parse_schema(
            "CREATE TABLE t (a INT, b TEXT);"
            "CREATE UNIQUE INDEX IF NOT EXISTS t_ab ON t USING btree (a DESC, lower(b)) "
            "WHERE a > 0;"
            "CREATE INDEX ON t (b);"
        )
        unique = schema.index("t_ab")
        self.assertTrue(unique.unique)
        self.assertEqual(unique.method, "btree")
        self.assertEqual(unique.columns, ("a DESC", "lower(b)"))
        self.assertEqual(unique.column_names, ("a", None))
        self.assertEqual(unique.where, "a > 0")
        self.assertIsNotNone(schema.index("t_b_idx"))

    def test_render_round_trip(self) -> None:
        schema = parse_schema(
            BASE + "CREATE UNIQUE INDEX users_email_key2 ON users (email) WHERE nickname IS NOT NULL;"
        )
        self.assertEqual(parse_schema(render_schema(schema)), schema)

    def test_normalize_type_aliases(self) -> None:
        self.assertEqual(normalize_type("int"), "INTEGER")
        self.assertEqual(normalize_type("character varying ( 20 )"), "VARCHAR(20)")
        self.assertEqual(normalize_type("bool"), "BOOLEAN")
        self.assertEqual(normalize_type("timestamp without time zone"), "TIMESTAMP")
        self.assertEqual(normalize_type("timestamptz"), "TIMESTAMP WITH TIME ZONE")
        self.assertEqual(normalize_type("double precision"), "DOUBLE PRECISION")

    def test_unsupported_statement_fails_closed(self) -> None:
        with self.assertRaises(DdlParseError):
            parse_schema("DROP TABLE users;")
        with self.assertRaises(DdlParseError):
            parse_schema("CREATE VIEW v AS SELECT 1;")
        with self.assertRaises(DdlParseError):
            parse_schema("CREATE TABLE t (id INT GENERATED ALWAYS AS IDENTITY);")
        with self.assertRaises(DdlParseError):
            parse_schema("CREATE TABLE t (id INT")
        with self.assertRaises(DdlParseError):
            parse_schema("CREATE TABLE t (name TEXT DEFAULT 'oops);")

    def test_errors_are_value_errors(self) -> None:
        self.assertTrue(issubclass(DdlParseError, SchemaModelError))
        self.assertTrue(issubclass(SchemaValidationError, ValueError))


class TestValidation(unittest.TestCase):
    def assertCode(self, ddl: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        err = self.assertCode("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")
        self.assertEqual(err.table, "t")

    def test_duplicate_column(self) -> None:
        err = self.assertCode("CREATE TABLE t (a INT, A TEXT);", "duplicate_column")
        self.assertEqual((err.table, err.name), ("t", "a"))

    def test_duplicate_index_and_constraint(self) -> None:
        self.assertCode(
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);",
            "duplicate_index",
        )
        self.assertCode(
            "CREATE TABLE t (a INT, CONSTRAINT c UNIQUE (a), CONSTRAINT c CHECK (a > 0));",
            "duplicate_constraint",
        )

    def test_foreign_key_to_unknown_table(self) -> None:
        err = self.assertCode(
            "CREATE TABLE t (a INT REFERENCES missing (id));", "invalid_foreign_key"
        )
        self.assertEqual(err.name, "t_a_fkey")

    def test_foreign_key_to_unknown_column(self) -> None:
        self.assertCode(
            "CREATE TABLE p (id INT PRIMARY KEY);"
            "CREATE TABLE c (pid INT REFERENCES p (nope));",
            "invalid_foreign_key",
        )

    def test_foreign_key_to_non_key_column(self) -> None:
        self.assertCode(
            "CREATE TABLE p (id INT PRIMARY KEY, code TEXT);"
            "CREATE TABLE c (code TEXT REFERENCES p (code));",
            "invalid_foreign_key",
        )

    def test_foreign_key_arity_and_missing_pk(self) -> None:
        self.assertCode(
            "CREATE TABLE p (a INT, b INT, PRIMARY KEY (a, b));"
            "CREATE TABLE c (a INT, FOREIGN KEY (a) REFERENCES p);",
            "invalid_foreign_key",
        )
        self.assertCode(
            "CREATE TABLE p (a INT); CREATE TABLE c (a INT REFERENCES p);",
            "invalid_foreign_key",
        )

    def test_unknown_columns(self) -> None:
        self.assertCode("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")
        self.assertCode(
            "CREATE TABLE t (a INT, FOREIGN KEY (zz) REFERENCES t (a));", "unknown_column"
        )
        self.assertCode("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assertCode("CREATE INDEX i ON nowhere (a);", "unknown_table")
        self.assertCode("CREATE TABLE t (a INT, UNIQUE (a, a));", "duplicate_column_reference")

    def test_multiple_primary_keys(self) -> None:
        self.assertCode("CREATE TABLE t (a INT PRIMARY KEY, b INT PRIMARY KEY);", "multiple_primary_keys")

    def test_build_schema_validates_constructed_models(self) -> None:
        parent = Table("p", (Column("id", "INTEGER"),), (PrimaryKey("p_pkey", ("id",)),))
        child = Table(
            "c",
            (Column("pid", "INTEGER"),),
            (ForeignKey("c_fk", ("pid",), "p"),),
        )
        schema = build_schema([child, parent])
        self.assertEqual(schema.table("c").foreign_keys[0].ref_columns, ("id",))
        self.assertFalse(schema.table("p").column("id").nullable)
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([child])
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")
        with self.assertRaises(SchemaValidationError):
            build_schema([parent, parent])
        with self.assertRaises(SchemaValidationError):
            build_schema([parent], [Index("i", "p", ("missing",))])

    def test_planner_fails_closed_on_invalid_target(self) -> None:
        with self.assertRaises(SchemaValidationError):
            plan_migration(BASE, "CREATE TABLE users (id INT, id INT);")
        with self.assertRaises(SchemaValidationError):
            diff_schemas(BASE, "CREATE TABLE a (x INT REFERENCES ghost (id));")


class TestDiff(unittest.TestCase):
    def test_identical_schemas_have_empty_diff_and_plan(self) -> None:
        diff = diff_schemas(BASE, BASE)
        self.assertTrue(diff.is_empty)
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.max_risk, SAFE)
        self.assertTrue(plan.fully_reversible)
        self.assertEqual(plan.render_forward(), "")

    def test_detects_all_change_kinds(self) -> None:
        target = """
        CREATE TABLE users (
            id INT PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE comments (id INT PRIMARY KEY, user_id INT REFERENCES users);
        CREATE INDEX users_email_idx ON users (email);
        """
        diff = diff_schemas(BASE, target)
        self.assertEqual([t.name for t in diff.added_tables], ["comments"])
        self.assertEqual([t.name for t in diff.dropped_tables], ["posts"])
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "created_at")])
        self.assertEqual([(t, c.name) for t, c in diff.dropped_columns], [("users", "nickname")])
        self.assertEqual(len(diff.changed_columns), 1)
        change = diff.changed_columns[0]
        self.assertEqual((change.before.data_type, change.after.data_type), ("VARCHAR(100)", "VARCHAR(255)"))
        self.assertTrue(change.type_changed)
        self.assertEqual([i.name for i in diff.added_indexes], ["users_email_idx"])
        self.assertEqual([i.name for i in diff.dropped_indexes], ["posts_author_idx"])
        json.dumps(diff.to_dict())

    def test_diff_is_deterministic(self) -> None:
        target = "CREATE TABLE z (a INT); CREATE TABLE y (a INT); CREATE TABLE users (id INT PRIMARY KEY);"
        first = plan_migration(BASE, target).to_dict()
        second = plan_migration(parse_schema(BASE), parse_schema(target)).to_dict()
        self.assertEqual(first, second)
        self.assertEqual(
            json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True)
        )

    def test_type_widening_rules(self) -> None:
        self.assertTrue(is_widening_type_change("VARCHAR(10)", "VARCHAR(20)"))
        self.assertTrue(is_widening_type_change("VARCHAR(10)", "TEXT"))
        self.assertTrue(is_widening_type_change("SMALLINT", "BIGINT"))
        self.assertTrue(is_widening_type_change("INTEGER", "NUMERIC"))
        self.assertTrue(is_widening_type_change("NUMERIC(8,2)", "NUMERIC(10,3)"))
        self.assertTrue(is_widening_type_change("REAL", "DOUBLE PRECISION"))
        self.assertFalse(is_widening_type_change("VARCHAR(20)", "VARCHAR(10)"))
        self.assertFalse(is_widening_type_change("BIGINT", "INTEGER"))
        self.assertFalse(is_widening_type_change("NUMERIC(10,2)", "NUMERIC(10,3)"))
        self.assertFalse(is_widening_type_change("TEXT", "INTEGER"))


class TestAdditiveChanges(unittest.TestCase):
    def test_nullable_column_and_new_table_are_safe(self) -> None:
        target = BASE + """
        CREATE TABLE tags (id INT PRIMARY KEY, post_id BIGINT NOT NULL REFERENCES posts);
        CREATE INDEX tags_post_idx ON tags (post_id);
        """
        target = target.replace("nickname TEXT", "nickname TEXT, bio TEXT, score INT NOT NULL DEFAULT 0")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [op.kind for op in plan.operations],
            ["create_table", "add_column", "add_column", "create_index", "add_foreign_key"],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertTrue(plan.fully_reversible)
        create = plan.operations[0]
        self.assertTrue(create.forward_sql.startswith("CREATE TABLE tags ("))
        self.assertNotIn("FOREIGN KEY", create.forward_sql)
        self.assertEqual(create.rollback_sql, "DROP TABLE tags;")
        self.assertEqual(
            plan.operations[1].forward_sql, "ALTER TABLE users ADD COLUMN bio TEXT;"
        )
        self.assertEqual(
            plan.operations[2].forward_sql,
            "ALTER TABLE users ADD COLUMN score INTEGER DEFAULT 0 NOT NULL;",
        )
        self.assertEqual(
            plan.operations[4].forward_sql,
            "ALTER TABLE tags ADD CONSTRAINT tags_post_id_fkey FOREIGN KEY (post_id) "
            "REFERENCES posts (id);",
        )
        self.assertEqual([op.step for op in plan.operations], [1, 2, 3, 4, 5])

    def test_not_null_column_without_default_warns(self) -> None:
        plan = plan_migration(BASE, BASE.replace("nickname TEXT", "nickname TEXT, code TEXT NOT NULL"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("add_column", LOCK_WARNING))
        self.assertEqual(op.rollback_sql, "ALTER TABLE users DROP COLUMN code;")

    def test_index_on_existing_table_warns(self) -> None:
        plan = plan_migration(BASE, BASE + "CREATE UNIQUE INDEX users_email_uq ON users (email);")
        (op,) = plan.operations
        self.assertEqual(op.kind, "create_index")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, "CREATE UNIQUE INDEX users_email_uq ON users (email);")
        self.assertEqual(op.rollback_sql, "DROP INDEX users_email_uq;")

    def test_constraint_and_fk_additions_on_existing_tables_warn(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT UNIQUE CHECK (nickname <> '')")
        target = target.replace("title VARCHAR(200)", "title VARCHAR(200), editor_id INT REFERENCES users")
        plan = plan_migration(BASE, target)
        kinds = [(op.kind, op.target, op.risk) for op in plan.operations]
        self.assertEqual(
            kinds,
            [
                ("add_column", "editor_id", SAFE),
                ("add_constraint", "users_nickname_check", LOCK_WARNING),
                ("add_constraint", "users_nickname_key", LOCK_WARNING),
                ("add_foreign_key", "posts_editor_id_fkey", LOCK_WARNING),
            ],
        )
        self.assertEqual(
            plan.operations[1].forward_sql,
            "ALTER TABLE users ADD CONSTRAINT users_nickname_check CHECK (nickname <> '');",
        )


class TestDestructiveChanges(unittest.TestCase):
    def test_column_drop_is_destructive_without_rollback(self) -> None:
        plan = plan_migration(BASE, BASE.replace(",\n    nickname TEXT", ""))
        (op,) = plan.operations
        self.assertEqual(op.kind, "drop_column")
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertEqual(op.forward_sql, "ALTER TABLE users DROP COLUMN nickname;")
        self.assertIsNone(op.rollback_sql)
        self.assertFalse(op.reversible)
        self.assertFalse(plan.fully_reversible)
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.max_risk, DESTRUCTIVE)
        self.assertEqual(plan.irreversible_operations, (op,))

    def test_drop_table_comes_last_and_drops_dependent_fk_first(self) -> None:
        plan = plan_migration(
            BASE + "CREATE TABLE audit (id INT);",
            "CREATE TABLE audit (id INT);",
        )
        kinds = [(op.kind, op.target) for op in plan.operations]
        self.assertEqual(
            kinds,
            [
                ("drop_foreign_key", "posts_author_id_fkey"),
                ("drop_table", "posts"),
                ("drop_table", "users"),
            ],
        )
        self.assertEqual(plan.operations[0].risk, SAFE)
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations[1:]))

    def test_narrowing_type_change_is_destructive(self) -> None:
        plan = plan_migration(BASE, BASE.replace("email VARCHAR(100)", "email VARCHAR(50)"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", DESTRUCTIVE))
        self.assertEqual(op.forward_sql, "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(50);")
        self.assertIsNone(op.rollback_sql)

    def test_widening_type_change_is_reversible_lock_warning(self) -> None:
        plan = plan_migration(BASE, BASE.replace("email VARCHAR(100)", "email VARCHAR(300)"))
        (op,) = plan.operations
        self.assertEqual((op.kind, op.risk), ("alter_column_type", LOCK_WARNING))
        self.assertEqual(op.rollback_sql, "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);")

    def test_allow_destructive_false_raises(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "")
        with self.assertRaises(DestructiveMigrationError) as ctx:
            plan_migration(BASE, target, allow_destructive=False)
        self.assertEqual(ctx.exception.code, "destructive_migration")
        self.assertEqual([op.target for op in ctx.exception.operations], ["nickname"])
        safe_target = BASE.replace("nickname TEXT", "nickname TEXT, bio TEXT")
        self.assertEqual(len(plan_migration(BASE, safe_target, allow_destructive=False).operations), 1)


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_dropped_then_recreated(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_author_idx ON posts (author_id);",
            "CREATE INDEX posts_author_idx ON posts (author_id, id DESC);",
        )
        diff = diff_schemas(BASE, target)
        self.assertEqual([after.name for _, after in diff.changed_indexes], ["posts_author_idx"])
        plan = plan_migration(BASE, target)
        drop, create = plan.operations
        self.assertEqual((drop.kind, drop.risk), ("drop_index", SAFE))
        self.assertEqual(drop.forward_sql, "DROP INDEX posts_author_idx;")
        self.assertEqual(drop.rollback_sql, "CREATE INDEX posts_author_idx ON posts (author_id);")
        self.assertEqual((create.kind, create.risk), ("create_index", LOCK_WARNING))
        self.assertEqual(
            create.forward_sql, "CREATE INDEX posts_author_idx ON posts (author_id, id DESC);"
        )
        self.assertIn("rebuild", create.reason)
        self.assertEqual(
            plan.rollback_sql,
            (
                "DROP INDEX posts_author_idx;",
                "CREATE INDEX posts_author_idx ON posts (author_id);",
            ),
        )

    def test_uniqueness_change_triggers_rebuild(self) -> None:
        target = BASE.replace("CREATE INDEX posts_author_idx", "CREATE UNIQUE INDEX posts_author_idx")
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], ["drop_index", "create_index"])
        self.assertTrue(plan.operations[1].forward_sql.startswith("CREATE UNIQUE INDEX"))

    def test_dropped_index_is_safe_and_reversible(self) -> None:
        target = BASE.replace("CREATE INDEX posts_author_idx ON posts (author_id);", "")
        (op,) = plan_migration(BASE, target).operations
        self.assertEqual((op.kind, op.risk), ("drop_index", SAFE))
        self.assertEqual(op.rollback_sql, "CREATE INDEX posts_author_idx ON posts (author_id);")

    def test_indexes_of_dropped_tables_are_not_dropped_separately(self) -> None:
        target = "CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL, nickname TEXT);"
        plan = plan_migration(BASE, target)
        self.assertEqual([op.kind for op in plan.operations], ["drop_table"])


class TestRollback(unittest.TestCase):
    def test_rollback_reverses_lossless_plan(self) -> None:
        target = BASE.replace("nickname TEXT", "nickname TEXT DEFAULT 'anon', bio TEXT")
        target = target.replace("email VARCHAR(100) NOT NULL", "email VARCHAR(100)")
        target += "CREATE TABLE tags (id INT PRIMARY KEY, user_id INT REFERENCES users);"
        plan = plan_migration(BASE, target)
        self.assertTrue(plan.fully_reversible)
        self.assertNotEqual(plan.max_risk, DESTRUCTIVE)
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE tags (\n  id INTEGER NOT NULL,\n  "
                "CONSTRAINT tags_pkey PRIMARY KEY (id)\n);".replace(
                    "id INTEGER NOT NULL,\n  ", "id INTEGER NOT NULL,\n  user_id INTEGER,\n  "
                ),
                "ALTER TABLE users ADD COLUMN bio TEXT;",
                "ALTER TABLE users ALTER COLUMN email DROP NOT NULL;",
                "ALTER TABLE users ALTER COLUMN nickname SET DEFAULT 'anon';",
                "ALTER TABLE tags ADD CONSTRAINT tags_user_id_fkey FOREIGN KEY (user_id) "
                "REFERENCES users (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE tags DROP CONSTRAINT tags_user_id_fkey;",
                "ALTER TABLE users ALTER COLUMN nickname DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users DROP COLUMN bio;",
                "DROP TABLE tags;",
            ),
        )
        self.assertEqual(plan.render_rollback(), "\n".join(plan.rollback_sql) + "\n")

    def test_changed_foreign_key_round_trips(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE SET NULL").replace(
            "author_id INT NOT NULL", "author_id INT"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [op.kind for op in plan.operations],
            ["drop_foreign_key", "drop_not_null", "add_foreign_key"],
        )
        self.assertEqual(
            plan.operations[0].rollback_sql,
            "ALTER TABLE posts ADD CONSTRAINT posts_author_id_fkey FOREIGN KEY (author_id) "
            "REFERENCES users (id) ON DELETE CASCADE;",
        )
        self.assertTrue(plan.fully_reversible)

    def test_mixed_plan_keeps_only_lossless_rollbacks(self) -> None:
        target = BASE.replace(",\n    nickname TEXT", "").replace("nickname", "x")
        target = target.replace("email VARCHAR(100)", "email VARCHAR(120)")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            [(op.kind, op.risk) for op in plan.operations],
            [("alter_column_type", LOCK_WARNING), ("drop_column", DESTRUCTIVE)],
        )
        self.assertEqual(
            plan.rollback_sql, ("ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",)
        )
        self.assertFalse(plan.fully_reversible)
        self.assertEqual(plan.risk_counts, {SAFE: 0, LOCK_WARNING: 1, DESTRUCTIVE: 1})

    def test_every_operation_has_a_known_risk(self) -> None:
        target = """
        CREATE TABLE users (id BIGINT PRIMARY KEY, email TEXT, extra INT NOT NULL);
        CREATE TABLE z (id INT PRIMARY KEY, u BIGINT REFERENCES users);
        CREATE INDEX z_u ON z (u);
        """
        plan = plan_migration(BASE, target)
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            if op.risk == DESTRUCTIVE:
                self.assertIsNone(op.rollback_sql)
            else:
                self.assertIsNotNone(op.rollback_sql)
        payload = plan.to_dict()
        self.assertEqual(payload["max_risk"], DESTRUCTIVE)
        json.dumps(payload)


if __name__ == "__main__":
    unittest.main()
