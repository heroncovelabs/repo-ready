import unittest
from dataclasses import FrozenInstanceError

from repo_ready.migration_planner_l23_a02 import (
    DESTRUCTIVE,
    LOCK_WARNING,
    OPERATION_KINDS,
    RISK_LEVELS,
    SAFE,
    MigrationPlan,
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
    DdlParseError,
    Index,
    SchemaError,
    SchemaValidationError,
    Table,
    build_schema,
    normalize_type,
    parse_schema,
    quote_identifier,
    render_create_index,
    render_create_table,
)

BASE = """
CREATE TABLE users (
    id INT PRIMARY KEY,
    email VARCHAR(100) NOT NULL UNIQUE,
    legacy TEXT
);
CREATE TABLE posts (
    id BIGINT PRIMARY KEY,
    user_id INT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    title TEXT
);
CREATE INDEX posts_user_idx ON posts (user_id);
"""


def kinds(plan: MigrationPlan) -> list[tuple[str, str, str]]:
    return [(op.kind, op.table, op.name) for op in plan.operations]


def op_for(plan: MigrationPlan, kind: str, name: str):
    matches = [op for op in plan.operations if op.kind == kind and op.name == name]
    if len(matches) != 1:
        raise AssertionError(f"expected exactly one {kind} {name}, got {kinds(plan)}")
    return matches[0]


class TestParser(unittest.TestCase):
    def test_parses_tables_columns_and_normalizes(self) -> None:
        schema = parse_schema(
            """
            -- comment
            /* block
               comment */
            create table if not exists Accounts (
                ID int4 primary key,
                "Display Name" character varying ( 64 ) not null,
                balance decimal(10, 2) default -1,
                active bool default TRUE,
                created timestamp default now()
            );
            """
        )
        self.assertEqual(schema.table_names, ("accounts",))
        table = schema.table("accounts")
        assert table is not None
        self.assertEqual(table.column_names, ("id", "Display Name", "balance", "active", "created"))
        self.assertEqual(
            [c.type for c in table.columns],
            ["INTEGER", "VARCHAR(64)", "NUMERIC(10,2)", "BOOLEAN", "TIMESTAMP"],
        )
        self.assertEqual(table.column("id"), Column("id", "INTEGER", nullable=False))
        self.assertFalse(table.column("Display Name").nullable)  # type: ignore[union-attr]
        self.assertEqual(table.column("balance").default, "-1")  # type: ignore[union-attr]
        self.assertEqual(table.column("active").default, "TRUE")  # type: ignore[union-attr]
        self.assertEqual(table.column("created").default, "now()")  # type: ignore[union-attr]

    def test_inline_and_table_constraints_are_normalized(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE users (id INT, email TEXT UNIQUE, age INT CHECK (age >= 0), PRIMARY KEY (id));
            CREATE TABLE posts (
                id INT,
                author INT REFERENCES users,
                CONSTRAINT posts_pk PRIMARY KEY (id),
                CHECK (id > 0),
                editor INT,
                FOREIGN KEY (editor) REFERENCES users (id) ON UPDATE SET NULL
            );
            """
        )
        users = schema.table("users")
        posts = schema.table("posts")
        assert users is not None and posts is not None
        self.assertEqual(
            [(c.name, c.kind, c.columns) for c in users.constraints],
            [("users_email_key", UNIQUE, ("email",)), ("users_age_check", CHECK, ("age",)), ("users_pkey", PRIMARY_KEY, ("id",))],
        )
        self.assertEqual(users.constraint("users_age_check").expression, "age >= 0")  # type: ignore[union-attr]
        self.assertFalse(users.column("id").nullable)  # type: ignore[union-attr]
        # Implicit reference columns resolve to the target's primary key.
        fk = posts.constraint("posts_author_fkey")
        assert fk is not None
        self.assertEqual((fk.kind, fk.ref_table, fk.ref_columns), (FOREIGN_KEY, "users", ("id",)))
        self.assertEqual(posts.primary_key.name, "posts_pk")  # type: ignore[union-attr]
        self.assertEqual(posts.constraint("posts_check1").expression, "id > 0")  # type: ignore[union-attr]
        editor = posts.constraint("posts_editor_fkey")
        assert editor is not None
        self.assertEqual((editor.ref_columns, editor.on_update, editor.on_delete), (("id",), "SET NULL", None))

    def test_duplicate_default_fk_names_fail_closed(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(
                """
                CREATE TABLE users (id INT PRIMARY KEY);
                CREATE TABLE posts (id INT, a INT REFERENCES users, FOREIGN KEY (a) REFERENCES users (id));
                """
            )
        self.assertEqual(ctx.exception.code, "duplicate_constraint")

    def test_indexes(self) -> None:
        schema = parse_schema(
            """
            CREATE TABLE t (a INT, b INT);
            CREATE UNIQUE INDEX IF NOT EXISTS t_ab ON t USING btree (a, b DESC) WHERE a IS NOT NULL;
            CREATE INDEX t_b ON t (b);
            """
        )
        self.assertEqual([i.name for i in schema.indexes], ["t_ab", "t_b"])
        index = schema.index("t_ab")
        assert index is not None
        self.assertEqual(index, Index("t_ab", "t", ("a", "b"), unique=True, descending=(False, True), where="a IS NOT NULL"))
        self.assertEqual(render_create_index(index), "CREATE UNIQUE INDEX t_ab ON t (a, b DESC) WHERE a IS NOT NULL;")
        self.assertEqual(schema.indexes_for("t"), schema.indexes)

    def test_parse_is_deterministic_and_order_independent(self) -> None:
        one = parse_schema("CREATE TABLE b (x INT); CREATE TABLE a (y INT);")
        two = parse_schema("create table a (y integer);\ncreate table b (x int4);")
        self.assertEqual(one, two)
        self.assertEqual(one.to_dict(), two.to_dict())

    def test_string_literals_with_semicolons_and_quotes(self) -> None:
        schema = parse_schema("CREATE TABLE t (s TEXT DEFAULT 'a;b''c', n INT);")
        self.assertEqual(schema.table("t").column("s").default, "'a;b''c'")  # type: ignore[union-attr]
        self.assertEqual(schema.table("t").column_names, ("s", "n"))  # type: ignore[union-attr]

    def test_unsupported_syntax_raises_parse_error(self) -> None:
        bad = [
            "DROP TABLE users;",
            "CREATE VIEW v AS SELECT 1;",
            "CREATE TABLE t (a INT) ENGINE=InnoDB;",
            "CREATE TABLE t (a INT COLLATE \"C\");",
            "CREATE TABLE t (a INT;",
            "CREATE TABLE t (a 'x');",
            "CREATE TABLE t (a);",
            "CREATE TABLE t (a INT NULL NOT NULL);",
            "CREATE TABLE t (a INT); CREATE INDEX i ON t (lower(a));",
            "CREATE TABLE t (a INT); CREATE INDEX i ON t USING gin (a);",
            "CREATE TABLE t (s TEXT DEFAULT 'oops);",
            "/* never closed",
        ]
        for ddl in bad:
            with self.subTest(ddl=ddl):
                with self.assertRaises(DdlParseError) as ctx:
                    parse_schema(ddl)
                self.assertIsInstance(ctx.exception, SchemaError)
                self.assertIsInstance(ctx.exception, ValueError)

    def test_empty_ddl_is_empty_schema(self) -> None:
        schema = parse_schema("-- nothing\n;;\n")
        self.assertEqual(schema.tables, ())
        self.assertEqual(schema.indexes, ())

    def test_render_create_table_round_trips(self) -> None:
        schema = parse_schema(BASE)
        rendered = "\n".join(render_create_table(t) for t in schema.tables)
        rendered += "\n" + "\n".join(render_create_index(i) for i in schema.indexes)
        self.assertEqual(parse_schema(rendered), schema)

    def test_normalize_type_and_quoting(self) -> None:
        self.assertEqual(normalize_type(" numeric ( 12 , 4 ) "), "NUMERIC(12,4)")
        self.assertEqual(normalize_type("int8"), "BIGINT")
        self.assertEqual(normalize_type("timestamp with time zone"), "TIMESTAMPTZ")
        self.assertEqual(normalize_type("int[]"), "INTEGER[]")
        self.assertEqual(quote_identifier("users"), "users")
        self.assertEqual(quote_identifier("User"), '"User"')
        self.assertEqual(quote_identifier("order"), '"order"')
        self.assertEqual(quote_identifier('a"b'), '"a""b"')

    def test_model_is_immutable(self) -> None:
        schema = parse_schema("CREATE TABLE t (a INT);")
        with self.assertRaises(FrozenInstanceError):
            schema.tables[0].name = "x"  # type: ignore[misc]


class TestValidation(unittest.TestCase):
    def assertInvalid(self, ddl: str, code: str) -> SchemaValidationError:
        with self.assertRaises(SchemaValidationError) as ctx:
            parse_schema(ddl)
        self.assertEqual(ctx.exception.code, code, str(ctx.exception))
        self.assertIsInstance(ctx.exception, SchemaError)
        return ctx.exception

    def test_duplicate_table(self) -> None:
        err = self.assertInvalid("CREATE TABLE t (a INT); CREATE TABLE T (b INT);", "duplicate_table")
        self.assertEqual(err.table, "t")

    def test_quoted_names_are_distinct_from_folded_names(self) -> None:
        schema = parse_schema('CREATE TABLE t (a INT); CREATE TABLE "T" (b INT);')
        self.assertEqual(schema.table_names, ("T", "t"))

    def test_duplicate_column(self) -> None:
        err = self.assertInvalid("CREATE TABLE t (a INT, b INT, A TEXT);", "duplicate_column")
        self.assertEqual((err.table, err.column), ("t", "a"))

    def test_duplicate_index_and_index_constraint_name_clash(self) -> None:
        self.assertInvalid("CREATE TABLE t (a INT); CREATE INDEX i ON t (a); CREATE INDEX i ON t (a);", "duplicate_index")
        self.assertInvalid("CREATE TABLE t (a INT PRIMARY KEY); CREATE INDEX t_pkey ON t (a);", "duplicate_index")

    def test_unknown_references(self) -> None:
        self.assertInvalid("CREATE TABLE t (a INT); CREATE INDEX i ON missing (a);", "unknown_table")
        self.assertInvalid("CREATE TABLE t (a INT); CREATE INDEX i ON t (b);", "unknown_column")
        self.assertInvalid("CREATE TABLE t (a INT, PRIMARY KEY (b));", "unknown_column")
        self.assertInvalid("CREATE TABLE t (a INT, UNIQUE (a, a));", "duplicate_column")

    def test_multiple_primary_keys(self) -> None:
        self.assertInvalid("CREATE TABLE t (a INT PRIMARY KEY, b INT, PRIMARY KEY (b));", "multiple_primary_keys")

    def test_invalid_foreign_key_targets(self) -> None:
        cases = {
            "unknown table": "CREATE TABLE t (a INT REFERENCES nope (id));",
            "unknown column": "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (a INT REFERENCES u (missing));",
            "no primary key": "CREATE TABLE u (id INT); CREATE TABLE t (a INT REFERENCES u);",
            "not a key": "CREATE TABLE u (id INT PRIMARY KEY, x INT); CREATE TABLE t (a INT REFERENCES u (x));",
            "arity": "CREATE TABLE u (id INT PRIMARY KEY); CREATE TABLE t (a INT, b INT, FOREIGN KEY (a, b) REFERENCES u (id));",
        }
        for label, ddl in cases.items():
            with self.subTest(label):
                err = self.assertInvalid(ddl, "invalid_foreign_key")
                self.assertEqual(err.table, "t")

    def test_foreign_key_to_unique_constraint_or_unique_index_is_valid(self) -> None:
        parse_schema("CREATE TABLE u (id INT PRIMARY KEY, code TEXT UNIQUE); CREATE TABLE t (c TEXT REFERENCES u (code));")
        parse_schema(
            "CREATE TABLE u (id INT, code TEXT); CREATE UNIQUE INDEX u_code ON u (code);"
            " CREATE TABLE t (c TEXT REFERENCES u (code));"
        )
        # A partial unique index does not make a valid FK target.
        self.assertInvalid(
            "CREATE TABLE u (code TEXT); CREATE UNIQUE INDEX u_code ON u (code) WHERE code IS NOT NULL;"
            " CREATE TABLE t (c TEXT REFERENCES u (code));",
            "invalid_foreign_key",
        )

    def test_self_reference_is_valid(self) -> None:
        schema = parse_schema("CREATE TABLE node (id INT PRIMARY KEY, parent INT REFERENCES node);")
        self.assertEqual(schema.table("node").foreign_keys[0].ref_columns, ("id",))  # type: ignore[union-attr]

    def test_build_schema_validates_programmatic_models(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([Table("t", (Column("a", "INTEGER"), Column("a", "TEXT")))])
        self.assertEqual(ctx.exception.code, "duplicate_column")
        with self.assertRaises(SchemaValidationError) as ctx:
            build_schema([Table("t", ())])
        self.assertEqual(ctx.exception.code, "empty_table")

    def test_planner_fails_closed_on_invalid_input(self) -> None:
        with self.assertRaises(SchemaValidationError) as ctx:
            plan_migration(BASE, "CREATE TABLE posts (id INT, user_id INT REFERENCES users (id));")
        self.assertEqual(ctx.exception.code, "invalid_foreign_key")
        with self.assertRaises(SchemaValidationError):
            diff_schemas("CREATE TABLE t (a INT, a INT);", "CREATE TABLE t (a INT);")
        with self.assertRaises(TypeError):
            plan_migration(None, BASE)  # type: ignore[arg-type]

    def test_unknown_validation_code_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SchemaValidationError("made_up", "x")


class TestDiff(unittest.TestCase):
    def test_identical_schemas_have_empty_diff_and_plan(self) -> None:
        diff = diff_schemas(BASE, BASE)
        self.assertTrue(diff.is_empty)
        plan = plan_migration(BASE, BASE)
        self.assertEqual(plan.operations, ())
        self.assertEqual(plan.forward_sql, ())
        self.assertEqual(plan.rollback_sql, ())
        self.assertIsNone(plan.max_risk)
        self.assertEqual(plan.forward_script(), "")
        self.assertTrue(plan.fully_reversible)

    def test_alias_types_are_not_changes(self) -> None:
        self.assertTrue(diff_schemas("CREATE TABLE t (a INT, b BOOL);", "create table t (a integer, b boolean);").is_empty)

    def test_detects_all_change_categories(self) -> None:
        target = """
        CREATE TABLE users (
            id BIGINT PRIMARY KEY,
            email VARCHAR(100) UNIQUE,
            nickname TEXT
        );
        CREATE TABLE tags (id INT PRIMARY KEY, label TEXT NOT NULL);
        CREATE INDEX users_nick_idx ON users (nickname);
        """
        diff = diff_schemas(BASE, target)
        self.assertEqual([t.name for t in diff.added_tables], ["tags"])
        self.assertEqual([t.name for t in diff.dropped_tables], ["posts"])
        self.assertEqual([(t, c.name) for t, c in diff.added_columns], [("users", "nickname")])
        self.assertEqual([(t, c.name) for t, c in diff.dropped_columns], [("users", "legacy")])
        self.assertEqual([(c.table, c.name) for c in diff.type_changes], [("users", "id")])
        email = [c for c in diff.changed_columns if c.name == "email"][0]
        self.assertTrue(email.nullability_changed)
        self.assertFalse(email.type_changed)
        self.assertEqual([i.name for i in diff.added_indexes], ["users_nick_idx"])
        # The index on the dropped table goes away with DROP TABLE, not separately.
        self.assertEqual(diff.dropped_indexes, ())
        self.assertEqual(
            diff.to_dict()["changed_columns"],
            [
                {"column": "users.email", "type": None, "nullable": [False, True], "default": None},
                {"column": "users.id", "type": ["INTEGER", "BIGINT"], "nullable": None, "default": None},
            ],
        )

    def test_index_definition_change_is_detected(self) -> None:
        target = BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", "CREATE INDEX posts_user_idx ON posts (user_id, title);")
        diff = diff_schemas(BASE, target)
        self.assertEqual([(b.columns, a.columns) for b, a in diff.changed_indexes], [(("user_id",), ("user_id", "title"))])

    def test_diff_is_deterministic(self) -> None:
        target = "CREATE TABLE z (a INT); CREATE TABLE a (a INT); CREATE TABLE m (a INT);"
        results = {repr(plan_migration("", target).to_dict()) for _ in range(5)}
        self.assertEqual(len(results), 1)
        self.assertEqual([op.table for op in plan_migration("", target).operations], ["a", "m", "z"])


class TestAdditiveChanges(unittest.TestCase):
    def test_create_table_with_fk_is_safe_and_reversible(self) -> None:
        target = BASE + "CREATE TABLE comments (id INT PRIMARY KEY, post_id BIGINT REFERENCES posts, body TEXT NOT NULL);"
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("create_table", "comments", "comments"), ("add_constraint", "comments", "comments_post_id_fkey")],
        )
        self.assertTrue(all(op.risk == SAFE for op in plan.operations))
        self.assertEqual(
            plan.forward_sql,
            (
                "CREATE TABLE comments (\n  id INTEGER NOT NULL,\n  post_id BIGINT,\n  body TEXT NOT NULL,\n"
                "  CONSTRAINT comments_pkey PRIMARY KEY (id)\n);",
                "ALTER TABLE comments ADD CONSTRAINT comments_post_id_fkey FOREIGN KEY (post_id) REFERENCES posts (id);",
            ),
        )
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE comments DROP CONSTRAINT comments_post_id_fkey;", "DROP TABLE comments;"),
        )
        self.assertTrue(plan.fully_reversible)
        self.assertEqual(plan.max_risk, SAFE)

    def test_mutually_referencing_new_tables_are_creatable(self) -> None:
        target = """
        CREATE TABLE a (id INT PRIMARY KEY, b_id INT REFERENCES b);
        CREATE TABLE b (id INT PRIMARY KEY, a_id INT REFERENCES a);
        """
        plan = plan_migration("", target)
        self.assertEqual(
            [op.kind for op in plan.operations], ["create_table", "create_table", "add_constraint", "add_constraint"]
        )

    def test_add_columns_risk(self) -> None:
        target = BASE.replace(
            "legacy TEXT\n",
            "legacy TEXT,\n    bio TEXT,\n    score INT NOT NULL DEFAULT 0,\n    tenant INT NOT NULL\n",
        )
        plan = plan_migration(BASE, target)
        self.assertEqual([op.name for op in plan.operations], ["bio", "score", "tenant"])
        self.assertEqual(op_for(plan, "add_column", "bio").risk, SAFE)
        score = op_for(plan, "add_column", "score")
        self.assertEqual(score.risk, SAFE)
        self.assertEqual(score.forward_sql, ("ALTER TABLE users ADD COLUMN score INTEGER NOT NULL DEFAULT 0;",))
        self.assertEqual(score.rollback_sql, ("ALTER TABLE users DROP COLUMN score;",))
        self.assertEqual(op_for(plan, "add_column", "tenant").risk, LOCK_WARNING)
        self.assertEqual(plan.max_risk, LOCK_WARNING)
        self.assertFalse(plan.has_destructive)

    def test_add_column_with_unique_constraint_on_existing_table(self) -> None:
        target = BASE.replace("legacy TEXT\n", "legacy TEXT,\n    handle TEXT UNIQUE\n")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users", "handle"), ("add_constraint", "users", "users_handle_key")])
        self.assertEqual(op_for(plan, "add_constraint", "users_handle_key").risk, LOCK_WARNING)
        self.assertEqual(
            plan.rollback_sql,
            ("ALTER TABLE users DROP CONSTRAINT users_handle_key;", "ALTER TABLE users DROP COLUMN handle;"),
        )

    def test_new_index_on_existing_table_warns(self) -> None:
        target = BASE + "CREATE INDEX posts_title_idx ON posts (title);"
        plan = plan_migration(BASE, target)
        op = op_for(plan, "create_index", "posts_title_idx")
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(op.forward_sql, ("CREATE INDEX posts_title_idx ON posts (title);",))
        self.assertEqual(op.rollback_sql, ("DROP INDEX posts_title_idx;",))


class TestDestructiveChanges(unittest.TestCase):
    def test_drop_column_is_destructive_without_rollback(self) -> None:
        target = BASE.replace("    email VARCHAR(100) NOT NULL UNIQUE,\n    legacy TEXT\n", "    email VARCHAR(100) NOT NULL UNIQUE\n")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("drop_column", "users", "legacy")])
        op = plan.operations[0]
        self.assertEqual(op.risk, DESTRUCTIVE)
        self.assertFalse(op.reversible)
        self.assertEqual(op.forward_sql, ("ALTER TABLE users DROP COLUMN legacy;",))
        self.assertEqual(plan.rollback_sql, ())
        self.assertEqual(plan.irreversible_operations, (op,))
        self.assertFalse(plan.fully_reversible)
        self.assertTrue(plan.has_destructive)

    def test_drop_indexed_constrained_column_drops_dependents_first(self) -> None:
        target = """
        CREATE TABLE users (id INT PRIMARY KEY, email VARCHAR(100) NOT NULL UNIQUE, legacy TEXT);
        CREATE TABLE posts (id BIGINT PRIMARY KEY, title TEXT);
        """
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "posts", "posts_user_id_fkey"),
                ("drop_index", "posts", "posts_user_idx"),
                ("drop_column", "posts", "user_id"),
            ],
        )
        self.assertEqual([op.risk for op in plan.operations], [SAFE, SAFE, DESTRUCTIVE])

    def test_drop_tables_in_dependency_order(self) -> None:
        plan = plan_migration(BASE, "")
        self.assertEqual(kinds(plan), [("drop_table", "posts", "posts"), ("drop_table", "users", "users")])
        self.assertEqual(plan.forward_sql, ("DROP TABLE posts;", "DROP TABLE users;"))
        self.assertTrue(all(op.risk == DESTRUCTIVE for op in plan.operations))
        self.assertEqual(plan.rollback_sql, ())

    def test_dropping_referenced_table_requires_removing_fk_first(self) -> None:
        target = "CREATE TABLE posts (id BIGINT PRIMARY KEY, user_id INT NOT NULL, title TEXT);"
        plan = plan_migration(BASE, target)
        names = [op.kind for op in plan.operations]
        self.assertEqual(names[0], "drop_constraint")
        self.assertEqual(names[-1], "drop_table")
        self.assertEqual(op_for(plan, "drop_index", "posts_user_idx").table, "posts")

    def test_type_changes(self) -> None:
        target = BASE.replace("email VARCHAR(100)", "email VARCHAR(20)").replace("id INT PRIMARY KEY", "id BIGINT PRIMARY KEY", 1)
        plan = plan_migration(BASE, target)
        widen = op_for(plan, "alter_column_type", "id")
        narrow = op_for(plan, "alter_column_type", "email")
        self.assertEqual(widen.risk, LOCK_WARNING)
        self.assertEqual(widen.forward_sql, ("ALTER TABLE users ALTER COLUMN id TYPE BIGINT;",))
        self.assertEqual(widen.rollback_sql, ("ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",))
        self.assertEqual(narrow.risk, DESTRUCTIVE)
        self.assertEqual(narrow.rollback_sql, ())
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",))

    def test_is_widening(self) -> None:
        widening = [
            ("SMALLINT", "INTEGER"),
            ("INTEGER", "BIGINT"),
            ("INTEGER", "NUMERIC"),
            ("INTEGER", "NUMERIC(12,2)"),
            ("VARCHAR(10)", "VARCHAR(20)"),
            ("VARCHAR(10)", "TEXT"),
            ("VARCHAR(10)", "VARCHAR"),
            ("NUMERIC(10,2)", "NUMERIC(12,3)"),
            ("REAL", "DOUBLE PRECISION"),
        ]
        narrowing = [
            ("BIGINT", "INTEGER"),
            ("TEXT", "VARCHAR(10)"),
            ("VARCHAR", "VARCHAR(10)"),
            ("VARCHAR(20)", "VARCHAR(10)"),
            ("NUMERIC(10,2)", "NUMERIC(10,3)"),
            ("INTEGER", "NUMERIC(5,0)"),
            ("TEXT", "INTEGER"),
            ("CHAR(5)", "TEXT"),
            ("INTEGER[]", "BIGINT[]"),
        ]
        for before, after in widening:
            with self.subTest(before=before, after=after):
                self.assertTrue(is_widening(before, after))
        for before, after in narrowing:
            with self.subTest(before=before, after=after):
                self.assertFalse(is_widening(before, after))


class TestIndexRebuilds(unittest.TestCase):
    def test_changed_index_is_rebuilt_with_lossless_rollback(self) -> None:
        target = BASE.replace(
            "CREATE INDEX posts_user_idx ON posts (user_id);", "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);"
        )
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("rebuild_index", "posts", "posts_user_idx")])
        op = plan.operations[0]
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql,
            ("DROP INDEX posts_user_idx;", "CREATE UNIQUE INDEX posts_user_idx ON posts (user_id, title);"),
        )
        self.assertEqual(op.rollback_sql, ("DROP INDEX posts_user_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"))
        self.assertTrue(plan.fully_reversible)

    def test_partial_and_ordering_changes_trigger_rebuild(self) -> None:
        for replacement in (
            "CREATE INDEX posts_user_idx ON posts (user_id DESC);",
            "CREATE INDEX posts_user_idx ON posts (user_id) WHERE title IS NOT NULL;",
        ):
            with self.subTest(replacement=replacement):
                target = BASE.replace("CREATE INDEX posts_user_idx ON posts (user_id);", replacement)
                self.assertEqual([op.kind for op in plan_migration(BASE, target).operations], ["rebuild_index"])

    def test_renamed_index_is_drop_plus_create(self) -> None:
        target = BASE.replace("posts_user_idx", "posts_author_idx")
        plan = plan_migration(BASE, target)
        self.assertEqual(
            kinds(plan),
            [("drop_index", "posts", "posts_user_idx"), ("create_index", "posts", "posts_author_idx")],
        )
        self.assertEqual(
            plan.rollback_sql,
            ("DROP INDEX posts_author_idx;", "CREATE INDEX posts_user_idx ON posts (user_id);"),
        )

    def test_changed_constraint_is_rebuilt(self) -> None:
        target = BASE.replace("ON DELETE CASCADE", "ON DELETE RESTRICT")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("rebuild_constraint", "posts", "posts_user_id_fkey")])
        op = plan.operations[0]
        self.assertEqual(op.risk, LOCK_WARNING)
        self.assertEqual(
            op.forward_sql,
            (
                "ALTER TABLE posts DROP CONSTRAINT posts_user_id_fkey;",
                "ALTER TABLE posts ADD CONSTRAINT posts_user_id_fkey FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE RESTRICT;",
            ),
        )
        self.assertEqual(op.rollback_sql[-1], op.forward_sql[1].replace("RESTRICT", "CASCADE"))


class TestRollbackGeneration(unittest.TestCase):
    TARGET = """
    CREATE TABLE users (
        id BIGINT PRIMARY KEY,
        email VARCHAR(255),
        legacy TEXT DEFAULT 'n/a',
        name TEXT NOT NULL DEFAULT ''
    );
    CREATE TABLE posts (
        id BIGINT PRIMARY KEY,
        user_id BIGINT NOT NULL REFERENCES users (id) ON DELETE CASCADE,
        title TEXT NOT NULL
    );
    CREATE INDEX posts_user_idx ON posts (user_id, id);
    CREATE TABLE audit (id INT PRIMARY KEY, user_id BIGINT REFERENCES users);
    CREATE INDEX audit_user_idx ON audit (user_id);
    """

    def test_full_plan_order_and_rollback(self) -> None:
        plan = plan_migration(BASE, self.TARGET)
        self.assertEqual(
            kinds(plan),
            [
                ("drop_constraint", "users", "users_email_key"),
                ("create_table", "audit", "audit"),
                ("add_column", "users", "name"),
                ("alter_column_nullability", "posts", "title"),
                ("alter_column_type", "posts", "user_id"),
                ("alter_column_type", "users", "email"),
                ("alter_column_nullability", "users", "email"),
                ("alter_column_type", "users", "id"),
                ("alter_column_default", "users", "legacy"),
                ("create_index", "audit", "audit_user_idx"),
                ("rebuild_index", "posts", "posts_user_idx"),
                ("add_constraint", "audit", "audit_user_id_fkey"),
            ],
        )
        for op in plan.operations:
            self.assertIn(op.risk, RISK_LEVELS)
            self.assertIn(op.kind, OPERATION_KINDS)
            self.assertTrue(op.reversible, op.kind)
        self.assertTrue(plan.fully_reversible)
        self.assertEqual(plan.max_risk, LOCK_WARNING)
        self.assertEqual(plan.risk_counts, {SAFE: 7, LOCK_WARNING: 5, DESTRUCTIVE: 0})
        self.assertEqual(
            plan.rollback_sql,
            (
                "ALTER TABLE audit DROP CONSTRAINT audit_user_id_fkey;",
                "DROP INDEX posts_user_idx;",
                "CREATE INDEX posts_user_idx ON posts (user_id);",
                "DROP INDEX audit_user_idx;",
                "ALTER TABLE users ALTER COLUMN legacy DROP DEFAULT;",
                "ALTER TABLE users ALTER COLUMN id TYPE INTEGER;",
                "ALTER TABLE users ALTER COLUMN email SET NOT NULL;",
                "ALTER TABLE users ALTER COLUMN email TYPE VARCHAR(100);",
                "ALTER TABLE posts ALTER COLUMN user_id TYPE INTEGER;",
                "ALTER TABLE posts ALTER COLUMN title DROP NOT NULL;",
                "ALTER TABLE users DROP COLUMN name;",
                "DROP TABLE audit;",
                "ALTER TABLE users ADD CONSTRAINT users_email_key UNIQUE (email);",
            ),
        )
        self.assertEqual(op_for(plan, "alter_column_default", "legacy").forward_sql, ("ALTER TABLE users ALTER COLUMN legacy SET DEFAULT 'n/a';",))
        self.assertEqual(op_for(plan, "alter_column_nullability", "title").risk, LOCK_WARNING)
        self.assertEqual(op_for(plan, "alter_column_nullability", "email").risk, SAFE)

    def test_rollback_of_rollback_restores_forward_plan(self) -> None:
        forward = plan_migration(BASE, self.TARGET)
        backward = plan_migration(self.TARGET, BASE)
        # Every rollback step of the forward plan is also a step of the reverse plan, except
        # the FK and index drops, which the reverse plan performs implicitly through DROP TABLE audit.
        self.assertEqual(
            set(forward.rollback_sql) - set(backward.forward_sql),
            {"ALTER TABLE audit DROP CONSTRAINT audit_user_id_fkey;", "DROP INDEX audit_user_idx;"},
        )
        self.assertIn("DROP TABLE audit;", backward.forward_sql)
        # Applying the reverse diff is destructive where the forward plan was additive.
        self.assertEqual(op_for(backward, "drop_table", "audit").risk, DESTRUCTIVE)
        self.assertEqual(op_for(backward, "drop_column", "name").risk, DESTRUCTIVE)

    def test_mixed_plan_rollback_skips_irreversible_steps(self) -> None:
        target = BASE.replace("    legacy TEXT\n", "    nickname TEXT\n")
        plan = plan_migration(BASE, target)
        self.assertEqual(kinds(plan), [("add_column", "users", "nickname"), ("drop_column", "users", "legacy")])
        self.assertEqual(plan.rollback_sql, ("ALTER TABLE users DROP COLUMN nickname;",))
        self.assertEqual([op.name for op in plan.irreversible_operations], ["legacy"])
        self.assertEqual(plan.operations_by_risk(DESTRUCTIVE), plan.irreversible_operations)
        with self.assertRaises(ValueError):
            plan.operations_by_risk("unknown")
        payload = plan.to_dict()
        self.assertEqual(payload["irreversible"], ["drop_column:users.legacy"])
        self.assertEqual(payload["max_risk"], DESTRUCTIVE)
        self.assertEqual(plan.forward_script(), "ALTER TABLE users ADD COLUMN nickname TEXT;\nALTER TABLE users DROP COLUMN legacy;\n")
        self.assertEqual(plan.rollback_script(), "ALTER TABLE users DROP COLUMN nickname;\n")

    def test_quoted_identifiers_in_sql(self) -> None:
        plan = plan_migration('CREATE TABLE "Order" (id INT);', 'CREATE TABLE "Order" (id INT, "Note" TEXT);')
        self.assertEqual(plan.forward_sql, ('ALTER TABLE "Order" ADD COLUMN "Note" TEXT;',))
        self.assertEqual(plan.rollback_sql, ('ALTER TABLE "Order" DROP COLUMN "Note";',))

    def test_accepts_schema_objects(self) -> None:
        base, target = parse_schema(BASE), parse_schema(self.TARGET)
        self.assertEqual(plan_migration(base, target), plan_migration(BASE, self.TARGET))


if __name__ == "__main__":
    unittest.main()
