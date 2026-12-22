import unittest

from repo_ready.pg_ddl_foreign_key_topo_sorter import (
    CircularForeignKeyError,
    TableOrder,
    foreign_key_graph,
    sort_table_graph,
    sort_tables,
)

PUBLIC_REPO_SCHEMA = """
-- Graded public repo schema
CREATE TABLE owners (id serial PRIMARY KEY, handle text NOT NULL);
CREATE TABLE repos (
    id serial PRIMARY KEY,
    owner_id integer NOT NULL REFERENCES owners (id),
    visibility text NOT NULL DEFAULT 'public repo'
);
CREATE TABLE grades (
    id serial PRIMARY KEY,
    repo_id integer NOT NULL,
    CONSTRAINT grades_repo_fk FOREIGN KEY (repo_id) REFERENCES public.repos (id) ON DELETE CASCADE
);
CREATE INDEX grades_repo_idx ON grades (repo_id);
"""


class TestForeignKeyGraph(unittest.TestCase):
    def test_empty_ddl(self) -> None:
        self.assertEqual(foreign_key_graph(""), {})
        self.assertEqual(sort_tables("  ;; -- nothing\n"), TableOrder((), (), (), (), ()))

    def test_inline_and_table_constraint_references(self) -> None:
        self.assertEqual(
            foreign_key_graph(PUBLIC_REPO_SCHEMA),
            {"grades": ("repos",), "owners": (), "repos": ("owners",)},
        )

    def test_alter_table_add_foreign_key(self) -> None:
        ddl = """
        CREATE TABLE a (id int);
        CREATE TABLE b (id int, a_id int);
        ALTER TABLE IF EXISTS ONLY b ADD CONSTRAINT b_a_fk FOREIGN KEY (a_id) REFERENCES a (id);
        ALTER TABLE a ADD COLUMN note text;
        """
        self.assertEqual(foreign_key_graph(ddl), {"a": (), "b": ("a",)})

    def test_alter_without_references_adds_no_table(self) -> None:
        self.assertEqual(foreign_key_graph("ALTER TABLE elsewhere ADD COLUMN x int;"), {})

    def test_create_table_modifiers_and_if_not_exists(self) -> None:
        ddl = """
        CREATE UNLOGGED TABLE IF NOT EXISTS cache (id int);
        CREATE GLOBAL TEMPORARY TABLE scratch (cache_id int REFERENCES cache);
        """
        self.assertEqual(foreign_key_graph(ddl), {"cache": (), "scratch": ("cache",)})

    def test_other_statements_are_ignored(self) -> None:
        ddl = """
        CREATE VIEW v AS SELECT 1;
        GRANT REFERENCES ON TABLE a TO reviewer;
        CREATE INDEX i ON a (id);
        """
        self.assertEqual(foreign_key_graph(ddl), {})

    def test_identifier_case_folding_and_quoting(self) -> None:
        ddl = """
        CREATE TABLE Users (id int);
        CREATE TABLE "Private Repo" (id int, user_id int REFERENCES USERS);
        CREATE TABLE notes (repo_id int REFERENCES "Private Repo", x int REFERENCES "users");
        CREATE TABLE "odd""name" (id int REFERENCES notes);
        """
        self.assertEqual(
            foreign_key_graph(ddl),
            {
                '"Private Repo"': ("users",),
                '"odd""name"': ("notes",),
                "notes": ('"Private Repo"', "users"),
                "users": (),
            },
        )

    def test_default_schema_is_stripped_other_schemas_kept(self) -> None:
        ddl = """
        CREATE TABLE public.a (id int);
        CREATE TABLE audit.log (a_id int REFERENCES a, b_id int REFERENCES db.public.b);
        CREATE TABLE b (id int);
        """
        self.assertEqual(foreign_key_graph(ddl), {"a": (), "audit.log": ("a", "b"), "b": ()})

    def test_custom_or_disabled_default_schema(self) -> None:
        ddl = "CREATE TABLE app.a (id int); CREATE TABLE public.b (a_id int REFERENCES app.a);"
        self.assertEqual(foreign_key_graph(ddl, default_schema="app"), {"a": (), "public.b": ("a",)})
        self.assertEqual(
            foreign_key_graph(ddl, default_schema=None), {"app.a": (), "public.b": ("app.a",)}
        )

    def test_literals_and_comments_never_create_edges(self) -> None:
        ddl = """
        /* REFERENCES ghost_one /* nested */ still a comment */
        CREATE TABLE a (
            id int,
            note text DEFAULT 'REFERENCES ghost_two; it''s text',
            esc text DEFAULT E'REFERENCES ghost_three \\' quoted',
            body text DEFAULT $tag$ REFERENCES ghost_four; $tag$,
            plain text DEFAULT $$REFERENCES ghost_five$$ -- REFERENCES ghost_six
        );
        """
        self.assertEqual(foreign_key_graph(ddl), {"a": ()})


class TestSortTables(unittest.TestCase):
    def test_referenced_tables_come_first(self) -> None:
        result = sort_tables(PUBLIC_REPO_SCHEMA)
        self.assertEqual(result.order, ("owners", "repos", "grades"))
        self.assertEqual(result.drop_order, ("grades", "repos", "owners"))
        self.assertTrue(result.is_acyclic)
        self.assertEqual(result.require_acyclic(), result.order)

    def test_ties_are_broken_by_name_regardless_of_statement_order(self) -> None:
        forward = "CREATE TABLE c (id int); CREATE TABLE b (id int); CREATE TABLE a (c int REFERENCES c);"
        backward = "CREATE TABLE a (c int REFERENCES c); CREATE TABLE b (id int); CREATE TABLE c (id int);"
        self.assertEqual(sort_tables(forward), sort_tables(backward))
        self.assertEqual(sort_tables(forward).order, ("b", "c", "a"))

    def test_self_reference_is_reported_but_ordered(self) -> None:
        ddl = "CREATE TABLE tree (id int PRIMARY KEY, parent_id int REFERENCES tree (id));"
        result = sort_tables(ddl)
        self.assertEqual(result.order, ("tree",))
        self.assertEqual(result.self_referencing, ("tree",))
        self.assertTrue(result.is_acyclic)

    def test_undeclared_tables_are_reported(self) -> None:
        ddl = "CREATE TABLE a (b_id int REFERENCES b); ALTER TABLE c ADD FOREIGN KEY (x) REFERENCES a;"
        result = sort_tables(ddl)
        self.assertEqual(result.order, ("b", "a", "c"))
        self.assertEqual(result.undeclared, ("b", "c"))

    def test_circular_references_are_detected(self) -> None:
        ddl = """
        CREATE TABLE a (b_id int REFERENCES b);
        CREATE TABLE b (c_id int REFERENCES c);
        CREATE TABLE c (id int);
        ALTER TABLE c ADD FOREIGN KEY (id) REFERENCES a;
        CREATE TABLE d (a_id int REFERENCES a);
        CREATE TABLE e (id int);
        CREATE TABLE x (y_id int REFERENCES y);
        CREATE TABLE y (x_id int REFERENCES x);
        """
        result = sort_tables(ddl)
        self.assertEqual(result.order, ("e",))
        self.assertEqual(result.cycles, (("a", "b", "c"), ("x", "y")))
        self.assertEqual(result.blocked, ("a", "b", "c", "d", "x", "y"))
        self.assertFalse(result.is_acyclic)
        with self.assertRaises(CircularForeignKeyError) as caught:
            result.require_acyclic()
        self.assertEqual(caught.exception.cycles, result.cycles)
        self.assertEqual(str(caught.exception), "circular foreign-key references: a <-> b <-> c; x <-> y")
        self.assertIsInstance(caught.exception, ValueError)

    def test_result_is_hashable_and_stable(self) -> None:
        self.assertEqual(hash(sort_tables(PUBLIC_REPO_SCHEMA)), hash(sort_tables(PUBLIC_REPO_SCHEMA)))


class TestSortTableGraph(unittest.TestCase):
    def test_mapping_input(self) -> None:
        result = sort_table_graph({"grades": ["repos"], "repos": ("owners",), "loop": {"loop"}})
        self.assertEqual(result.order, ("loop", "owners", "repos", "grades"))
        self.assertEqual(result.self_referencing, ("loop",))
        self.assertEqual(result.undeclared, ())

    def test_cycle_in_mapping(self) -> None:
        result = sort_table_graph({"a": ["b"], "b": ["a"], "c": []})
        self.assertEqual(result.order, ("c",))
        self.assertEqual(result.cycles, (("a", "b"),))

    def test_invalid_mapping_values(self) -> None:
        with self.assertRaises(TypeError):
            sort_table_graph({"a": "b"})
        with self.assertRaises(TypeError):
            sort_table_graph({"a": [1]})  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            sort_table_graph({"": []})


class TestInvalidInput(unittest.TestCase):
    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            sort_tables(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            foreign_key_graph(b"CREATE TABLE a (id int);")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            sort_tables("", default_schema=1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            sort_tables("", default_schema="")

    def test_unterminated_constructs(self) -> None:
        for ddl in (
            "CREATE TABLE a (note text DEFAULT 'open",
            "CREATE TABLE a (note text DEFAULT E'open\\'",
            'CREATE TABLE "open (id int);',
            "CREATE TABLE a (id int); /* open",
            "CREATE TABLE a (body text DEFAULT $x$ open $y$);",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(ValueError):
                sort_tables(ddl)

    def test_missing_or_malformed_table_names(self) -> None:
        for ddl in (
            "CREATE TABLE (id int);",
            "CREATE TABLE",
            "CREATE TABLE a (b_id int REFERENCES);",
            "CREATE TABLE a (b_id int REFERENCES (id));",
            'CREATE TABLE "" (id int);',
            "CREATE TABLE a.b.c.d (id int);",
            "ALTER TABLE ONLY (x) ADD FOREIGN KEY (x) REFERENCES a;",
        ):
            with self.subTest(ddl=ddl), self.assertRaises(ValueError):
                sort_tables(ddl)


if __name__ == "__main__":
    unittest.main()
