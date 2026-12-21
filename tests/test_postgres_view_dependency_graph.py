import unittest

from repo_ready.postgres_view_dependency_graph import (
    CircularViewError,
    ViewDefinition,
    ViewDependencyGraph,
    build_view_dependency_graph,
    creation_order,
    parse_view_definitions,
)

GRADED_SCHEMA = """
-- Graded reporting views for every public repo and private repo.
CREATE VIEW graded_summary AS
    SELECT r.kind, count(*) FROM repo_status r GROUP BY r.kind;
CREATE OR REPLACE VIEW repo_status AS
    SELECT p.name, 'public repo' AS kind FROM public_repo_jobs p
    UNION ALL
    SELECT q.name, 'private repo' AS kind FROM private_repo_jobs q;
CREATE MATERIALIZED VIEW reports.graded_trend AS
    SELECT s.* FROM graded_summary s JOIN repo_status USING (kind) WITH NO DATA;
"""


def references(sql: str) -> tuple[str, ...]:
    (view,) = parse_view_definitions(sql)
    return view.references


class TestParseViewDefinitions(unittest.TestCase):
    def test_empty_script_has_no_views(self) -> None:
        self.assertEqual(parse_view_definitions(""), ())
        self.assertEqual(parse_view_definitions("-- nothing here\n;;"), ())

    def test_non_view_statements_are_ignored(self) -> None:
        sql = "CREATE TABLE graded_jobs (id int); CREATE INDEX i ON graded_jobs (id); SELECT 1;"
        self.assertEqual(parse_view_definitions(sql), ())

    def test_parses_views_in_script_order(self) -> None:
        views = parse_view_definitions(GRADED_SCHEMA)
        self.assertEqual(
            views,
            (
                ViewDefinition("public.graded_summary", ("public.repo_status",)),
                ViewDefinition("public.repo_status", ("public.private_repo_jobs", "public.public_repo_jobs")),
                ViewDefinition(
                    "reports.graded_trend",
                    ("public.graded_summary", "public.repo_status"),
                    materialized=True,
                ),
            ),
        )

    def test_names_are_normalized(self) -> None:
        sql = 'CREATE VIEW Reports."Graded View" AS SELECT * FROM "Public"."Repo" JOIN db.Main.Jobs ON true'
        (view,) = parse_view_definitions(sql)
        self.assertEqual(view.name, "reports.Graded View")
        self.assertEqual(view.references, ("Public.Repo", "main.jobs"))

    def test_default_schema_qualifies_unqualified_names(self) -> None:
        (view,) = parse_view_definitions("CREATE VIEW v AS SELECT * FROM t", default_schema="graded")
        self.assertEqual(view, ViewDefinition("graded.v", ("graded.t",)))

    def test_modifiers_and_if_not_exists(self) -> None:
        sql = (
            "CREATE OR REPLACE TEMP RECURSIVE VIEW n (x) AS SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 5;"
            "CREATE MATERIALIZED VIEW IF NOT EXISTS m AS SELECT * FROM n;"
        )
        self.assertEqual(
            parse_view_definitions(sql),
            (
                ViewDefinition("public.n", ("public.n",), recursive=True),
                ViewDefinition("public.m", ("public.n",), materialized=True),
            ),
        )

    def test_view_options_before_as_are_skipped(self) -> None:
        sql = "CREATE VIEW v (a, b) WITH (security_barrier = true) AS SELECT a, b FROM t WITH LOCAL CHECK OPTION"
        self.assertEqual(references(sql), ("public.t",))

    def test_comma_separated_from_items(self) -> None:
        sql = "CREATE VIEW v AS SELECT a.x, b.y FROM a, b AS bb, ONLY c WHERE a.x = b.y ORDER BY a.x, b.y"
        self.assertEqual(references(sql), ("public.a", "public.b", "public.c"))

    def test_joins_and_parenthesized_joins(self) -> None:
        sql = (
            "CREATE VIEW v AS SELECT * FROM (a JOIN b ON a.id = b.id) "
            "LEFT OUTER JOIN c USING (id) CROSS JOIN d, e"
        )
        self.assertEqual(references(sql), ("public.a", "public.b", "public.c", "public.d", "public.e"))

    def test_subqueries_are_scanned(self) -> None:
        sql = (
            "CREATE VIEW v AS SELECT (SELECT max(x) FROM s1) FROM (SELECT y, z FROM s2) sub "
            "WHERE y IN (SELECT y FROM s3) AND EXISTS (SELECT 1 FROM s4, s5)"
        )
        self.assertEqual(references(sql), tuple(f"public.s{n}" for n in range(1, 6)))

    def test_lateral_and_set_operations(self) -> None:
        sql = (
            "CREATE VIEW v AS SELECT * FROM a, LATERAL (SELECT * FROM b WHERE b.id = a.id) l "
            "UNION SELECT * FROM c INTERSECT TABLE d EXCEPT SELECT * FROM e"
        )
        self.assertEqual(references(sql), ("public.a", "public.b", "public.c", "public.d", "public.e"))

    def test_function_calls_are_not_relations(self) -> None:
        sql = (
            "CREATE VIEW v AS SELECT EXTRACT(year FROM t.created), substring(t.name FROM 2), "
            "a IS DISTINCT FROM b FROM t, generate_series(1, 3) g, LATERAL unnest(t.tags) u"
        )
        self.assertEqual(references(sql), ("public.t",))

    def test_cte_names_are_not_dependencies(self) -> None:
        sql = (
            "CREATE VIEW v AS WITH RECURSIVE base (id) AS (SELECT id FROM jobs), "
            "extra AS NOT MATERIALIZED (SELECT * FROM base) "
            "SELECT * FROM base JOIN extra USING (id) JOIN other.base USING (id)"
        )
        self.assertEqual(references(sql), ("other.base", "public.jobs"))

    def test_comments_strings_and_dollar_quotes_are_ignored(self) -> None:
        sql = """
            /* CREATE VIEW hidden AS SELECT * FROM nope; /* nested */ still comment */
            CREATE VIEW v AS
                SELECT 'FROM fake; CREATE VIEW x AS SELECT 1', E'it\\'s FROM fake2', $$FROM fake3$$,
                       $tag$ ; CREATE VIEW y AS SELECT 1 $tag$ -- FROM fake4
                FROM real_table;
        """
        self.assertEqual(references(sql), ("public.real_table",))

    def test_or_replace_overrides_earlier_definition(self) -> None:
        sql = "CREATE VIEW v AS SELECT * FROM a; CREATE OR REPLACE VIEW v AS SELECT * FROM b;"
        self.assertEqual(parse_view_definitions(sql), (ViewDefinition("public.v", ("public.b",)),))

    def test_if_not_exists_keeps_earlier_definition(self) -> None:
        sql = (
            "CREATE MATERIALIZED VIEW m AS SELECT * FROM a;"
            "CREATE MATERIALIZED VIEW IF NOT EXISTS m AS SELECT * FROM b;"
        )
        self.assertEqual(parse_view_definitions(sql)[0].references, ("public.a",))


class TestInvalidInput(unittest.TestCase):
    def test_non_string_inputs(self) -> None:
        with self.assertRaises(TypeError):
            parse_view_definitions(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_view_definitions(b"CREATE VIEW v AS SELECT 1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_view_definitions("", default_schema=1)  # type: ignore[arg-type]

    def test_empty_default_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "default_schema"):
            build_view_dependency_graph("", default_schema="")

    def test_malformed_scripts(self) -> None:
        cases = {
            "CREATE VIEW v AS SELECT 'open": "unterminated quoted",
            'CREATE VIEW "v AS SELECT 1': "unterminated quoted",
            'CREATE VIEW "" AS SELECT 1': "zero-length",
            "CREATE VIEW v AS SELECT 1 /* open": "unterminated block comment",
            "CREATE VIEW v AS SELECT $x$ open": "unterminated dollar",
            "CREATE VIEW v AS SELECT (1": "missing '\\)'",
            "CREATE VIEW v AS SELECT 1)": "unexpected '\\)'",
            "CREATE VIEW AS SELECT 1": "without a view name",
            "CREATE VIEW (a) AS SELECT 1": "without a view name",
            "CREATE VIEW v SELECT 1": "no AS query",
            "CREATE VIEW v AS ;": "no AS query",
            "CREATE VIEW v AS SELECT 1; CREATE VIEW V AS SELECT 2": "defined more than once",
        }
        for sql, message in cases.items():
            with self.subTest(sql=sql):
                with self.assertRaisesRegex(ValueError, message):
                    parse_view_definitions(sql)


class TestBuildViewDependencyGraph(unittest.TestCase):
    def test_empty_graph(self) -> None:
        graph = build_view_dependency_graph("")
        self.assertEqual(
            graph,
            ViewDependencyGraph(views=(), dependencies={}, external=(), order=(), cycles=(), blocked=()),
        )
        self.assertTrue(graph.is_acyclic)

    def test_orders_views_after_their_dependencies(self) -> None:
        graph = build_view_dependency_graph(GRADED_SCHEMA)
        self.assertEqual(graph.order, ("public.repo_status", "public.graded_summary", "reports.graded_trend"))
        self.assertEqual(
            graph.dependencies,
            {
                "public.graded_summary": ("public.repo_status",),
                "public.repo_status": (),
                "reports.graded_trend": ("public.graded_summary", "public.repo_status"),
            },
        )
        self.assertEqual(graph.external, ("public.private_repo_jobs", "public.public_repo_jobs"))
        self.assertEqual((graph.cycles, graph.blocked), ((), ()))
        self.assertTrue(graph.is_acyclic)

    def test_ties_are_broken_by_name_not_statement_order(self) -> None:
        forward = "CREATE VIEW c AS SELECT 1; CREATE VIEW a AS SELECT * FROM c; CREATE VIEW b AS SELECT 1;"
        backward = "CREATE VIEW b AS SELECT 1; CREATE VIEW a AS SELECT * FROM c; CREATE VIEW c AS SELECT 1;"
        expected = ("public.b", "public.c", "public.a")
        self.assertEqual(build_view_dependency_graph(forward).order, expected)
        self.assertEqual(build_view_dependency_graph(backward).order, expected)
        self.assertEqual(
            build_view_dependency_graph(forward).dependencies, build_view_dependency_graph(backward).dependencies
        )

    def test_graph_is_hashable_and_deterministic(self) -> None:
        first = build_view_dependency_graph(GRADED_SCHEMA)
        second = build_view_dependency_graph(GRADED_SCHEMA)
        self.assertEqual(first, second)
        self.assertEqual(hash(first), hash(second))

    def test_circular_references_are_detected(self) -> None:
        sql = """
            CREATE VIEW a AS SELECT * FROM b;
            CREATE VIEW b AS SELECT * FROM c;
            CREATE VIEW c AS SELECT * FROM a;
            CREATE VIEW downstream AS SELECT * FROM c;
            CREATE VIEW independent AS SELECT * FROM graded_jobs;
            CREATE VIEW self_loop AS SELECT * FROM self_loop;
        """
        graph = build_view_dependency_graph(sql)
        self.assertFalse(graph.is_acyclic)
        self.assertEqual(graph.order, ("public.independent",))
        self.assertEqual(graph.cycles, (("public.a", "public.b", "public.c"), ("public.self_loop",)))
        self.assertEqual(
            graph.blocked, ("public.a", "public.b", "public.c", "public.downstream", "public.self_loop")
        )
        self.assertEqual(graph.external, ("public.graded_jobs",))

    def test_separate_cycles_are_reported_separately(self) -> None:
        sql = (
            "CREATE VIEW x AS SELECT * FROM y; CREATE VIEW y AS SELECT * FROM x;"
            "CREATE VIEW p AS SELECT * FROM q; CREATE VIEW q AS SELECT * FROM p, x;"
        )
        graph = build_view_dependency_graph(sql)
        self.assertEqual(graph.cycles, (("public.p", "public.q"), ("public.x", "public.y")))
        self.assertEqual(graph.order, ())

    def test_recursive_view_self_reference_is_not_a_cycle(self) -> None:
        sql = (
            "CREATE RECURSIVE VIEW counter (n) AS SELECT 1 UNION ALL SELECT n + 1 FROM counter WHERE n < 3;"
            "CREATE VIEW top AS SELECT * FROM counter;"
        )
        graph = build_view_dependency_graph(sql)
        self.assertEqual(graph.order, ("public.counter", "public.top"))
        self.assertEqual(graph.dependencies["public.counter"], ())
        self.assertTrue(graph.is_acyclic)

    def test_schema_qualified_and_default_references_resolve_to_same_view(self) -> None:
        sql = "CREATE VIEW public.base AS SELECT 1; CREATE VIEW top AS SELECT * FROM base, public.base;"
        graph = build_view_dependency_graph(sql)
        self.assertEqual(graph.dependencies["public.top"], ("public.base",))
        self.assertEqual(graph.external, ())


class TestCreationOrder(unittest.TestCase):
    def test_returns_order_for_acyclic_script(self) -> None:
        self.assertEqual(
            creation_order(GRADED_SCHEMA),
            ("public.repo_status", "public.graded_summary", "reports.graded_trend"),
        )

    def test_raises_on_circular_references(self) -> None:
        sql = "CREATE VIEW a AS SELECT * FROM b; CREATE VIEW b AS SELECT * FROM a; CREATE VIEW c AS SELECT * FROM a;"
        with self.assertRaises(CircularViewError) as caught:
            creation_order(sql)
        self.assertIsInstance(caught.exception, ValueError)
        self.assertEqual(caught.exception.cycles, (("public.a", "public.b"),))
        self.assertEqual(caught.exception.blocked, ("public.a", "public.b", "public.c"))
        self.assertEqual(str(caught.exception), "circular view references: public.a <-> public.b")


if __name__ == "__main__":
    unittest.main()
