import unittest

from repo_ready.ontology_utils_semantic_view_validator import (
    DEFAULT_BANNED_KEYWORDS,
    ISSUE_CODES,
    ViewDefinition,
    ViewIssue,
    ViewValidationError,
    ViewValidationReport,
    validate_view,
    validate_views,
)

ALLOWED = ("sales.orders", "sales.customers", "Events")


def codes(view: ViewDefinition, allowed=ALLOWED, **kwargs) -> list[tuple[str, str]]:
    return [(issue.code, issue.detail) for issue in validate_view(view, allowed, **kwargs)]


class TestValidViews(unittest.TestCase):
    def test_simple_select_is_valid(self) -> None:
        view = ViewDefinition("v_orders", "SELECT id, total FROM sales.orders;")
        self.assertEqual(validate_view(view, ALLOWED), ())

    def test_names_compare_case_insensitively(self) -> None:
        view = ViewDefinition("v", 'SELECT * FROM SALES.Orders o JOIN "events" e ON e.id = o.id')
        self.assertEqual(validate_view(view, ALLOWED), ())

    def test_joins_aliases_and_comma_lists(self) -> None:
        sql = """
            SELECT o.id, c.name
            FROM sales.orders AS o, sales.customers c
            LEFT OUTER JOIN events ev ON ev.customer_id = c.id
            WHERE o.customer_id = c.id
        """
        self.assertEqual(validate_view(ViewDefinition("v", sql), ALLOWED), ())

    def test_cte_names_are_allowed_sources(self) -> None:
        sql = """
            WITH RECURSIVE recent (id) AS (SELECT id FROM sales.orders),
                 big AS MATERIALIZED (SELECT id FROM recent)
            SELECT * FROM big JOIN recent USING (id)
        """
        self.assertEqual(validate_view(ViewDefinition("v", sql), ALLOWED), ())

    def test_subqueries_are_checked_recursively(self) -> None:
        sql = "SELECT * FROM (SELECT id FROM sales.orders) AS sub (id), LATERAL (SELECT 1) x"
        self.assertEqual(validate_view(ViewDefinition("v", sql), ALLOWED), ())
        nested = "SELECT * FROM (SELECT id FROM secret.payroll) sub"
        self.assertEqual(codes(ViewDefinition("v", nested)), [("unknown_table", "secret.payroll")])

    def test_function_from_syntax_is_not_a_table(self) -> None:
        sql = (
            "SELECT EXTRACT(YEAR FROM created_at), SUBSTRING(code FROM 2) "
            "FROM sales.orders WHERE a IS DISTINCT FROM b AND c IS NOT DISTINCT FROM d"
        )
        self.assertEqual(validate_view(ViewDefinition("v", sql), ALLOWED), ())

    def test_keywords_inside_literals_and_comments_are_ignored(self) -> None:
        sql = """
            -- DROP TABLE sales.orders
            /* CREATE VIEW x; DELETE */
            SELECT 'drop table; insert into' AS note, "update" AS col, t.delete
            FROM sales.orders t WHERE note <> 'it''s ; fine'
        """
        self.assertEqual(validate_view(ViewDefinition("v", sql), ALLOWED), ())

    def test_select_without_source_is_valid(self) -> None:
        self.assertEqual(validate_view(ViewDefinition("v", "SELECT 1"), ALLOWED), ())


class TestIssues(unittest.TestCase):
    def test_unknown_table_reported_once_per_name(self) -> None:
        sql = "SELECT * FROM orders JOIN hr.salaries s ON 1 = 1 JOIN orders o2 ON 1 = 1"
        self.assertEqual(
            codes(ViewDefinition("v", sql)),
            [("unknown_table", "hr.salaries"), ("unknown_table", "orders")],
        )

    def test_banned_keywords_reported_sorted_and_distinct(self) -> None:
        sql = "SELECT * INTO backup FROM sales.orders; DROP TABLE sales.orders; drop view v"
        self.assertEqual(
            codes(ViewDefinition("v", sql)),
            [
                ("multiple_statements", "SQL follows a ';'"),
                ("banned_keyword", "DROP"),
                ("banned_keyword", "INTO"),
            ],
        )

    def test_for_update_lock_is_banned(self) -> None:
        sql = "SELECT * FROM sales.orders FOR UPDATE"
        self.assertEqual(codes(ViewDefinition("v", sql)), [("banned_keyword", "UPDATE")])

    def test_ddl_statement_is_not_select(self) -> None:
        sql = "CREATE TABLE sales.copy AS SELECT * FROM sales.orders"
        self.assertEqual(
            codes(ViewDefinition("v", sql)),
            [("not_select", "statement starts with 'CREATE'"), ("banned_keyword", "CREATE")],
        )

    def test_custom_banned_keywords(self) -> None:
        sql = "SELECT * FROM sales.orders UNION SELECT * FROM sales.orders"
        self.assertEqual(
            codes(ViewDefinition("v", sql), banned_keywords=["union"]),
            [("banned_keyword", "UNION")],
        )
        self.assertEqual(codes(ViewDefinition("v", "SELECT 1 INTO x"), banned_keywords=[]), [])

    def test_table_function_source(self) -> None:
        sql = "SELECT * FROM sales.orders o CROSS JOIN generate_series(1, 3) AS g"
        self.assertEqual(codes(ViewDefinition("v", sql)), [("table_function", "generate_series")])

    def test_empty_and_comment_only_sql(self) -> None:
        for sql in ("", "   \n", "-- nothing\n/* here */"):
            with self.subTest(sql=sql):
                self.assertEqual(
                    codes(ViewDefinition("v", sql)), [("empty_sql", "definition contains no SQL")]
                )

    def test_unterminated_literals(self) -> None:
        cases = {
            "SELECT 'open FROM sales.orders": "string literal is never closed",
            'SELECT "col FROM sales.orders': "quoted identifier is never closed",
            "SELECT 1 /* never closed": "block comment is never closed",
        }
        for sql, detail in cases.items():
            with self.subTest(sql=sql):
                self.assertEqual(codes(ViewDefinition("v", sql)), [("unterminated_literal", detail)])

    def test_unbalanced_parentheses(self) -> None:
        for sql in ("SELECT (1 FROM sales.orders", "SELECT 1) FROM sales.orders"):
            with self.subTest(sql=sql):
                self.assertEqual(
                    codes(ViewDefinition("v", sql)),
                    [("unbalanced_parentheses", "parentheses do not balance")],
                )

    def test_trailing_semicolon_only_is_allowed(self) -> None:
        self.assertEqual(codes(ViewDefinition("v", "SELECT 1 ; -- done")), [])
        self.assertEqual(
            codes(ViewDefinition("v", "SELECT 1; SELECT 2")),
            [("multiple_statements", "SQL follows a ';'")],
        )

    def test_results_are_deterministic(self) -> None:
        view = ViewDefinition("v", "SELECT * FROM b JOIN a ON 1 = 1; DROP TABLE c")
        first = validate_view(view, ALLOWED)
        self.assertEqual(first, validate_view(view, list(reversed(ALLOWED))))
        self.assertEqual(first, tuple(sorted(first, key=lambda i: ISSUE_CODES.index(i.code))))


class TestBatch(unittest.TestCase):
    def test_report_collects_issues_and_duplicates(self) -> None:
        views = [
            ViewDefinition("v_public_repo_orders", "SELECT * FROM sales.orders"),
            ViewDefinition("v_private_repo_rollup", "SELECT * FROM finance.ledger"),
            ViewDefinition(" V_Public_Repo_Orders ", "SELECT 1"),
        ]
        report = validate_views(views, ALLOWED)
        self.assertIsInstance(report, ViewValidationReport)
        self.assertFalse(report.ok)
        self.assertEqual(report.views_checked, 3)
        self.assertEqual(
            report.issues,
            (
                ViewIssue("v_private_repo_rollup", "unknown_table", "finance.ledger"),
                ViewIssue(
                    "V_Public_Repo_Orders", "duplicate_view", "also defined as 'v_public_repo_orders'"
                ),
            ),
        )
        self.assertEqual(
            report.to_dict()["issues"][1],
            {
                "view": "V_Public_Repo_Orders",
                "code": "duplicate_view",
                "detail": "also defined as 'v_public_repo_orders'",
            },
        )
        self.assertEqual(
            report.issues[0].describe(), "v_private_repo_rollup: unknown_table: finance.ledger"
        )

    def test_clean_and_empty_batches(self) -> None:
        report = validate_views([ViewDefinition("v", "SELECT 1")], ALLOWED)
        self.assertTrue(report.ok)
        self.assertEqual(report.to_dict(), {"views_checked": 1, "ok": True, "issues": []})
        self.assertEqual(validate_views([], []).views_checked, 0)

    def test_accepts_generators(self) -> None:
        views = (ViewDefinition(f"v{i}", "SELECT * FROM events") for i in range(2))
        report = validate_views(views, (name for name in ALLOWED))
        self.assertTrue(report.ok)
        self.assertEqual(report.views_checked, 2)


class TestInvalidInput(unittest.TestCase):
    def test_bad_view_definitions(self) -> None:
        for name, sql in (("", "SELECT 1"), ("   ", "SELECT 1"), (None, "SELECT 1"), ("v", None)):
            with self.subTest(name=name, sql=sql):
                with self.assertRaises(ViewValidationError):
                    ViewDefinition(name, sql)  # type: ignore[arg-type]

    def test_bad_allowed_tables(self) -> None:
        view = ViewDefinition("v", "SELECT 1")
        for allowed in ("sales.orders", None, ["ok", ""], ["ok", 3]):
            with self.subTest(allowed=allowed):
                with self.assertRaises(ViewValidationError):
                    validate_view(view, allowed)  # type: ignore[arg-type]

    def test_bad_banned_keywords(self) -> None:
        view = ViewDefinition("v", "SELECT 1")
        with self.assertRaises(ViewValidationError):
            validate_view(view, ALLOWED, banned_keywords="DROP")

    def test_bad_view_arguments(self) -> None:
        with self.assertRaises(ViewValidationError):
            validate_view("SELECT 1", ALLOWED)  # type: ignore[arg-type]
        with self.assertRaises(ViewValidationError):
            validate_views(ViewDefinition("v", "SELECT 1"), ALLOWED)  # type: ignore[arg-type]
        with self.assertRaises(ViewValidationError):
            validate_views(["SELECT 1"], ALLOWED)  # type: ignore[list-item]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(ViewValidationError, ValueError))

    def test_default_banned_keywords_cover_ddl(self) -> None:
        for keyword in ("CREATE", "DROP", "ALTER", "TRUNCATE", "INSERT", "DELETE", "GRANT"):
            self.assertIn(keyword, DEFAULT_BANNED_KEYWORDS)


if __name__ == "__main__":
    unittest.main()
