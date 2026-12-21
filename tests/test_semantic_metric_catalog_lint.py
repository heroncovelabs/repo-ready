import unittest

from repo_ready.semantic_metric_catalog_lint import (
    MetricLintFinding,
    lint_metric_catalog,
)

ROLES = ("analytics-owner", "finance-owner")
FORBIDDEN = ("ssn", "users.email")


def _metric(**overrides: object) -> dict[str, object]:
    metric: dict[str, object] = {
        "name": "weekly_active_users",
        "sql": "SELECT COUNT(DISTINCT user_id) FROM events",
        "owner_role": "analytics-owner",
    }
    metric.update(overrides)
    return metric


def _codes(metrics: list[dict[str, object]], forbidden: tuple[str, ...] = FORBIDDEN) -> list[str]:
    return [finding.code for finding in lint_metric_catalog(metrics, ROLES, forbidden)]


class TestCleanCatalog(unittest.TestCase):
    def test_clean_catalog_has_no_findings(self) -> None:
        metrics = [
            _metric(),
            _metric(
                name="graded_revenue",
                sql="WITH t AS (SELECT amount FROM orders) SELECT SUM(amount) FROM t;",
                owner_role="finance-owner",
            ),
        ]
        self.assertEqual(lint_metric_catalog(metrics, ROLES, FORBIDDEN), [])

    def test_empty_catalog(self) -> None:
        self.assertEqual(lint_metric_catalog([], ROLES), [])

    def test_parenthesized_select_is_canonical(self) -> None:
        self.assertEqual(_codes([_metric(sql="(SELECT 1)")]), [])

    def test_generator_input_is_accepted(self) -> None:
        metrics = (m for m in [_metric()])
        roles = (r for r in ROLES)
        self.assertEqual(lint_metric_catalog(metrics, roles), [])


class TestSqlDefinition(unittest.TestCase):
    def test_missing_sql(self) -> None:
        metric = {"name": "m", "owner_role": "analytics-owner"}
        self.assertEqual(_codes([metric]), ["missing-sql"])

    def test_none_and_blank_sql(self) -> None:
        self.assertEqual(_codes([_metric(sql=None)]), ["missing-sql"])
        self.assertEqual(_codes([_metric(sql="  \n\t")]), ["missing-sql"])

    def test_non_select_statement(self) -> None:
        findings = lint_metric_catalog([_metric(sql="DELETE FROM events")], ROLES)
        self.assertEqual([f.code for f in findings], ["non-canonical-sql"])
        self.assertIn("SELECT", findings[0].message)

    def test_multiple_statements(self) -> None:
        sql = "SELECT 1; DROP TABLE events"
        findings = lint_metric_catalog([_metric(sql=sql)], ROLES)
        self.assertEqual([f.code for f in findings], ["non-canonical-sql"])
        self.assertIn("single statement", findings[0].message)

    def test_semicolon_inside_literal_is_not_a_separator(self) -> None:
        self.assertEqual(_codes([_metric(sql="SELECT 'a;b' AS x")]), [])

    def test_only_comment_is_not_canonical(self) -> None:
        self.assertEqual(_codes([_metric(sql="-- nothing here")]), ["non-canonical-sql"])

    def test_unterminated_tokens(self) -> None:
        for sql, what in (
            ("SELECT 'open", "string literal"),
            ('SELECT "open FROM t', "quoted identifier"),
            ("SELECT 1 /* open", "comment"),
        ):
            with self.subTest(sql=sql):
                findings = lint_metric_catalog([_metric(sql=sql)], ROLES, FORBIDDEN)
                self.assertEqual([f.code for f in findings], ["non-canonical-sql"])
                self.assertIn(what, findings[0].message)

    def test_escaped_quotes(self) -> None:
        self.assertEqual(_codes([_metric(sql="SELECT 'it''s' AS ssn_label")]), [])


class TestOwnerRole(unittest.TestCase):
    def test_missing_owner(self) -> None:
        metric = {"name": "m", "sql": "SELECT 1"}
        self.assertEqual(_codes([metric]), ["missing-owner"])
        self.assertEqual(_codes([_metric(owner_role="  ")]), ["missing-owner"])

    def test_owner_not_allowed(self) -> None:
        findings = lint_metric_catalog([_metric(owner_role="intern")], ROLES)
        self.assertEqual([f.code for f in findings], ["owner-not-allowed"])
        self.assertIn("'intern'", findings[0].message)

    def test_owner_match_is_exact(self) -> None:
        self.assertEqual(_codes([_metric(owner_role="Analytics-Owner")]), ["owner-not-allowed"])

    def test_empty_allowlist_rejects_every_owner(self) -> None:
        findings = lint_metric_catalog([_metric()], ())
        self.assertEqual([f.code for f in findings], ["owner-not-allowed"])


class TestForbiddenColumns(unittest.TestCase):
    def test_bare_column_matches_any_qualifier(self) -> None:
        for sql in (
            "SELECT ssn FROM users",
            "SELECT u.ssn FROM users u",
            'SELECT "SSN" FROM users',
            "SELECT COUNT(*) FROM users WHERE SSN IS NOT NULL",
            "SELECT db . users . ssn FROM db.users",
        ):
            with self.subTest(sql=sql):
                self.assertEqual(_codes([_metric(sql=sql)]), ["forbidden-column"])

    def test_qualified_column_matches_only_that_table(self) -> None:
        self.assertEqual(_codes([_metric(sql="SELECT users.email FROM users")]), ["forbidden-column"])
        self.assertEqual(
            _codes([_metric(sql="SELECT db.users.email FROM db.users")]), ["forbidden-column"]
        )
        self.assertEqual(_codes([_metric(sql="SELECT accounts.email FROM accounts")]), [])
        self.assertEqual(_codes([_metric(sql="SELECT email FROM users")]), [])

    def test_partial_identifier_does_not_match(self) -> None:
        self.assertEqual(_codes([_metric(sql="SELECT ssn_hash FROM users")]), [])

    def test_literals_and_comments_are_ignored(self) -> None:
        sql = "SELECT 'ssn' AS label -- ssn\n/* users.email */ FROM t"
        self.assertEqual(_codes([_metric(sql=sql)]), [])

    def test_one_finding_per_forbidden_entry(self) -> None:
        sql = "SELECT ssn, ssn, users.email FROM users"
        findings = lint_metric_catalog([_metric(sql=sql)], ROLES, FORBIDDEN + ("SSN",))
        self.assertEqual([f.code for f in findings], ["forbidden-column", "forbidden-column"])
        self.assertIn("'ssn'", findings[0].message)
        self.assertIn("'users.email'", findings[1].message)
        self.assertIn("private repo", findings[0].message)

    def test_forbidden_reported_alongside_non_canonical(self) -> None:
        self.assertEqual(
            _codes([_metric(sql="UPDATE users SET ssn = NULL")]),
            ["non-canonical-sql", "forbidden-column"],
        )

    def test_no_forbidden_columns_by_default(self) -> None:
        self.assertEqual(lint_metric_catalog([_metric(sql="SELECT ssn FROM users")], ROLES), [])


class TestCatalogLevel(unittest.TestCase):
    def test_duplicate_metric_is_case_insensitive(self) -> None:
        metrics = [_metric(name="Revenue"), _metric(name="revenue"), _metric(name="REVENUE")]
        findings = lint_metric_catalog(metrics, ROLES)
        self.assertEqual([f.code for f in findings], ["duplicate-metric", "duplicate-metric"])
        self.assertEqual([f.metric for f in findings], ["revenue", "REVENUE"])

    def test_order_follows_catalog_then_check(self) -> None:
        metrics = [
            _metric(name="a", sql=None, owner_role=None),
            _metric(name="b", sql="SELECT ssn FROM t", owner_role="intern"),
            _metric(name="a", sql="INSERT INTO t VALUES (1)"),
        ]
        findings = lint_metric_catalog(metrics, ROLES, FORBIDDEN)
        self.assertEqual(
            [(f.metric, f.code) for f in findings],
            [
                ("a", "missing-sql"),
                ("a", "missing-owner"),
                ("b", "forbidden-column"),
                ("b", "owner-not-allowed"),
                ("a", "duplicate-metric"),
                ("a", "non-canonical-sql"),
            ],
        )
        self.assertTrue(all(f.severity == "error" for f in findings))

    def test_deterministic(self) -> None:
        metrics = [_metric(sql="SELECT ssn, users.email FROM users", owner_role="x")]
        first = lint_metric_catalog(metrics, ROLES, FORBIDDEN)
        self.assertEqual(first, lint_metric_catalog(metrics, ROLES, FORBIDDEN))

    def test_to_dict(self) -> None:
        finding = MetricLintFinding("missing-sql", "error", "m", "metric has no SQL definition")
        self.assertEqual(
            finding.to_dict(),
            {
                "code": "missing-sql",
                "severity": "error",
                "metric": "m",
                "message": "metric has no SQL definition",
            },
        )


class TestInvalidInput(unittest.TestCase):
    def test_type_errors(self) -> None:
        cases = [
            ("not a list", ROLES, ()),
            (42, ROLES, ()),
            (["not a mapping"], ROLES, ()),
            ([_metric(name=7)], ROLES, ()),
            ([_metric(sql=1)], ROLES, ()),
            ([_metric(owner_role=["x"])], ROLES, ()),
            ([_metric()], "analytics-owner", ()),
            ([_metric()], [None], ()),
            ([_metric()], ROLES, "ssn"),
            ([_metric()], ROLES, [3]),
        ]
        for metrics, roles, forbidden in cases:
            with self.subTest(metrics=metrics, roles=roles, forbidden=forbidden):
                with self.assertRaises(TypeError):
                    lint_metric_catalog(metrics, roles, forbidden)  # type: ignore[arg-type]

    def test_value_errors(self) -> None:
        cases = [
            ([{"sql": "SELECT 1"}], ROLES, ()),
            ([_metric(name="  ")], ROLES, ()),
            ([_metric(extra=True)], ROLES, ()),
            ([_metric()], [""], ()),
            ([_metric()], ROLES, ["  "]),
            ([_metric()], ROLES, ["users..email"]),
            ([_metric()], ROLES, ["ssn-hash"]),
        ]
        for metrics, roles, forbidden in cases:
            with self.subTest(metrics=metrics, roles=roles, forbidden=forbidden):
                with self.assertRaises(ValueError):
                    lint_metric_catalog(metrics, roles, forbidden)

    def test_error_messages_do_not_echo_values(self) -> None:
        with self.assertRaises(ValueError) as caught:
            lint_metric_catalog([_metric(secret_key="hunter2")], ROLES)
        self.assertNotIn("hunter2", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
