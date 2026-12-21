import unittest

from repo_ready.semantic_view_policy_linter import (
    findings_to_dicts,
    lint_view_policy,
)

FORBID = ["ssn", "Secret_Token"]


def rules(sql, **kw):
    return [(f.rule, f.view, f.column) for f in lint_view_policy(sql, FORBID, **kw)]


class TestViewPolicy(unittest.TestCase):
    def test_clean_view(self) -> None:
        self.assertEqual(rules("CREATE VIEW v AS SELECT id, name FROM users;"), [])

    def test_forbidden_column(self) -> None:
        self.assertEqual(
            rules("CREATE VIEW v AS SELECT id, ssn FROM users"),
            [("forbidden_column", "v", "ssn")],
        )

    def test_qualified_and_case(self) -> None:
        self.assertEqual(
            rules("create or replace view s.v as select u.SSN from users u"),
            [("forbidden_column", "s.v", "ssn")],
        )

    def test_expression_and_alias(self) -> None:
        got = rules("CREATE VIEW v AS SELECT lower(ssn) AS safe FROM t")
        self.assertEqual(got, [("forbidden_column", "v", "ssn")])

    def test_forbidden_alias(self) -> None:
        self.assertEqual(
            rules("CREATE VIEW v AS SELECT 1 AS ssn FROM t"),
            [("forbidden_alias", "v", "ssn")],
        )

    def test_view_column_list(self) -> None:
        self.assertEqual(
            rules("CREATE VIEW v (a, secret_token) AS SELECT 1, 2 FROM t"),
            [("forbidden_alias", "v", "secret_token")],
        )

    def test_wildcard(self) -> None:
        self.assertEqual(
            rules("CREATE VIEW v AS SELECT * FROM t"), [("wildcard_projection", "v", "*")]
        )
        self.assertEqual(
            rules("CREATE VIEW v AS SELECT t.* FROM t"), [("wildcard_projection", "v", "*")]
        )
        self.assertEqual(rules("CREATE VIEW v AS SELECT * FROM t", allow_wildcards=True), [])

    def test_multiplication_not_wildcard(self) -> None:
        self.assertEqual(rules("CREATE VIEW v AS SELECT a * b AS c FROM t"), [])

    def test_where_clause_not_projected(self) -> None:
        self.assertEqual(rules("CREATE VIEW v AS SELECT id FROM t WHERE ssn IS NOT NULL"), [])

    def test_comments_and_strings_ignored(self) -> None:
        sql = "CREATE VIEW v AS SELECT id, 'ssn' AS label -- ssn\n /* ssn */ FROM t"
        self.assertEqual(rules(sql), [])

    def test_union_checks_each_branch(self) -> None:
        sql = "CREATE VIEW v AS SELECT id FROM a UNION ALL SELECT ssn FROM b"
        self.assertEqual(rules(sql), [("forbidden_column", "v", "ssn")])

    def test_parenthesized_cte_and_derived(self) -> None:
        expected = [("forbidden_column", "v", "ssn")]
        self.assertEqual(rules("CREATE VIEW v AS (SELECT ssn FROM t)"), expected)
        self.assertEqual(
            rules("CREATE VIEW v AS WITH c AS (SELECT ssn AS x FROM t) SELECT x FROM c"), expected
        )
        self.assertEqual(
            rules("CREATE VIEW v AS SELECT x FROM (SELECT ssn AS x FROM t) q"), expected
        )
        self.assertEqual(rules("CREATE VIEW v AS SELECT a FROM (SELECT id AS a FROM t) q"), [])

    def test_quoted_identifier(self) -> None:
        self.assertEqual(
            rules('CREATE VIEW v AS SELECT "ssn" FROM t'), [("forbidden_column", "v", "ssn")]
        )

    def test_multiple_views_and_non_views(self) -> None:
        sql = "CREATE TABLE t (ssn int); CREATE VIEW a AS SELECT ssn FROM t; CREATE VIEW b AS SELECT 1 FROM t;"
        self.assertEqual(rules(sql), [("forbidden_column", "a", "ssn")])

    def test_deduplicated_and_deterministic(self) -> None:
        sql = "CREATE VIEW v AS SELECT ssn, ssn FROM t"
        self.assertEqual(rules(sql), rules(sql))
        self.assertEqual(len(rules(sql)), 1)

    def test_to_dicts(self) -> None:
        d = findings_to_dicts(lint_view_policy("CREATE VIEW v AS SELECT ssn FROM t", FORBID))
        self.assertEqual(d[0]["rule"], "forbidden_column")
        self.assertIn("view v", d[0]["message"])

    def test_invalid_input(self) -> None:
        with self.assertRaises(TypeError):
            lint_view_policy(None, FORBID)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            lint_view_policy("", "ssn")
        with self.assertRaises(ValueError):
            lint_view_policy("", [])
        with self.assertRaises(ValueError):
            lint_view_policy("", ["  "])
        self.assertEqual(lint_view_policy("", FORBID), [])


if __name__ == "__main__":
    unittest.main()
