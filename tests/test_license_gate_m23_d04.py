import unittest

from repo_ready.license_gate_m23_d04 import (
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only"},
    copyleft_review={"GPL-3.0-only", "LGPL-2.1-only"},
)


class TestExpressions(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        # MIT OR (GPL AND AGPL) -> allowed
        self.assertEqual(
            evaluate_expression("MIT OR GPL-3.0-only AND AGPL-3.0-only", POLICY), "allowed"
        )
        # (AGPL OR GPL) AND MIT -> review
        self.assertEqual(
            evaluate_expression("(AGPL-3.0-only OR GPL-3.0-only) AND MIT", POLICY), "review"
        )

    def test_nested(self):
        self.assertEqual(
            evaluate_expression("((MIT AND (Apache-2.0 OR AGPL-3.0-only)))", POLICY), "allowed"
        )
        self.assertEqual(evaluate_expression("MIT AND (AGPL-3.0-only)", POLICY), "denied")

    def test_with_exception(self):
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), "allowed"
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY), "unlisted"
        )

    def test_unlisted(self):
        self.assertEqual(evaluate_expression("BSD-3-Clause", POLICY), "unlisted")

    def test_syntax_errors(self):
        for bad in [
            "", "   ", "MIT AND", "AND MIT", "(MIT", "MIT)", "MIT OR OR Apache-2.0",
            "MIT XOR Apache-2.0", "MIT WITH", "MIT WITH (X)", "MIT Apache-2.0",
            "MIT and Apache-2.0", "()", "MIT & Apache-2.0", "MIT WITH A WITH B",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)

    def test_non_string(self):
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestComponents(unittest.TestCase):
    def test_decisions(self):
        res = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "1", "license": "GPL-3.0-only"},
                {"name": "c", "version": "1", "license": "AGPL-3.0-only"},
                {"name": "d", "version": "1", "license": "MIT AND"},
                {"name": "e", "version": "1"},
            ],
            POLICY,
        )
        self.assertEqual(
            [d.decision for d in res.decisions], ["pass", "review", "fail", "fail", "fail"]
        )
        self.assertFalse(res.passed)
        self.assertTrue(res.failed)

    def test_all_pass(self):
        res = evaluate_components([{"name": "a", "version": "1", "license": "MIT OR GPL-3.0-only"}], POLICY)
        self.assertTrue(res.passed)


if __name__ == "__main__":
    unittest.main()
