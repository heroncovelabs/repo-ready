import unittest

from repo_ready.license_gate_d24a6_279 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    classify_expression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or(And(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or(License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And(License("GPL-2.0+"), License("LicenseRef-Custom")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT Apache-2.0",
            "MIT AND AND Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT | Apache-2.0", "MIT/BSD"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND AGPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", accepted))

    def test_with_exception_matches_full_form_or_base(self) -> None:
        self.assertTrue(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", {"gpl-2.0-only with classpath-exception-2.0"}
            )
        )
        self.assertTrue(evaluate_expression("Apache-2.0 WITH LLVM-exception", {"Apache-2.0"}))
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"MIT"}))


class TestPolicy(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(classify_expression("AGPL-3.0-only OR MIT", POLICY)[0], ALLOW)

    def test_and_picks_most_restrictive(self) -> None:
        self.assertEqual(classify_expression("MIT AND MPL-2.0", POLICY)[0], REVIEW)
        self.assertEqual(classify_expression("MIT AND (MPL-2.0 AND SSPL-1.0)", POLICY)[0], DENY)

    def test_with_exception_entry_overrides_base_license(self) -> None:
        self.assertEqual(classify_expression("GPL-2.0-only", POLICY)[0], REVIEW)
        self.assertEqual(classify_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], ALLOW)
        self.assertEqual(classify_expression("GPL-2.0-only WITH GCC-exception-2.0", POLICY)[0], REVIEW)

    def test_unknown_license_is_denied(self) -> None:
        decision, reason = classify_expression("LicenseRef-Mystery", POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("not in any policy list", reason)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        self.assertEqual(classify_expression("MIT", policy)[0], DENY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "(Apache-2.0 OR GPL-3.0-only) AND BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MIT"}, {"name": "b", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.decisions[1].decision, REVIEW)
        self.assertIn("requires review", report.decisions[1].reason)

    def test_denied_and_malformed_components_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "bad", "version": "1", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "1", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1"},
                {"name": "typed", "version": "1", "license": ["MIT"]},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["bad"].decision, DENY)
        self.assertIn("denylisted", decisions["bad"].reason)
        for name in ("broken", "missing", "typed"):
            self.assertEqual(decisions[name].decision, DENY)
            self.assertIn("invalid license expression", decisions[name].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
