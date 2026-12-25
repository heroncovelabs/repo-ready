import unittest

from repo_ready.license_gate_d25o1_178 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParse(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), License("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(
            str(License("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )

    def test_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom AND LicenseRef-x"),
            And((License("DocumentRef-spdx:LicenseRef-custom"), License("LicenseRef-x"))),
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
            "MIT AND OR Apache-2.0",
            "MIT Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "NOT MIT OR"):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_excessive_nesting_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * 100 + "MIT" + ")" * 100)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_and_takes_strictest_or_most_lenient(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT OR GPL-2.0-only", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR GPL-2.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND (AGPL-3.0-only OR Unknown-1.0)", POLICY), DENY)

    def test_with_exception_matches_whole_term_first(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY), REVIEW)

    def test_case_insensitive_and_unlisted_denied(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("WTFPL", POLICY), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy), DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("readline", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.decisions[0].reasons, ("GPL-2.0-only: on copyleft-review list",))

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT", "1.0"),
                Component("lib", "LGPL-2.1-only AND MIT"),
                Component("server", "AGPL-3.0-only"),
                Component("mystery", "Unknown-1.0"),
                Component("broken", "MIT XOR Apache-2.0"),
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.component.name: d for d in report.decisions}
        self.assertEqual(
            {name: d.decision for name, d in decisions.items()},
            {"ok": ALLOW, "lib": REVIEW, "server": DENY, "mystery": DENY, "broken": DENY},
        )
        self.assertEqual(
            decisions["lib"].reasons,
            ("LGPL-2.1-only: on copyleft-review list", "MIT: on allowlist"),
        )
        self.assertEqual(decisions["server"].reasons, ("AGPL-3.0-only: on denylist",))
        self.assertEqual(decisions["mystery"].reasons, ("Unknown-1.0: not on allowlist",))
        self.assertIn("malformed license expression", decisions["broken"].reasons[0])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
