import unittest

from repo_ready.license_gate_d24a6_228 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    license_options,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        expr = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(expr, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))
        self.assertEqual(expr.operands[0].term, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_lowercase_operators_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("gpl-2.0+ or mit"),
            Or((License("gpl-2.0+"), License("mit"))),
        )

    def test_syntax_errors(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT XOR Apache-2.0",
            "MIT Apache-2.0",
            "MIT && Apache-2.0",
            "MIT / Apache-2.0",
            "MIT WITH",
            "MIT WITH (Foo)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "GPL-2.0-only WITH A WITH B",
            "MIT And Apache-2.0",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        self.assertTrue(evaluate("MIT OR GPL-3.0-only AND Apache-2.0", {"MIT"}))
        self.assertFalse(evaluate("(MIT OR GPL-3.0-only) AND Apache-2.0", {"MIT"}))
        self.assertTrue(evaluate("(MIT OR GPL-3.0-only) AND Apache-2.0", {"mit", "apache-2.0"}))

    def test_with_exception_matching(self) -> None:
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(expr, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate(expr, {"GPL-2.0-only"}))
        self.assertFalse(evaluate(expr, {"Classpath-exception-2.0"}))

    def test_license_options(self) -> None:
        options = license_options("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            options,
            [
                frozenset({License("MIT"), License("BSD-3-Clause")}),
                frozenset({License("Apache-2.0"), License("BSD-3-Clause")}),
            ],
        )

    def test_evaluate_rejects_malformed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT XOR Apache-2.0", {"MIT"})


class TestPolicy(unittest.TestCase):
    def test_allowlisted_component(self) -> None:
        decision = evaluate_component("left-pad", "MIT", POLICY, "1.0.0")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.selected, ("MIT",))

    def test_or_picks_best_option(self) -> None:
        decision = evaluate_component("dual", "AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.selected, ("MIT",))

    def test_and_takes_worst_term(self) -> None:
        decision = evaluate_component("combo", "MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("AGPL-3.0-only is on the denylist", decision.reasons)

    def test_copyleft_review(self) -> None:
        decision = evaluate_component("lib", "LGPL-2.1-only AND MIT", POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertIn("LGPL-2.1-only requires copyleft review", decision.reasons)

    def test_exception_term_overrides_denied_base(self) -> None:
        allowed = evaluate_component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(allowed.decision, ALLOW)
        denied = evaluate_component("other", "GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(denied.decision, DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision = evaluate_component("mystery", "WTFPL", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("WTFPL is not covered by the policy",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_component("x", "MIT", policy).decision, DENY)

    def test_malformed_expression_denies_component(self) -> None:
        decision = evaluate_component("broken", "MIT XOR Apache-2.0", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed license expression", decision.reasons[0])

    def test_inventory_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "(Apache-2.0 OR GPL-2.0-only) AND BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_inventory_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "MPL-2.0"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual([d.name for d in report.by_decision(REVIEW)], ["b"])

    def test_inventory_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "MPL-2.0"},
                {"name": "c", "license": "AGPL-3.0-only"},
                {"name": "d", "license": "MIT AND"},
                {"name": "e"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["c", "d", "e"])
        self.assertEqual(report.decisions[4].reasons, ("missing license expression",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
