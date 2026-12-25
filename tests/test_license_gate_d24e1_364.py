import unittest

from repo_ready.license_gate_d24e1_364 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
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

    def test_round_trip_string(self) -> None:
        node = parse_expression("MIT AND (Apache-2.0 OR GPL-2.0+ WITH GCC-exception-2.0)")
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR GPL-2.0+ WITH GCC-exception-2.0)")

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH (Apache-2.0)",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & ISC", "MIT/ISC", "MIT, ISC"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def evaluate(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_or_picks_best_option(self) -> None:
        self.assertEqual(self.evaluate("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_imposes_worst_option(self) -> None:
        self.assertEqual(self.evaluate("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(self.evaluate("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence(self) -> None:
        self.assertEqual(self.evaluate("SSPL-1.0 AND MIT OR Apache-2.0"), ALLOW)
        self.assertEqual(self.evaluate("SSPL-1.0 AND (MIT OR Apache-2.0)"), DENY)

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(self.evaluate("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.evaluate("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(self.evaluate("Foo-1.0 WITH Classpath-exception-2.0"), DENY)

    def test_case_insensitive_identifiers(self) -> None:
        self.assertEqual(self.evaluate("mit"), ALLOW)

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reason = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reason, "WTFPL is not on the allowlist")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "MIT is allowlisted")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "lgpl", "version": "2", "license": "LGPL-2.1-only"},
                {"name": "agpl", "version": "3", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4", "license": "MIT OR"},
                {"name": "missing", "version": "5"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: (item.decision, item.reason) for item in report.decisions}
        self.assertEqual(decisions["ok"], (ALLOW, "MIT is allowlisted"))
        self.assertEqual(decisions["lgpl"], (REVIEW, "LGPL-2.1-only requires copyleft review"))
        self.assertEqual(decisions["agpl"], (DENY, "AGPL-3.0-only is denylisted"))
        self.assertEqual(decisions["broken"][0], DENY)
        self.assertTrue(decisions["broken"][1].startswith("invalid license expression"))
        self.assertEqual(decisions["missing"], (DENY, "no license declared"))
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["lgpl"])

    def test_review_alone_blocks_gate(self) -> None:
        report = evaluate_inventory([{"name": "lgpl", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].decision, DENY)


if __name__ == "__main__":
    unittest.main()
