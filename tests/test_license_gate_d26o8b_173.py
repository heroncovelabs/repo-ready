import unittest

from repo_ready.license_gate_d26o8b_173 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

MIT = License("MIT")
APACHE = License("Apache-2.0")
GPL = License("GPL-2.0-only")


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), MIT)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Or((MIT, And((APACHE, GPL)))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR GPL-2.0-only"),
            Or((And((MIT, APACHE)), GPL)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only"),
            And((Or((MIT, APACHE)), GPL)),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR GPL-2.0-only)")
        self.assertEqual(node, Or((And((MIT, Or((APACHE, License("BSD-3-Clause"))))), GPL)))
        self.assertEqual(str(node), "MIT AND (Apache-2.0 OR BSD-3-Clause) OR GPL-2.0-only")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), MIT)),
        )

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme"),
            And((License("GPL-2.0+"), License("LicenseRef-acme"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assert_rejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND", "unexpected end")
        self.assert_rejected("OR MIT", "expected license identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0", "unexpected end")
        self.assert_rejected("MIT OR Apache-2.0)", "unbalanced")
        self.assert_rejected("()", "expected license identifier")

    def test_invalid_with(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH", "unexpected end")
        self.assert_rejected("GPL-2.0-only WITH AND", "expected exception identifier")
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "single license")

    def test_invalid_identifier(self) -> None:
        self.assert_rejected("MIT OR Apache/2.0", "invalid license identifier")

    def test_non_string(self) -> None:
        self.assert_rejected(None, "must be a string")  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate("MIT OR Apache-2.0 AND GPL-2.0-only", accepted))
        self.assertFalse(evaluate("(MIT OR Apache-2.0) AND GPL-2.0-only", accepted))

    def test_case_insensitive(self) -> None:
        self.assertTrue(evaluate("mit AND APACHE-2.0", ["MIT", "apache-2.0"]))

    def test_with_exception_terms(self) -> None:
        term = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate(term, [term]))
        self.assertTrue(evaluate(term, ["GPL-2.0-only"]))
        self.assertFalse(evaluate("GPL-2.0-only", [term]))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT OR", ["MIT"])


class TestPolicyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allow=frozenset({"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"}),
            deny=frozenset({"AGPL-3.0-only"}),
            copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
        )

    def decide(self, expression: str | None) -> tuple[str, tuple[str, ...]]:
        report = evaluate_inventory([{"name": "pkg", "version": "1.0", "license": expression}], self.policy)
        (component,) = report.decisions
        return component.decision, component.reasons

    def test_allowlist_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "apache-2.0 AND MIT"},
            ],
            self.policy,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([component.decision for component in report.decisions], [ALLOW, ALLOW])

    def test_denylist_fails(self) -> None:
        decision, reasons = self.decide("MIT AND AGPL-3.0-only")
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("AGPL-3.0-only is on the denylist",))

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("WTFPL"), (DENY, ("WTFPL is not on the allowlist",)))

    def test_copyleft_review(self) -> None:
        self.assertEqual(self.decide("LGPL-2.1-only"), (REVIEW, ("LGPL-2.1-only requires copyleft review",)))

    def test_or_picks_most_favourable_option(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), (ALLOW, ("MIT is on the allowlist",)))
        self.assertEqual(self.decide("AGPL-3.0-only OR GPL-2.0-only")[0], REVIEW)

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(self.decide("MIT OR AGPL-3.0-only AND Apache-2.0")[0], ALLOW)
        self.assertEqual(self.decide("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only")[0], REVIEW)

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0")[0], ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-2.0")[0], REVIEW)

    def test_malformed_or_missing_license_is_denied(self) -> None:
        decision, reasons = self.decide("MIT XOR Apache-2.0")
        self.assertEqual(decision, DENY)
        self.assertIn("invalid license expression: unknown operator 'XOR'", reasons[0])
        self.assertEqual(self.decide(None)[0], DENY)

    def test_report_status_and_grouping(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "copyleft", "version": "1", "license": "GPL-2.0-only"},
            ],
            self.policy,
        )
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)
        self.assertEqual([component.name for component in report.by_decision(REVIEW)], ["copyleft"])

        report = evaluate_inventory(
            [
                {"name": "copyleft", "version": "1", "license": "GPL-2.0-only"},
                {"name": "bad", "version": "1", "license": "AGPL-3.0-only"},
            ],
            self.policy,
        )
        self.assertEqual(report.status, DENY)
        self.assertEqual([component.name for component in report.by_decision(DENY)], ["bad"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], self.policy).passed)


if __name__ == "__main__":
    unittest.main()
