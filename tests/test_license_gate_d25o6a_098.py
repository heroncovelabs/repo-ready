import unittest

from repo_ready.license_gate_d25o6a_098 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    alternatives,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParser(unittest.TestCase):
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
            And(Or(License("MIT"), License("Apache-2.0")), Or(License("BSD-3-Clause"), License("ISC"))),
        )

    def test_with_exception_binds_to_single_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_license_refs_and_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("LicenseRef-Acme"), License("LicenseRef-Acme"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_alternatives_expand_to_disjunctive_sets(self) -> None:
        options = alternatives(parse_expression("(MIT OR ISC) AND Apache-2.0"))
        self.assertEqual(
            options,
            [
                frozenset({License("MIT"), License("Apache-2.0")}),
                frozenset({License("ISC"), License("Apache-2.0")}),
            ],
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Apache-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH Foo WITH Bar",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT and Apache-2.0", "MIT & Apache-2.0", "MIT / Apache-2.0", "MIT, ISC", "MIT XOR ISC"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_lowercase_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'or'"):
            parse_expression("MIT or ISC")


class TestSatisfies(unittest.TestCase):
    def test_precedence_affects_satisfaction(self) -> None:
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", {"MIT"}))

    def test_with_exception_matches_full_term_or_bare_license(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"MIT"}))


class TestPolicy(unittest.TestCase):
    def test_allowlisted_component_passes(self) -> None:
        decision = evaluate_component("requests", "Apache-2.0", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.selected, ("Apache-2.0",))

    def test_or_picks_most_favourable_alternative(self) -> None:
        decision = evaluate_component("dual", "AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.selected, ("MIT",))

    def test_and_with_denylisted_license_is_denied(self) -> None:
        decision = evaluate_component("mongo", "MIT AND SSPL-1.0", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("SSPL-1.0 is denylisted",))

    def test_copyleft_requires_review(self) -> None:
        decision = evaluate_component("readline", "MIT AND GPL-3.0-or-later", POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reasons, ("GPL-3.0-or-later is copyleft and requires review",))

    def test_allowlisted_exception_overrides_copyleft_review(self) -> None:
        self.assertEqual(
            evaluate_component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision, ALLOW
        )
        self.assertEqual(evaluate_component("gpl", "GPL-2.0-only WITH Autoconf-exception-2.0", POLICY).decision, REVIEW)

    def test_unknown_license_fails_closed(self) -> None:
        decision = evaluate_component("mystery", "LicenseRef-Acme", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("not in the allowlist", decision.reasons[0])

    def test_missing_or_malformed_expression_is_denied(self) -> None:
        self.assertEqual(evaluate_component("none", None, POLICY).decision, DENY)
        malformed = evaluate_component("bad", "MIT and ISC", POLICY)
        self.assertEqual(malformed.decision, DENY)
        self.assertIn("invalid license expression", malformed.reasons[0])

    def test_inventory_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "Apache-2.0 OR GPL-2.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)

    def test_inventory_review_still_passes(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "LGPL-2.1-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.by_decision(REVIEW), ["b"])

    def test_inventory_fail(self) -> None:
        report = evaluate_inventory(
            {"ok": "MIT", "copyleft": "GPL-2.0-only", "blocked": "AGPL-3.0-only", "broken": "(MIT"}, POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual(report.by_decision(DENY), ["blocked", "broken"])
        self.assertEqual(report.by_decision(ALLOW), ["ok"])
        self.assertEqual([d.component for d in report.decisions], ["blocked", "broken", "copyleft", "ok"])


if __name__ == "__main__":
    unittest.main()
