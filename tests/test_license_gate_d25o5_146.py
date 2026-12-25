import unittest

from repo_ready.license_gate_d25o5_146 import (
    ALLOW,
    DENY,
    REVIEW,
    Component,
    Conjunction,
    Disjunction,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def _decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((LicenseTerm("MIT"), Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            Conjunction((Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))), LicenseTerm("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)))"),
            Conjunction((LicenseTerm("MIT"), Disjunction((LicenseTerm("ISC"), LicenseTerm("Zlib"))))),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Disjunction((LicenseTerm("GPL-2.0-or-later", "Bison-exception-2.2"), LicenseTerm("MIT"))),
        )

    def test_license_ref_and_plus(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            Conjunction((LicenseTerm("LicenseRef-acme"), LicenseTerm("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operator(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT / Apache-2.0")
        self.assert_rejected("MIT && Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")

    def test_misplaced_with(self) -> None:
        self.assert_rejected("GPL-2.0-only WITH")
        self.assert_rejected("(GPL-2.0-only OR MIT) WITH Classpath-exception-2.0")
        self.assert_rejected("WITH Classpath-exception-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_or_picks_most_lenient(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR MIT"), ALLOW)

    def test_and_picks_strictest(self) -> None:
        self.assertEqual(_decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(_decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(_decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(_decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(_decide("(GPL-3.0-or-later OR SSPL-1.0) AND (Apache-2.0 OR MIT)"), REVIEW)

    def test_with_exception_listed_as_a_whole(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)
        self.assertEqual(_decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(_decide("WTFPL"), DENY)

    def test_policy_matching_is_case_insensitive(self) -> None:
        self.assertEqual(_decide("mit"), ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression(LicenseTerm("MIT"), policy)[0], DENY)


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("requests", "Apache-2.0"), Component("click", "BSD-3-Clause OR MIT")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("readline", "GPL-3.0-or-later"),
                Component("mongo", "SSPL-1.0"),
                Component("broken", "MIT OR"),
                Component("unknown", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {item.component.name: item.decision for item in report.decisions}
        self.assertEqual(
            decisions, {"ok": ALLOW, "readline": REVIEW, "mongo": DENY, "broken": DENY, "unknown": DENY}
        )
        self.assertEqual([item.component.name for item in report.by_decision(REVIEW)], ["readline"])

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("lib", "MIT AND LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_reasons_explain_decision(self) -> None:
        denied = evaluate_component(Component("mongo", "MIT AND SSPL-1.0"), POLICY)
        self.assertEqual(denied.reason, "SSPL-1.0 is on the denylist")
        broken = evaluate_component(Component("broken", "MIT XOR ISC"), POLICY)
        self.assertEqual(broken.decision, DENY)
        self.assertIn("invalid license expression", broken.reason)
        chosen = evaluate_component(Component("dual", "SSPL-1.0 OR MIT"), POLICY)
        self.assertEqual([str(term.term) for term in chosen.terms], ["MIT"])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
