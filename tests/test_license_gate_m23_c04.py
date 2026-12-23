import unittest

from repo_ready.license_gate_m23_c04 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), License("MPL-2.0"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(parse_expression("LicenseRef-Acme"), License("LicenseRef-Acme"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: object) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)  # type: ignore[arg-type]

    def test_malformed_expressions(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
            "MIT AND AND Apache-2.0",
            "GPL+2.0",
        ):
            with self.subTest(text=text):
                self.assertRejected(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, Apache-2.0"):
            with self.subTest(text=text):
                self.assertRejected(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR Apache-2.0")
        self.assertEqual(caught.exception.position, 4)
        self.assertIn("unknown operator 'XOR'", str(caught.exception))

    def test_non_string_rejected(self) -> None:
        self.assertRejected(None)


class TestEvaluation(unittest.TestCase):
    def decide(self, text: str) -> str:
        return evaluate_expression(parse_expression(text), POLICY)[0]

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only OR MIT"), ALLOW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(self.decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)

    def test_with_exception_can_be_allowed_specifically(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(self.decide("MIT WITH Some-exception"), ALLOW)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decide("mit"), ALLOW)

    def test_and_reports_determining_terms(self) -> None:
        decision, terms = evaluate_expression(parse_expression("MIT AND MPL-2.0 AND LGPL-2.1-only"), POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(terms, (License("MPL-2.0"), License("LGPL-2.1-only")))


class TestInventoryGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed by policy: Apache-2.0")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "weak", "license": "MPL-2.0"},
                {"name": "strong", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["weak"].decision, REVIEW)
        self.assertIn("requires review", decisions["weak"].reason)
        self.assertEqual(decisions["strong"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed expression", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual(decisions["missing"].reason, "no license declared")

    def test_review_blocks_pass(self) -> None:
        report = evaluate_inventory([{"name": "weak", "license": "LGPL-2.1-only AND MIT"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
