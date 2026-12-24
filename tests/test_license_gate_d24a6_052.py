import unittest

from repo_ready.license_gate_d24a6_052 import (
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
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    review={"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"},
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY.classify)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("GPL-2.0-only"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction(
                        (License("BSD-3-Clause"), Conjunction((License("MPL-2.0"), License("ISC"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Disjunction((License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            License("DocumentRef-spdx:LicenseRef-custom"),
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        bad = [
            "",
            "   ",
            "MIT OR",
            "AND MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "GPL-2.0-only WITH Classpath-exception-2.0+",
        ]
        for expression in bad:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_unknown_operators_raise_dedicated_error(self) -> None:
        for expression in ["MIT and Apache-2.0", "MIT Or Apache-2.0", "MIT && Apache-2.0", "MIT | ISC", "MIT/ISC"]:
            with self.subTest(expression=expression), self.assertRaises(LicenseExpressionError):
                parse_expression(expression)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_and_takes_worst(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only"), ALLOW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT AND GPL-2.0-only"), REVIEW)

    def test_precedence_changes_decision(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), DENY)
        self.assertEqual(decide("SSPL-1.0 AND (MIT OR AGPL-3.0-only)"), DENY)
        self.assertEqual(decide("(SSPL-1.0 OR (MPL-2.0 AND MIT)) AND Apache-2.0"), REVIEW)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_unknown_license_fails_closed(self) -> None:
        self.assertEqual(decide("WTFPL"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(policy.classify(License("MIT")), DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("apache-2.0"), ALLOW)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_for_allowed_inventory(self) -> None:
        report = evaluate_inventory(
            [{"name": "requests", "license": "Apache-2.0"}, {"name": "attrs", "license": "MIT OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_gate_flags_copyleft_for_review(self) -> None:
        report = evaluate_inventory([{"name": "libfoo", "license": "LGPL-2.1-only"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertIn("review", report.decisions[0].reason)

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "MPL-2.0"},
                {"name": "denied", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT OR"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertEqual(decisions["denied"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed", decisions["broken"].reason)
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertIn("missing", decisions["missing"].reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
