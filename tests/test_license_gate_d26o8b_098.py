import unittest

from repo_ready.license_gate_d26o8b_098 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Compound("OR", (License("MIT"), Compound("AND", (License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND ISC))"),
            Compound(
                "AND",
                (
                    Compound("OR", (License("MIT"), License("Apache-2.0"))),
                    Compound("OR", (License("BSD-3-Clause"), Compound("AND", (License("MPL-2.0"), License("ISC"))))),
                ),
            ),
        )

    def test_with_exception(self) -> None:
        expression = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            expression,
            Compound("OR", (License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(expression), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_syntax_errors(self) -> None:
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
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH Foo WITH Bar",
            "MIT AND AND Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_option(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_worst_term(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(AGPL-3.0-only OR (MIT AND LGPL-2.1-only)) AND Apache-2.0"), REVIEW)

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(decide("GPL-2.0-only"), DENY)
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(decide("MIT WITH Some-exception"), ALLOW)

    def test_unlisted_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL is not on the allowlist",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)

    def test_and_reasons_list_worst_terms(self) -> None:
        _, reasons = evaluate_expression(parse_expression("MIT AND MPL-2.0 AND LGPL-2.1-only"), POLICY)
        self.assertEqual(reasons, ("MPL-2.0 requires copyleft review", "LGPL-2.1-only requires copyleft review"))


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR AGPL-3.0-only"}],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reasons, ("Apache-2.0 is allowlisted",))

    def test_policy_review(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MIT"}, {"name": "b", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "blocked", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        blocked = report.decisions[2]
        self.assertEqual((blocked.name, blocked.decision), ("blocked", DENY))
        self.assertEqual(blocked.reasons, ("AGPL-3.0-only is denylisted",))

    def test_malformed_or_missing_expression_is_denied(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT XOR Apache-2.0"}, {"name": "missing"}, {"name": "odd", "license": 42}],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        for decision in report.decisions:
            with self.subTest(name=decision.name):
                self.assertEqual(decision.decision, DENY)
                self.assertTrue(decision.reasons[0].startswith("invalid license expression:"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
