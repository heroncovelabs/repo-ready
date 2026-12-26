import unittest

from repo_ready.license_gate_d26o8a_022 import (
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
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)))"),
            And((License("MIT"), Or((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_plus_suffix_is_part_of_identifier(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(fragment, str(caught.exception))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "expected ')'")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")

    def test_missing_operand(self) -> None:
        self.assertRejected("MIT AND", "end of expression")
        self.assertRejected("OR MIT", "expected a license identifier")
        self.assertRejected("()", "expected a license identifier")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT Apache-2.0", "unknown operator")

    def test_lowercase_operator(self) -> None:
        self.assertRejected("MIT or Apache-2.0", "unknown operator 'or'")

    def test_unexpected_character(self) -> None:
        self.assertRejected("MIT / Apache-2.0", "unexpected character '/'")

    def test_bad_with_usage(self) -> None:
        self.assertRejected("MIT WITH", "end of expression")
        self.assertRejected("MIT WITH (Classpath-exception-2.0)", "exception identifier")
        self.assertRejected("(MIT) WITH Classpath-exception-2.0", "single license")
        self.assertRejected("MIT WITH A WITH B", "unexpected 'WITH'")

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def decision(self, text: str) -> str:
        return evaluate_expression(text, POLICY)[0]

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), ALLOW)
        terms = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)[1]
        self.assertEqual([term.term for term in terms], ["MIT"])

    def test_and_takes_strictest(self) -> None:
        self.assertEqual(self.decision("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decision("MIT AND SSPL-1.0"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(self.decision("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self.decision("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decision("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)

    def test_unlisted_is_denied_and_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(self.decision("WTFPL"), DENY)
        self.assertEqual(self.decision("mit"), ALLOW)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.reason for item in report.decisions], ["all licenses allowed"] * 2)

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "banned", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, REVIEW, DENY])
        self.assertEqual(report.decisions[1].reason, "LGPL-2.1-only is copyleft and needs review")
        self.assertEqual(report.decisions[2].reason, "AGPL-3.0-only is denylisted")

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_malformed_components_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
                "not-a-mapping",
            ],
            POLICY,
        )
        self.assertEqual([item.decision for item in report.decisions], [DENY] * 3)
        self.assertIn("invalid expression: unknown operator 'XOR'", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].reason, "missing license expression")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_rejects_non_sequence_inventory(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "x"}, POLICY)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
