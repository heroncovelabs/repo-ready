import unittest

from repo_ready.license_gate_d26o7b_146 import (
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
    deny=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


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
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("MPL-2.0"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_round_trip_rendering(self) -> None:
        text = "MIT OR (Apache-2.0 AND GPL-2.0-only WITH Classpath-exception-2.0)"
        self.assertEqual(str(parse_expression(text)), text)

    def test_syntax_errors(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "end of expression",
            "OR MIT": "expected a license identifier",
            "(MIT OR Apache-2.0": "missing closing parenthesis",
            "MIT)": "unbalanced closing parenthesis",
            "()": "expected a license identifier",
            "MIT WITH": "end of expression",
            "MIT WITH AND": "expected a license identifier",
            "MIT Apache-2.0": "unknown operator",
            "MIT and Apache-2.0": "unknown operator",
            "MIT && Apache-2.0": "unknown operator",
            "MIT XOR Apache-2.0": "unknown operator",
            "MIT AND $bad": "invalid license identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, message):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("MPL-2.0"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)

    def test_unknown_license_fails_closed(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("WTFPL"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("WTFPL: not on the allowlist",))

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        # Parsed as MIT OR (Apache-2.0 AND AGPL-3.0-only): MIT is selectable.
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        # Grouping forces AGPL-3.0-only to apply.
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(MIT OR (AGPL-3.0-only AND Apache-2.0)) AND (MPL-2.0 OR WTFPL)"), REVIEW)

    def test_with_exception_listed_as_pair(self) -> None:
        self.assertEqual(decide("GPL-2.0-only"), DENY)
        decision, reasons = evaluate_expression(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"), POLICY
        )
        self.assertEqual(decision, ALLOW)
        self.assertEqual(reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",))

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(decide("MIT WITH Some-exception"), ALLOW)

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        self.assertEqual(evaluate_expression(License("MIT"), policy)[0], DENY)


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, ALLOW)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "LGPL-2.1-only"},
                {"name": "strong", "version": "3.0", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, DENY)
        by_name = {c.name: c for c in report.components}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["weak"].decision, REVIEW)
        self.assertEqual(by_name["weak"].reasons, ("LGPL-2.1-only: copyleft, requires review",))
        self.assertEqual(by_name["strong"].decision, DENY)
        self.assertEqual(
            by_name["strong"].reasons,
            ("MIT: allowlisted", "AGPL-3.0-only: denylisted"),
        )

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, REVIEW)

    def test_malformed_expression_is_denied(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "version": "1", "license": "MIT || Apache-2.0"},
                {"name": "missing", "version": "1"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        for component in report.components:
            with self.subTest(name=component.name):
                self.assertEqual(component.decision, DENY)
                self.assertTrue(component.reasons[0].startswith("malformed license expression:"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
