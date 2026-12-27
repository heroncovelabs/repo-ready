import unittest

from repo_ready.license_gate_d27o10c_135 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    LicenseExpressionError,
    LicensePolicy,
    LicenseSyntaxError,
    Or,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_license_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only", "SSPL-1.0"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


def decide(expr: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(parse_license_expression(expr), policy)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_license_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, Or)
        self.assertIsInstance(tree.right, And)

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_license_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertIsInstance(tree, And)
        self.assertIsInstance(tree.left, Or)
        self.assertIsInstance(tree.right, Or)

    def test_nested_and_inside_or_inside_and(self) -> None:
        tree = parse_license_expression("A OR (B AND (C OR D)) AND E")
        self.assertIsInstance(tree, Or)
        self.assertIsInstance(tree.right, And)
        self.assertIsInstance(tree.right.left, And)

    def test_with_exception_is_attached_to_license(self) -> None:
        tree = parse_license_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree.identifier, "GPL-2.0-only")
        self.assertEqual(tree.exception, "Classpath-exception-2.0")

    def test_with_exception_inside_or(self) -> None:
        tree = parse_license_expression("GPL-2.0-only WITH GCC-exception-3.1 OR MIT")
        self.assertIsInstance(tree, Or)
        self.assertEqual(tree.left.exception, "GCC-exception-3.1")


class TestEvaluation(unittest.TestCase):
    def test_nested_precedence_is_evaluated(self) -> None:
        # AND binds tighter: MIT OR (AGPL AND MIT) == MIT -> allow.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (MIT OR AGPL) AND AGPL -> deny.
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)

    def test_or_takes_best_of_parts(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), ALLOW)

    def test_and_takes_worst_of_parts(self) -> None:
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"X"}, denied={"X"}, copyleft_review={"X"})
        self.assertEqual(decide("X", policy), DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(decide("Totally-Unknown-1.0"), DENY)

    def test_with_pair_listed_as_whole_overrides_denied_base(self) -> None:
        policy = LicensePolicy(
            denied={"GPL-2.0-only"},
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
        )
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1", policy), DENY)
        self.assertEqual(decide("GPL-2.0-only", policy), DENY)

    def test_with_pair_without_whole_entry_falls_back_to_license_alone(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), DENY)
        self.assertEqual(decide("MIT WITH Classpath-exception-2.0"), ALLOW)

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-ONLY or wtfpl"), ALLOW)
        policy = LicensePolicy(allowed={"gpl-2.0-only with classpath-exception-2.0"})
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)

    def test_inventory_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())

    def test_inventory_fail_reports_per_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "bad", "version": "2.0", "license": "AGPL-3.0-only"},
                {"name": "rev", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["bad"])
        self.assertEqual([d.name for d in report.review], ["rev"])
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(decisions, {"ok": ALLOW, "bad": DENY, "rev": REVIEW})

    def test_missing_license_denied_with_reason_and_others_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "empty", "license": "  "}, {"name": "fine", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("missing", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, DENY)
        self.assertEqual(report.decisions[2].decision, ALLOW)

    def test_malformed_license_denied_with_reason_and_others_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "broken", "license": "MIT AND (Apache-2.0"}, {"name": "fine", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_component_decision_fields(self) -> None:
        d = evaluate_component({"name": "pkg", "version": "1.2", "license": "MIT"}, POLICY)
        self.assertEqual((d.name, d.version, d.license, d.decision), ("pkg", "1.2", "MIT", ALLOW))
        self.assertTrue(d.reason)


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_license_expression(text)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unbalanced_open_paren(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren(self) -> None:
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")

    def test_empty_parentheses(self) -> None:
        self.assertSyntaxError("()")

    def test_missing_operator_between_ids_is_rejected(self) -> None:
        # A bare word in operator position is rejected fail-closed; it is
        # reported as an unknown operator, which is also a LicenseExpressionError.
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("MIT Apache-2.0")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_applied_to_group_is_rejected(self) -> None:
        self.assertSyntaxError("(MIT) WITH Classpath-exception-2.0")

    def test_invalid_character(self) -> None:
        self.assertSyntaxError("MIT #")

    def test_non_string_input(self) -> None:
        with self.assertRaises(LicenseSyntaxError):
            parse_license_expression(None)  # type: ignore[arg-type]


class TestUnknownOperators(unittest.TestCase):
    def test_unknown_word_operator(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_license_expression("MIT XOR Apache-2.0")

    def test_symbol_operators(self) -> None:
        for text in ("MIT && Apache-2.0", "MIT | Apache-2.0", "MIT, Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaises(UnknownOperatorError):
                    parse_license_expression(text)

    def test_unknown_operator_is_a_license_expression_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("MIT NOT Apache-2.0")


if __name__ == "__main__":
    unittest.main()
