import unittest

from repo_ready.license_gate_d26o7a_158 import (
    ALLOW,
    DENY,
    REVIEW,
    LicenseAnd,
    LicenseExpressionError,
    LicenseOr,
    LicensePolicy,
    LicenseRef,
    LicenseWith,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only", "WTFPL-DENIED"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


def decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy)[0]


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(tree, LicenseOr)
        self.assertEqual(tree.operands[0], LicenseRef("MIT"))
        self.assertIsInstance(tree.operands[1], LicenseAnd)

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(tree, LicenseAnd)
        self.assertIsInstance(tree.operands[0], LicenseOr)

    def test_nested_parentheses_build_nested_tree(self) -> None:
        tree = parse_expression("MIT AND ((MIT OR BSD-3-Clause) AND Apache-2.0)")
        self.assertIsInstance(tree, LicenseAnd)
        inner = tree.operands[1]
        self.assertIsInstance(inner, LicenseAnd)
        self.assertIsInstance(inner.operands[0], LicenseOr)

    def test_with_exception_is_parsed_as_single_term(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(tree, LicenseOr)
        self.assertEqual(
            tree.operands[0],
            LicenseWith("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_nested_and_or_precedence_decision(self) -> None:
        # MIT OR (DENY AND ALLOW) -> MIT wins, the AND group is not reached first.
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (MIT OR AGPL) AND AGPL -> AGPL decides through the AND.
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)

    def test_syntax_error_on_empty_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("   ")

    def test_syntax_error_on_trailing_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND")

    def test_syntax_error_on_leading_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("OR MIT")

    def test_syntax_error_on_double_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT AND OR Apache-2.0")

    def test_syntax_error_on_unbalanced_open_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_on_unbalanced_close_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT OR Apache-2.0)")

    def test_syntax_error_on_empty_parentheses(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("()")

    def test_syntax_error_on_two_adjacent_ids(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT Apache-2.0")

    def test_syntax_error_on_with_without_exception(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")

    def test_syntax_error_on_chained_with(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 WITH GCC-exception-3.1")

    def test_syntax_error_on_invalid_character(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT, Apache-2.0")

    def test_syntax_error_on_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_unknown_operator(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operator_is_a_license_expression_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))


class TestEvaluation(unittest.TestCase):
    def test_denylist_wins_over_allowlist_and_review(self) -> None:
        policy = LicensePolicy(allowed={"X-1"}, denied={"X-1"}, copyleft_review={"X-1"})
        self.assertEqual(decide("X-1", policy), DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"X-1"}, copyleft_review={"X-1"})
        self.assertEqual(decide("X-1", policy), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(decide("Unknown-1.0"), DENY)

    def test_or_takes_best_operand(self) -> None:
        # AGPL is denied, WTFPL is unlisted: OR must not fail on the denied half.
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR Unknown-1.0"), DENY)
        self.assertEqual(decide("LGPL-2.1-only OR AGPL-3.0-only"), REVIEW)

    def test_and_takes_worst_operand(self) -> None:
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT AND Apache-2.0"), ALLOW)

    def test_or_of_denied_and_unknown_is_not_allowed(self) -> None:
        self.assertNotEqual(decide("AGPL-3.0-only OR WTFPL-UNKNOWN"), ALLOW)

    def test_with_whole_term_entry_overrides_denied_base(self) -> None:
        policy = LicensePolicy(
            denied={"GPL-2.0-only"},
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW
        )
        self.assertEqual(decide("GPL-2.0-only", policy), DENY)

    def test_with_falls_back_to_base_when_whole_is_unlisted(self) -> None:
        policy = LicensePolicy(denied={"GPL-2.0-only"})
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1", policy), DENY)

    def test_with_falls_back_to_allowed_base(self) -> None:
        policy = LicensePolicy(allowed={"MIT"})
        self.assertEqual(decide("MIT WITH Some-exception", policy), ALLOW)

    def test_with_whole_term_on_denylist_denies(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only"},
            denied={"GPL-2.0-only WITH Classpath-exception-2.0"},
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), DENY
        )

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("APACHE-2.0 OR unknown"), ALLOW)
        policy = LicensePolicy(allowed={"gpl-2.0-only WITH classpath-EXCEPTION-2.0"})
        self.assertEqual(
            decide("GPL-2.0-ONLY WITH Classpath-exception-2.0", policy), ALLOW
        )

    def test_reason_names_decisive_licenses(self) -> None:
        decision, reason = evaluate_expression("MIT AND AGPL-3.0-only", POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("AGPL-3.0-only on denylist -> deny", reason)
        self.assertIn("MIT on allowlist -> allow", reason)


class TestPolicyGate(unittest.TestCase):
    def test_gate_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_gate_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["b"])
        self.assertEqual(report.failures[0].decision, DENY)

    def test_gate_fails_on_review_component(self) -> None:
        report = evaluate_inventory([{"name": "c", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)

    def test_gate_fails_on_unlisted_component(self) -> None:
        report = evaluate_inventory([{"name": "u", "license": "Mystery-1.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertIn("no policy list", report.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "nolic"},
                {"name": "ok", "license": "MIT"},
                {"name": "blank", "license": "   "},
            ],
            POLICY,
        )
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("nolic", DENY), ("ok", ALLOW), ("blank", DENY)],
        )
        self.assertIn("missing license", report.decisions[0].reason)

    def test_non_string_license_denied(self) -> None:
        report = evaluate_inventory(
            [{"name": "num", "license": 42}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("must be a string", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_malformed_license_denied_with_reason_and_others_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT AND"},
                {"name": "xor", "license": "MIT XOR Apache-2.0"},
                {"name": "ok", "license": "BSD-3-Clause"},
            ],
            POLICY,
        )
        self.assertEqual(
            [d.decision for d in report.decisions], [DENY, DENY, ALLOW]
        )
        self.assertIn("malformed license", report.decisions[0].reason)
        self.assertIn("unknown operator", report.decisions[1].reason)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
