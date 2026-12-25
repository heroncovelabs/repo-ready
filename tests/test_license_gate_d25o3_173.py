import unittest

from repo_ready.license_gate_d25o3_173 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    """C1: recursive-descent parsing of AND, OR, WITH and parentheses."""

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left, License("MIT"))
        self.assertIsInstance(node.right, And)

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, And)
        self.assertIsInstance(node.left, Or)
        self.assertEqual(node.right, License("BSD-3-Clause"))

    def test_with_exception_binds_to_its_license_only(self) -> None:
        node = parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertIsInstance(node, And)
        self.assertEqual(
            node.right,
            License("GPL-2.0-only", exception="Classpath-exception-2.0"),
        )

    def test_with_exception_recorded_on_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node.identifier, "GPL-2.0-only")
        self.assertEqual(node.exception, "Classpath-exception-2.0")

    def test_or_later_suffix(self) -> None:
        node = parse_expression("GPL-2.0+")
        self.assertEqual(node, License("GPL-2.0", or_later=True))

    def test_operators_case_insensitive(self) -> None:
        node = parse_expression("mit or apache-2.0 and bsd-3-clause")
        self.assertIsInstance(node, Or)
        self.assertEqual(node.left.identifier.upper(), "MIT")
        self.assertIsInstance(node.right, And)
        self.assertEqual(evaluate_expression("mit OR wtfpl", POLICY), ALLOW)


class TestEvaluation(unittest.TestCase):
    """C1/C2: verdict combination and per-license decisions."""

    def test_or_takes_least_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), ALLOW)

    def test_and_takes_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY), DENY)

    def test_agpl_or_unknown_is_not_a_pass(self) -> None:
        # One half forbidden, the other unknown: OR of deny and deny is deny.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), DENY)

    def test_agpl_or_review_is_review_not_pass(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY), REVIEW)

    def test_nested_precedence_evaluation(self) -> None:
        # MIT OR (AGPL AND MIT) == allow, but (MIT OR AGPL) AND MPL == review.
        self.assertEqual(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY), ALLOW)
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND MPL-2.0", POLICY), REVIEW
        )

    def test_unlisted_license_denied(self) -> None:
        self.assertEqual(evaluate_expression("SomeUnknown-1.0", POLICY), DENY)

    def test_denylist_wins_over_allow_and_review(self) -> None:
        policy = LicensePolicy(
            allowed={"MIT"}, denied={"MIT"}, copyleft_review={"MIT"}
        )
        self.assertEqual(evaluate_expression("MIT", policy), DENY)

    def test_review_list_gives_review(self) -> None:
        self.assertEqual(evaluate_expression("LGPL-2.1-only", POLICY), REVIEW)

    def test_with_exception_whole_term_allowed_although_bare_denied(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            ALLOW,
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy), DENY)

    def test_with_exception_falls_back_to_bare_license(self) -> None:
        # No list names the whole term, so the bare license decides.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY), DENY
        )
        self.assertEqual(
            evaluate_expression("MIT WITH GCC-exception-3.1", POLICY), ALLOW
        )

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY), DENY)
        self.assertEqual(
            evaluate_expression("gpl-2.0-ONLY with classpath-EXCEPTION-2.0",
                                LicensePolicy(allowed={"GPL-2.0-only WITH Classpath-exception-2.0"})),
            ALLOW,
        )

    def test_or_later_falls_back_to_base_id(self) -> None:
        self.assertEqual(evaluate_expression("Apache-2.0+", POLICY), ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0-only+", POLICY), DENY)


class TestPolicyGate(unittest.TestCase):
    """C2: inventory evaluation with per-component decisions."""

    def test_all_allowed_passes(self) -> None:
        result = evaluate_components(
            [{"name": "a", "version": "1", "license": "MIT"},
             {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.blocking(), ())

    def test_denied_component_fails_gate_with_reason(self) -> None:
        result = evaluate_components(
            [{"name": "ok", "license": "MIT"},
             {"name": "bad", "version": "2.0", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(result.passed)
        (blocked,) = result.blocking()
        self.assertEqual(blocked.name, "bad")
        self.assertEqual(blocked.version, "2.0")
        self.assertEqual(blocked.verdict, DENY)
        self.assertIn("denied", blocked.reason)

    def test_review_component_blocks_gate(self) -> None:
        result = evaluate_components([{"name": "x", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].verdict, REVIEW)
        self.assertIn("review", result.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        result = evaluate_components(
            [{"name": "nolic"}, {"name": "good", "license": "MIT"}], POLICY
        )
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("missing", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].verdict, ALLOW)

    def test_blank_license_treated_as_missing(self) -> None:
        result = evaluate_components([{"name": "blank", "license": "   "}], POLICY)
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("missing", result.decisions[0].reason)

    def test_malformed_license_denied_others_still_judged(self) -> None:
        result = evaluate_components(
            [{"name": "broken", "license": "MIT AND (Apache-2.0"},
             {"name": "good", "license": "BSD-3-Clause"}],
            POLICY,
        )
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].verdict, ALLOW)
        self.assertFalse(result.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)


class TestSyntaxErrors(unittest.TestCase):
    """C3: malformed input and unknown operators fail closed."""

    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unknown_operator_rejected(self) -> None:
        self.assertSyntaxError("MIT XOR Apache-2.0")
        self.assertSyntaxError("MIT & Apache-2.0")

    def test_unbalanced_parentheses(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")
        self.assertSyntaxError("MIT OR Apache-2.0)")
        self.assertSyntaxError("()")

    def test_dangling_operators(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR OR Apache-2.0")

    def test_two_licenses_without_operator(self) -> None:
        self.assertSyntaxError("MIT Apache-2.0")

    def test_with_without_exception_or_on_group(self) -> None:
        self.assertSyntaxError("MIT WITH")
        self.assertSyntaxError("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")
        self.assertSyntaxError("MIT WITH GCC-exception-3.1 WITH Other")

    def test_malformed_identifier(self) -> None:
        self.assertSyntaxError("MIT;")
        self.assertSyntaxError("-MIT")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_rejected(self) -> None:
        self.assertSyntaxError("(" * 200 + "MIT" + ")" * 200)

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
