import unittest

from repo_ready.license_gate_d27o10c_023 import (
    ALLOW,
    DENY,
    REVIEW,
    Binary,
    LicenseExpressionError,
    LicenseRef,
    LicensePolicy,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def verdict(expr: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expr, policy).verdict


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Binary)
        self.assertEqual(node.op, "OR")
        self.assertEqual(node.left, LicenseRef("MIT"))
        self.assertEqual(node.right, Binary("AND", LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")))

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.left, Binary("OR", LicenseRef("MIT"), LicenseRef("Apache-2.0")))

    def test_nested_and_inside_or_inside_and(self) -> None:
        node = parse_expression("A AND (B OR (C AND D))")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.right.op, "OR")
        self.assertEqual(node.right.right, Binary("AND", LicenseRef("C"), LicenseRef("D")))

    def test_nested_and_inside_or_evaluates_by_precedence(self) -> None:
        # MIT OR (Apache-2.0 AND AGPL-3.0-only): OR takes MIT's allow.
        self.assertEqual(verdict("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        # (MIT AND AGPL) OR AGPL: both halves deny.
        self.assertEqual(verdict("(MIT AND AGPL-3.0-only) OR AGPL-3.0-only"), DENY)

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(parse_expression("mit or apache-2.0").op, "OR")
        self.assertEqual(verdict("mit or agpl-3.0-only"), ALLOW)
        self.assertEqual(verdict("mit Or Agpl-3.0-only"), ALLOW)


class TestWithException(unittest.TestCase):
    def test_with_attaches_exception_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_whole_with_term_allowed_although_license_denied(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(verdict("GPL-2.0-only"), DENY)

    def test_unlisted_with_term_falls_back_to_license_alone(self) -> None:
        # Exception unknown: the license id alone decides (denied here).
        self.assertEqual(verdict("GPL-2.0-only WITH Bison-exception-2.2"), DENY)
        # Allowed license with an unlisted exception stays allowed.
        self.assertEqual(verdict("MIT WITH LLVM-exception"), ALLOW)

    def test_with_after_group_is_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0) WITH LLVM-exception")

    def test_with_without_exception_is_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("GPL-2.0-only WITH")


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(verdict("MIT"), ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only"), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(verdict("MPL-2.0"), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(result.verdict, DENY)
        self.assertIn("not on any policy list", result.reason)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(verdict("MIT", policy), DENY)

    def test_denylist_wins_over_review(self) -> None:
        policy = LicensePolicy(denied={"MPL-2.0"}, review={"MPL-2.0"})
        self.assertEqual(verdict("MPL-2.0", policy), DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR WTFPL"), DENY)
        self.assertEqual(verdict("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(verdict("MPL-2.0 OR AGPL-3.0-only"), REVIEW)
        self.assertEqual(verdict("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(verdict("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(verdict("MIT AND WTFPL"), DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(verdict("mit"), ALLOW)
        self.assertEqual(verdict("agpl-3.0-ONLY"), DENY)
        self.assertEqual(
            verdict("gpl-2.0-only with classpath-EXCEPTION-2.0"), ALLOW
        )

    def test_inventory_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "c", "version": "3", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.verdict for d in report.decisions], [ALLOW, DENY, REVIEW])
        self.assertFalse(report.passed)
        self.assertTrue(evaluate_inventory([{"name": "a", "license": "MIT"}], POLICY).passed)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "nolic", "version": "1"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("missing", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].verdict, ALLOW)

    def test_malformed_license_denied_not_raised_in_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "version": "1", "license": "MIT AND (Apache-2.0"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("malformed", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].verdict, ALLOW)


class TestSyntaxErrors(unittest.TestCase):
    def test_unbalanced_open_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT OR Apache-2.0)")

    def test_empty_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("   ")

    def test_dangling_operator(self) -> None:
        for bad in ("MIT AND", "OR MIT", "MIT OR OR Apache-2.0", "()"):
            with self.subTest(expr=bad), self.assertRaises(LicenseExpressionError):
                parse_expression(bad)

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        for bad in ("MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT NOT BSD-3-Clause"):
            with self.subTest(expr=bad), self.assertRaises(UnknownOperatorError):
                parse_expression(bad)

    def test_unknown_operator_is_a_license_expression_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))

    def test_non_string_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_malformed_id(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("+")

    def test_evaluate_raises_on_syntax_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


if __name__ == "__main__":
    unittest.main()
