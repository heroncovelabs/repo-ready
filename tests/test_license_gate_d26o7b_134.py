import unittest

from repo_ready.license_gate_d26o7b_134 import (
    Compound,
    Component,
    Decision,
    License,
    LicensePolicy,
    SpdxError,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse,
)


POLICY = LicensePolicy.from_lists(
    allowed=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_simple_license(self) -> None:
        self.assertEqual(parse("MIT"), License("MIT"))

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        # MIT OR (Apache-2.0 AND BSD-3-Clause)
        node = parse("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, Compound)
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.left, License("MIT"))
        self.assertEqual(node.right, Compound("AND", License("Apache-2.0"), License("BSD-3-Clause")))

    def test_parentheses_override_precedence(self) -> None:
        # (MIT OR Apache-2.0) AND BSD-3-Clause
        node = parse("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.left, Compound("OR", License("MIT"), License("Apache-2.0")))
        self.assertEqual(node.right, License("BSD-3-Clause"))

    def test_nested_parentheses(self) -> None:
        node = parse("((MIT))")
        self.assertEqual(node, License("MIT"))

    def test_operators_case_insensitive(self) -> None:
        node = parse("mit or apache-2.0")
        self.assertEqual(node.operator, "OR")
        self.assertIs(evaluate_expression("mit or apache-2.0", POLICY), Decision.ALLOW)

    def test_or_is_left_associative_chain(self) -> None:
        node = parse("A OR B OR C")
        self.assertEqual(node, Compound("OR", Compound("OR", License("A"), License("B")), License("C")))

    def test_unbalanced_open_paren_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("MIT OR Apache-2.0)")

    def test_dangling_operator_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("MIT AND")

    def test_leading_operator_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("OR MIT")

    def test_missing_operator_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("MIT Apache-2.0")

    def test_with_without_exception_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("GPL-2.0-only WITH")

    def test_with_on_parenthesised_group_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_empty_expression_is_syntax_error(self) -> None:
        for text in ("", "   ", "()"):
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse(text)

    def test_empty_parentheses_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("MIT AND ()")

    def test_invalid_identifier_characters_are_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse("MIT;GPL")

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT NOT BSD-3-Clause", "MIT nand Apache-2.0"):
            with self.subTest(text=text), self.assertRaises(SpdxUnknownOperatorError):
                parse(text)

    def test_errors_are_spdx_errors(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, SpdxError))
        self.assertTrue(issubclass(SpdxUnknownOperatorError, SpdxError))

    def test_non_string_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_single_ids(self) -> None:
        self.assertIs(evaluate_expression("MIT", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("LGPL-2.1-only", POLICY), Decision.REVIEW)
        self.assertIs(evaluate_expression("AGPL-3.0-only", POLICY), Decision.DENY)

    def test_unknown_license_is_denied(self) -> None:
        self.assertIs(evaluate_expression("WTFPL", POLICY), Decision.DENY)

    def test_case_insensitive_ids(self) -> None:
        self.assertIs(evaluate_expression("mit", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("agpl-3.0-ONLY", POLICY), Decision.DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowed=["X"], denied=["X"])
        self.assertIs(evaluate_expression("X", policy), Decision.DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allowed=["X"], review=["X"])
        self.assertIs(evaluate_expression("X", policy), Decision.REVIEW)

    def test_or_takes_best_part(self) -> None:
        self.assertIs(evaluate_expression("AGPL-3.0-only OR MIT", POLICY), Decision.ALLOW)

    def test_or_with_forbidden_and_unknown_is_denied(self) -> None:
        # Regression: must not pass just because one half is merely unknown.
        self.assertIs(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY), Decision.DENY)

    def test_and_takes_worst_part(self) -> None:
        self.assertIs(evaluate_expression("MIT AND LGPL-2.1-only", POLICY), Decision.REVIEW)
        self.assertIs(evaluate_expression("MIT AND AGPL-3.0-only", POLICY), Decision.DENY)

    def test_nested_and_or_precedence(self) -> None:
        # MIT OR (AGPL AND MIT) -> MIT OR DENY -> ALLOW
        self.assertIs(evaluate_expression("MIT OR AGPL-3.0-only AND MIT", POLICY), Decision.ALLOW)
        # (MIT OR AGPL) AND LGPL -> ALLOW AND REVIEW -> REVIEW
        self.assertIs(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only", POLICY), Decision.REVIEW
        )
        # (AGPL OR WTFPL) AND MIT -> DENY AND ALLOW -> DENY
        self.assertIs(
            evaluate_expression("(AGPL-3.0-only OR WTFPL) AND MIT", POLICY), Decision.DENY
        )

    def test_with_exception_allowed_as_whole_although_base_denied(self) -> None:
        self.assertIs(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            Decision.ALLOW,
        )
        # The base id alone is still denied.
        self.assertIs(evaluate_expression("GPL-2.0-only", POLICY), Decision.DENY)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        # No list names "MIT WITH LLVM-exception", so the base id decides.
        self.assertIs(evaluate_expression("MIT WITH LLVM-exception", POLICY), Decision.ALLOW)
        self.assertIs(evaluate_expression("AGPL-3.0-only WITH LLVM-exception", POLICY), Decision.DENY)

    def test_with_whole_entry_on_denylist_denies(self) -> None:
        policy = LicensePolicy.from_lists(allowed=["GPL-2.0-only"], denied=["GPL-2.0-only WITH X"])
        self.assertIs(evaluate_expression("GPL-2.0-only WITH X", policy), Decision.DENY)
        self.assertIs(evaluate_expression("GPL-2.0-only", policy), Decision.ALLOW)

    def test_with_whole_matching_is_case_insensitive(self) -> None:
        self.assertIs(
            evaluate_expression("gpl-2.0-only with CLASSPATH-EXCEPTION-2.0", POLICY),
            Decision.ALLOW,
        )

    def test_malformed_expression_raises_from_evaluate(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "MIT"),
                Component("b", "Apache-2.0 OR GPL-2.0-only"),
                Component("c", "GPL-2.0-only WITH Classpath-exception-2.0"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())
        self.assertEqual([r.decision for r in report.results], [Decision.ALLOW] * 3)

    def test_denied_component_fails_gate_with_reason(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("bad", "AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([r.name for r in report.failures], ["bad"])
        self.assertIs(report.failures[0].decision, Decision.DENY)
        self.assertEqual(report.failures[0].reason, "denied by policy")

    def test_review_component_fails_gate_with_reason(self) -> None:
        report = evaluate_inventory([Component("lg", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertIs(report.results[0].decision, Decision.REVIEW)
        self.assertEqual(report.results[0].reason, "copyleft review required")

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [Component("nolic", None), Component("ok", "MIT"), Component("blank", "  ")],
            POLICY,
        )
        self.assertEqual([r.decision for r in report.results], [Decision.DENY, Decision.ALLOW, Decision.DENY])
        self.assertEqual(report.results[0].reason, "missing license")
        self.assertFalse(report.passed)

    def test_malformed_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [Component("broken", "MIT AND"), Component("ok", "MIT")],
            POLICY,
        )
        self.assertIs(report.results[0].decision, Decision.DENY)
        self.assertTrue(report.results[0].reason.startswith("malformed license"))
        self.assertIs(report.results[1].decision, Decision.ALLOW)

    def test_unknown_operator_component_denied_with_reason(self) -> None:
        report = evaluate_inventory([Component("x", "MIT XOR Apache-2.0")], POLICY)
        self.assertIs(report.results[0].decision, Decision.DENY)
        self.assertIn("unsupported operator", report.results[0].reason)

    def test_mapping_inputs_accepted(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MIT"}, {"name": "b"}], POLICY)
        self.assertEqual([r.decision for r in report.results], [Decision.ALLOW, Decision.DENY])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_unsupported_component_type_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([42], POLICY)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
