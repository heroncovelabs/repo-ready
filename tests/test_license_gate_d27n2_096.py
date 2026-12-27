import unittest

from repo_ready.license_gate_d27n2_096 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    OrNode,
    evaluate_expression,
    evaluate_inventory,
    evaluate_license_expression,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["GPL-2.0-only", "AGPL-3.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


def verdict(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_license_expression(expression, policy)[0]


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode(LicenseNode("MIT"), AndNode(LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_spdx_expression("(MIT OR Apache-2.0) AND ((BSD-3-Clause))")
        self.assertEqual(
            tree,
            AndNode(
                OrNode(LicenseNode("MIT"), LicenseNode("Apache-2.0")),
                LicenseNode("BSD-3-Clause"),
            ),
        )

    def test_with_attaches_exception_to_single_id(self) -> None:
        tree = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            OrNode(LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"), LicenseNode("MIT")),
        )

    def test_with_exception_is_kept_as_written(self) -> None:
        self.assertEqual(
            parse_spdx_expression("Apache-2.0 WITH LLVM-exception"),
            LicenseNode("Apache-2.0", "LLVM-exception"),
        )

    def test_plus_suffix_is_part_of_the_id(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), LicenseNode("GPL-2.0+"))

    def test_and_chains_are_left_associative(self) -> None:
        tree = parse_spdx_expression("MIT AND Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode(AndNode(LicenseNode("MIT"), LicenseNode("Apache-2.0")), LicenseNode("BSD-3-Clause")),
        )


class EvaluationTests(unittest.TestCase):
    def test_or_takes_best_operand(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR MIT"), ALLOW)

    def test_mixed_denied_and_unknown_or_is_denied(self) -> None:
        # Each half is judged on its own: denied OR unknown is denied, not allowed.
        self.assertEqual(verdict("AGPL-3.0-only OR WTFPL"), DENY)

    def test_and_takes_worst_operand(self) -> None:
        self.assertEqual(verdict("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(verdict("MIT AND GPL-2.0-only"), DENY)

    def test_nested_precedence_is_evaluated_correctly(self) -> None:
        # MIT AND LGPL is review; OR Apache-2.0 takes the best -> allow.
        self.assertEqual(verdict("MIT AND LGPL-2.1-only OR Apache-2.0"), ALLOW)
        # Parentheses change the grouping: (MIT OR Apache) is allow, AND review -> review.
        self.assertEqual(verdict("(MIT OR Apache-2.0) AND LGPL-2.1-only"), REVIEW)

    def test_whole_with_expression_overrides_denied_base(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(verdict("GPL-2.0-only"), DENY)

    def test_with_exception_not_listed_falls_back_to_base_id(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only WITH GCC-exception-3.1"), DENY)
        self.assertEqual(verdict("MIT WITH LLVM-exception"), ALLOW)

    def test_whole_with_key_denied_overrides_allowed_base(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT WITH Bad-exception"])
        self.assertEqual(verdict("MIT WITH Bad-exception", policy), DENY)
        self.assertEqual(verdict("MIT", policy), ALLOW)

    def test_denylist_wins_over_allowlist_and_review(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"], review=["MIT"])
        self.assertEqual(verdict("MIT", policy), DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed=["MPL-2.0"], review=["MPL-2.0"])
        self.assertEqual(verdict("MPL-2.0", policy), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(verdict("WTFPL"), DENY)

    def test_ids_match_regardless_of_case(self) -> None:
        self.assertEqual(verdict("mit"), ALLOW)
        self.assertEqual(verdict("lgpl-2.1-ONLY"), REVIEW)
        self.assertEqual(verdict("gpl-2.0-only WITH CLASSPATH-EXCEPTION-2.0"), ALLOW)

    def test_evaluate_expression_takes_parsed_tree(self) -> None:
        self.assertEqual(evaluate_expression(parse_spdx_expression("MIT OR WTFPL"), POLICY), ALLOW)

    def test_reasons_name_the_deciding_license(self) -> None:
        _, reasons = evaluate_license_expression("AGPL-3.0-only OR WTFPL", POLICY)
        self.assertIn("AGPL-3.0-only: denied by policy", reasons)
        self.assertIn("WTFPL: not on any policy list", reasons)


class PolicyInventoryTests(unittest.TestCase):
    def test_policy_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1.0", "license": "MIT"},
             {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[0].version, "1.0")

    def test_policy_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["b"])
        self.assertEqual(report.denied[0].decision, DENY)

    def test_policy_fails_on_review_component(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.review], ["a"])
        self.assertEqual(report.decisions[0].decision, REVIEW)

    def test_missing_license_is_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "blank", "license": "  "}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], [DENY, DENY, ALLOW])
        self.assertEqual(report.decisions[0].reasons, ("missing license",))

    def test_non_string_license_is_denied_with_reason(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": ["MIT"]}, {"name": "ok", "license": "MIT"}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed license", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_malformed_license_is_denied_and_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT OR ("}, {"name": "good", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed license expression", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


class SyntaxErrorTests(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_spdx_expression(text)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unclosed_parenthesis(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")

    def test_unopened_parenthesis(self) -> None:
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_empty_parentheses(self) -> None:
        self.assertSyntaxError("()")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR")

    def test_double_operator(self) -> None:
        self.assertSyntaxError("MIT AND OR Apache-2.0")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")

    def test_with_on_parenthesised_group(self) -> None:
        self.assertSyntaxError("(MIT) WITH LLVM-exception")

    def test_chained_with(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH Classpath-exception-2.0 WITH LLVM-exception")

    def test_unknown_operator_fails_closed(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_spdx_expression("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_not_accepted(self) -> None:
        self.assertSyntaxError("MIT and Apache-2.0")

    def test_illegal_character(self) -> None:
        self.assertSyntaxError("MIT/Apache-2.0")
        self.assertSyntaxError("MIT, Apache-2.0")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_is_rejected(self) -> None:
        self.assertSyntaxError("(" * 200 + "MIT" + ")" * 200)


if __name__ == "__main__":
    unittest.main()
