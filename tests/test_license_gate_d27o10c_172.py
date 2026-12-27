import unittest

from repo_ready.license_gate_d27o10c_172 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseId,
    LicensePolicy,
    OrNode,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def verdict(expr: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expr, policy)[0]


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertEqual(
            node,
            OrNode(
                LicenseId("MIT"),
                AndNode(LicenseId("Apache-2.0"), LicenseId("WTFPL")),
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (WTFPL OR ISC)")
        self.assertIsInstance(node, AndNode)
        self.assertEqual(node.left, OrNode(LicenseId("MIT"), LicenseId("Apache-2.0")))
        self.assertEqual(node.right, OrNode(LicenseId("WTFPL"), LicenseId("ISC")))

    def test_with_exception_parses_as_single_leaf(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode(
                WithException(LicenseId("GPL-2.0-only"), "Classpath-exception-2.0"),
                LicenseId("MIT"),
            ),
        )

    def test_or_later_suffix_is_kept(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseId("GPL-2.0+"))


class EvaluationTests(unittest.TestCase):
    def test_nested_and_or_precedence_decides_verdict(self) -> None:
        # AND binds tighter: MIT OR (Apache AND AGPL) -> MIT allowed wins.
        self.assertEqual(verdict("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        # (MIT OR Apache) AND AGPL -> AGPL denied drags it down.
        self.assertEqual(verdict("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR WTFPL"), ALLOW)
        self.assertEqual(verdict("AGPL-3.0-only AND WTFPL"), DENY)
        self.assertEqual(verdict("LGPL-2.1-only AND MIT"), REVIEW)
        self.assertEqual(verdict("LGPL-2.1-only OR AGPL-3.0-only"), REVIEW)

    def test_unknown_license_is_denied_not_treated_as_safe(self) -> None:
        self.assertEqual(verdict("Totally-Unknown-1.0"), DENY)
        self.assertEqual(verdict("Totally-Unknown-1.0 AND MIT"), DENY)
        self.assertEqual(verdict("Totally-Unknown-1.0 OR MIT"), ALLOW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"X"}, denied={"X"}, review={"X"})
        self.assertEqual(verdict("X", policy), DENY)

    def test_with_exception_whole_allowed_although_base_denied(self) -> None:
        self.assertEqual(
            verdict("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW
        )
        self.assertEqual(verdict("GPL-2.0-only"), DENY)
        self.assertEqual(verdict("GPL-2.0-only WITH Other-exception"), DENY)

    def test_with_exception_falls_back_to_license_alone(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, review={"GPL-2.0-only"})
        self.assertEqual(verdict("GPL-2.0-only WITH Some-exception", policy), REVIEW)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(verdict("mit"), ALLOW)
        self.assertEqual(verdict("agpl-3.0-ONLY OR wtfpl"), ALLOW)
        self.assertEqual(
            verdict("gpl-2.0-only WITH classpath-EXCEPTION-2.0"), ALLOW
        )

    def test_reason_names_decisive_leaf(self) -> None:
        verdict_value, reason = evaluate_expression("AGPL-3.0-only", POLICY)
        self.assertEqual(verdict_value, DENY)
        self.assertIn("AGPL-3.0-only", reason)
        self.assertIn("denied", reason)


class InventoryPolicyTests(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "WTFPL"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_denied_component_fails_with_reason(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "bad", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["bad"])
        self.assertEqual(report.failures[0].decision, DENY)
        self.assertTrue(report.failures[0].reason)

    def test_review_component_is_not_a_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertFalse(report.passed)

    def test_missing_malformed_and_nonstring_licenses_denied_others_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "empty", "license": "  "},
                {"name": "typed", "license": 42},
                {"name": "broken", "license": "MIT AND (Apache-2.0"},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        for name in ("no-license", "empty", "typed", "broken"):
            self.assertEqual(decisions[name].decision, DENY, name)
            self.assertTrue(decisions[name].reason, name)
        self.assertIn("malformed", decisions["broken"].reason)
        self.assertEqual(decisions["good"].decision, ALLOW)


class SyntaxErrorTests(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("   ")

    def test_dangling_operator_rejected(self) -> None:
        for expr in ("MIT AND", "OR MIT", "MIT OR"):
            with self.subTest(expr=expr), self.assertRaises(SpdxSyntaxError):
                parse_expression(expr)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for expr in ("(MIT", "MIT)", "((MIT OR ISC)"):
            with self.subTest(expr=expr), self.assertRaises(SpdxSyntaxError):
                parse_expression(expr)

    def test_with_requires_exception_id(self) -> None:
        for expr in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(expr=expr), self.assertRaises(SpdxSyntaxError):
                parse_expression(expr)

    def test_with_on_parenthesised_group_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_expression("MIT XOR Apache-2.0")
        self.assertTrue(issubclass(SpdxUnknownOperatorError, SpdxSyntaxError))

    def test_lowercase_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT and Apache-2.0")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT; ISC")

    def test_non_string_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_rejected(self) -> None:
        expr = "(" * 200 + "MIT" + ")" * 200
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(expr)

    def test_evaluate_propagates_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT OR", POLICY)


if __name__ == "__main__":
    unittest.main()
