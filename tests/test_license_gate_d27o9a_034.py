import unittest

from repo_ready.license_gate_d27o9a_034 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluate_gate,
    expression_verdict,
    parse_expression,
)

POLICY = {
    "allow": ["MIT", "Apache-2.0", "BSD-3-Clause"],
    "deny": ["GPL-3.0-only"],
    "copyleft": ["GPL-2.0-only"],
}


def _lic(name):
    return LicenseNode(name)


class TestParseStructure(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), _lic("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # MIT AND Apache-2.0 OR GPL-2.0-only == (MIT AND Apache-2.0) OR GPL-2.0-only
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR GPL-2.0-only"),
            OrNode((AndNode((_lic("MIT"), _lic("Apache-2.0"))), _lic("GPL-2.0-only"))),
        )

    def test_or_on_the_right_of_and_precedence(self) -> None:
        # MIT OR Apache-2.0 AND GPL-2.0-only == MIT OR (Apache-2.0 AND GPL-2.0-only)
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            OrNode((_lic("MIT"), AndNode((_lic("Apache-2.0"), _lic("GPL-2.0-only"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only"),
            AndNode((OrNode((_lic("MIT"), _lic("Apache-2.0"))), _lic("GPL-2.0-only"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ((Apache-2.0 AND BSD-3-Clause) OR ISC)"),
            OrNode(
                (
                    _lic("MIT"),
                    OrNode((AndNode((_lic("Apache-2.0"), _lic("BSD-3-Clause"))), _lic("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithNode(_lic("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            AndNode((WithNode(_lic("GPL-2.0-only"), "Classpath-exception-2.0"), _lic("MIT"))),
        )

    def test_with_inside_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("(Apache-2.0 WITH LLVM-exception) OR MIT"),
            OrNode((WithNode(_lic("Apache-2.0"), "LLVM-exception"), _lic("MIT"))),
        )

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(
            parse_expression("  (  MIT   OR\tApache-2.0 ) "),
            OrNode((_lic("MIT"), _lic("Apache-2.0"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_bad_inputs_raise(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "AND MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH Classpath-exception-2.0 WITH LLVM-exception",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT Apache-2.0",
            "OR",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_raises(self) -> None:
        for value in (None, 5, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestExpressionVerdict(unittest.TestCase):
    def test_allowed_leaf(self) -> None:
        self.assertEqual(expression_verdict("MIT", POLICY), ALLOW)

    def test_denied_leaf(self) -> None:
        self.assertEqual(expression_verdict("GPL-3.0-only", POLICY), DENY)

    def test_copyleft_leaf_needs_review(self) -> None:
        self.assertEqual(expression_verdict("GPL-2.0-only", POLICY), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(expression_verdict("WTFPL", POLICY), DENY)

    def test_or_passes_with_one_allowed_branch(self) -> None:
        self.assertEqual(expression_verdict("MIT OR GPL-3.0-only", POLICY), ALLOW)

    def test_and_fails_with_one_denied_branch(self) -> None:
        self.assertEqual(expression_verdict("MIT AND GPL-3.0-only", POLICY), DENY)

    def test_and_takes_worst_verdict(self) -> None:
        self.assertEqual(expression_verdict("GPL-2.0-only AND MIT", POLICY), REVIEW)

    def test_or_takes_best_verdict(self) -> None:
        self.assertEqual(expression_verdict("GPL-2.0-only OR WTFPL", POLICY), REVIEW)

    def test_nested_precedence_verdict(self) -> None:
        # MIT OR (GPL-3.0-only AND MIT): the OR branch MIT is allowed.
        self.assertEqual(expression_verdict("MIT OR GPL-3.0-only AND MIT", POLICY), ALLOW)
        # (MIT OR WTFPL) AND GPL-3.0-only: the AND fails on GPL-3.0-only.
        self.assertEqual(expression_verdict("(MIT OR WTFPL) AND GPL-3.0-only", POLICY), DENY)

    def test_with_exception_uses_license_id(self) -> None:
        self.assertEqual(expression_verdict("MIT WITH Some-exception", POLICY), ALLOW)
        self.assertEqual(expression_verdict("GPL-3.0-only WITH Classpath-exception-2.0", POLICY), DENY)

    def test_empty_policy_denies_everything(self) -> None:
        self.assertEqual(expression_verdict("MIT", {}), DENY)

    def test_syntax_error_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            expression_verdict("MIT AND", POLICY)


class TestEvaluateGate(unittest.TestCase):
    def test_one_decision_per_component_in_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "GPL-3.0-only"},
            {"name": "gamma", "license": "GPL-2.0-only"},
        ]
        decisions = evaluate_gate(components, POLICY)
        self.assertEqual(
            decisions,
            [
                ComponentDecision("alpha", "MIT", ALLOW, "license expression is satisfied by the allowlist"),
                ComponentDecision(
                    "beta",
                    "GPL-3.0-only",
                    DENY,
                    "license expression cannot be satisfied without a denied or unlisted license",
                ),
                ComponentDecision(
                    "gamma", "GPL-2.0-only", REVIEW, "license expression needs copyleft review"
                ),
            ],
        )

    def test_malformed_expression_is_denied_not_raised(self) -> None:
        decisions = evaluate_gate([{"name": "bad", "license": "MIT AND"}], POLICY)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].verdict, DENY)
        self.assertEqual(decisions[0].name, "bad")
        self.assertTrue(decisions[0].reason.startswith("malformed license: "))

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluate_gate([], POLICY), [])

    def test_tuple_inventory_is_accepted(self) -> None:
        decisions = evaluate_gate(({"name": "a", "license": "MIT"},), POLICY)
        self.assertEqual([decision.verdict for decision in decisions], [ALLOW])

    def test_names_and_expressions_are_stripped(self) -> None:
        decisions = evaluate_gate([{"name": " a ", "license": " MIT "}], POLICY)
        self.assertEqual((decisions[0].name, decisions[0].license), ("a", "MIT"))

    def test_to_dict(self) -> None:
        decision = ComponentDecision("a", "MIT", ALLOW, "r")
        self.assertEqual(
            decision.to_dict(), {"name": "a", "license": "MIT", "verdict": ALLOW, "reason": "r"}
        )

    def test_inventory_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_gate({"name": "a", "license": "MIT"}, POLICY)

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_gate(["MIT"], POLICY)

    def test_component_name_and_license_must_be_non_empty(self) -> None:
        bad = [
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "  ", "license": "MIT"},
            {"name": 3, "license": "MIT"},
            {"name": "a"},
            {"name": "a", "license": ""},
            {"name": "a", "license": None},
        ]
        for component in bad:
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    evaluate_gate([component], POLICY)

    def test_policy_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_gate([], ["MIT"])

    def test_unknown_policy_key_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_gate([], {"allow": ["MIT"], "permit": ["MIT"]})

    def test_policy_lists_must_be_lists(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_gate([], {"allow": "MIT"})

    def test_policy_entries_must_be_non_empty_strings(self) -> None:
        for policy in ({"allow": [""]}, {"deny": [" "]}, {"copyleft": [7]}):
            with self.subTest(policy=policy):
                with self.assertRaises(ValueError):
                    evaluate_gate([], policy)


if __name__ == "__main__":
    unittest.main()
