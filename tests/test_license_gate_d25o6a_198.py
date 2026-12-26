import unittest

from repo_ready.license_gate_d25o6a_198 import (
    ALLOW,
    COPYLEFT_REVIEW,
    DENY,
    BinaryExpression,
    ComponentDecision,
    LicenseExpression,
    SpdxSyntaxError,
    WithExpression,
    evaluatePolicy,
    gateFailures,
    parseExpression,
)

POLICY = {
    "allow": ["MIT", "Apache-2.0", "BSD-3-Clause"],
    "deny": ["AGPL-3.0-only"],
    "copyleft_review": ["GPL-2.0-only", "LGPL-3.0-only"],
}


class TestParsePrecedence(unittest.TestCase):
    def test_single_id(self) -> None:
        self.assertEqual(parseExpression("MIT"), LicenseExpression("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parseExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            BinaryExpression(
                "OR",
                LicenseExpression("MIT"),
                BinaryExpression("AND", LicenseExpression("Apache-2.0"), LicenseExpression("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parseExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            BinaryExpression(
                "AND",
                BinaryExpression("OR", LicenseExpression("MIT"), LicenseExpression("Apache-2.0")),
                LicenseExpression("BSD-3-Clause"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parseExpression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
        inner = BinaryExpression(
            "AND", LicenseExpression("ISC"), LicenseExpression("Zlib")
        )
        self.assertEqual(
            tree,
            BinaryExpression(
                "AND",
                LicenseExpression("MIT"),
                BinaryExpression("OR", LicenseExpression("BSD-3-Clause"), inner),
            ),
        )

    def test_and_is_left_associative(self) -> None:
        tree = parseExpression("A AND B AND C")
        self.assertEqual(
            tree,
            BinaryExpression(
                "AND",
                BinaryExpression("AND", LicenseExpression("A"), LicenseExpression("B")),
                LicenseExpression("C"),
            ),
        )

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parseExpression("  MIT  "), LicenseExpression("MIT"))

    def test_or_or_form_plus_suffix_is_kept(self) -> None:
        self.assertEqual(parseExpression("GPL-2.0+"), LicenseExpression("GPL-2.0+"))


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        self.assertEqual(
            parseExpression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithExpression("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_inside_and(self) -> None:
        tree = parseExpression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            tree,
            BinaryExpression(
                "AND",
                WithExpression("Apache-2.0", "LLVM-exception"),
                LicenseExpression("MIT"),
            ),
        )

    def test_with_inside_parentheses_under_or(self) -> None:
        tree = parseExpression("MIT OR (GPL-2.0-only WITH Classpath-exception-2.0)")
        self.assertEqual(
            tree,
            BinaryExpression(
                "OR",
                LicenseExpression("MIT"),
                WithExpression("GPL-2.0-only", "Classpath-exception-2.0"),
            ),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(value)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "(MIT AND (ISC)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT and ISC", "MIT NOT ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_with_without_exception_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("GPL-2.0-only WITH")
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("GPL-2.0-only WITH AND MIT")

    def test_with_on_expression_group_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("(MIT OR ISC) WITH LLVM-exception")

    def test_illegal_character_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT; ISC")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluatePolicy(unittest.TestCase):
    def test_allowed_component(self) -> None:
        decisions = evaluatePolicy([{"name": "requests", "license": "Apache-2.0"}], POLICY)
        self.assertEqual(
            decisions,
            [ComponentDecision("requests", "Apache-2.0", ALLOW, "Apache-2.0 is allowed")],
        )

    def test_unlisted_license_is_denied(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "ISC"}], POLICY)
        self.assertEqual(decisions[0].status, DENY)
        self.assertEqual(decisions[0].reason, "ISC is not in the allowlist")

    def test_denylisted_license_is_denied(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "AGPL-3.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, DENY)

    def test_copyleft_review(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, COPYLEFT_REVIEW)

    def test_and_needs_every_side_allowed(self) -> None:
        decisions = evaluatePolicy(
            [
                {"name": "ok", "license": "MIT AND BSD-3-Clause"},
                {"name": "bad", "license": "MIT AND ISC"},
            ],
            POLICY,
        )
        self.assertEqual(decisions[0].status, ALLOW)
        self.assertEqual(decisions[1].status, DENY)
        self.assertEqual(decisions[1].reason, "ISC is not in the allowlist")

    def test_and_with_review_side_needs_review(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "MIT AND GPL-2.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, COPYLEFT_REVIEW)
        self.assertEqual(decisions[0].reason, "GPL-2.0-only needs copyleft review")

    def test_and_with_denied_side_is_denied_even_with_review(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "GPL-2.0-only AND AGPL-3.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, DENY)
        self.assertEqual(decisions[0].reason, "AGPL-3.0-only is denied")

    def test_or_allows_when_one_side_allowed(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "GPL-2.0-only OR MIT"}], POLICY)
        self.assertEqual(decisions[0].status, ALLOW)
        self.assertEqual(decisions[0].reason, "MIT is allowed")

    def test_or_with_only_review_side_needs_review(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "GPL-2.0-only OR AGPL-3.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, COPYLEFT_REVIEW)

    def test_or_of_denied_sides_is_denied(self) -> None:
        decisions = evaluatePolicy([{"name": "x", "license": "ISC OR AGPL-3.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        # AND binds tighter: MIT OR (ISC AND MIT) -> allowed via MIT.
        allowed = evaluatePolicy([{"name": "a", "license": "MIT OR ISC AND MIT"}], POLICY)
        self.assertEqual(allowed[0].status, ALLOW)
        # (MIT OR ISC) AND ISC -> ISC is denied, so denied.
        denied = evaluatePolicy([{"name": "b", "license": "(MIT OR ISC) AND ISC"}], POLICY)
        self.assertEqual(denied[0].status, DENY)

    def test_with_exception_judged_by_license_id(self) -> None:
        decisions = evaluatePolicy(
            [{"name": "x", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}], POLICY
        )
        self.assertEqual(decisions[0].status, COPYLEFT_REVIEW)
        self.assertEqual(decisions[0].license, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_decisions_keep_input_order(self) -> None:
        components = [
            {"name": "c", "license": "ISC"},
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "GPL-2.0-only"},
        ]
        decisions = evaluatePolicy(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["c", "a", "b"])
        self.assertEqual([d.status for d in decisions], [DENY, ALLOW, COPYLEFT_REVIEW])

    def test_empty_inventory_and_empty_policy(self) -> None:
        self.assertEqual(evaluatePolicy([], POLICY), [])
        self.assertEqual(evaluatePolicy([{"name": "x", "license": "MIT"}], {})[0].status, DENY)

    def test_gate_failures_lists_non_allowed(self) -> None:
        decisions = evaluatePolicy(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "ISC"}], POLICY
        )
        self.assertEqual([d.name for d in gateFailures(decisions)], ["b"])

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("x", "MIT", ALLOW, "MIT is allowed")
        self.assertEqual(
            decision.to_dict(),
            {"name": "x", "license": "MIT", "status": ALLOW, "reason": "MIT is allowed"},
        )


class TestPolicyAndInputErrors(unittest.TestCase):
    def test_components_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluatePolicy({"name": "x", "license": "MIT"}, POLICY)

    def test_component_must_be_mapping_with_name_and_license(self) -> None:
        bad = [
            "MIT",
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "x"},
            {"name": "x", "license": "  "},
        ]
        for component in bad:
            with self.subTest(component=component):
                with self.assertRaises(SpdxSyntaxError):
                    evaluatePolicy([component], POLICY)

    def test_malformed_component_expression_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([{"name": "x", "license": "MIT AND"}], POLICY)

    def test_policy_must_be_mapping(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([], ["MIT"])

    def test_policy_unknown_key_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([], {"allow": ["MIT"], "block": ["ISC"]})

    def test_policy_value_must_be_list_of_ids(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([], {"allow": "MIT"})
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([], {"allow": ["MIT", ""]})

    def test_license_in_two_policy_lists_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluatePolicy([], {"allow": ["MIT"], "deny": ["MIT"]})


if __name__ == "__main__":
    unittest.main()
