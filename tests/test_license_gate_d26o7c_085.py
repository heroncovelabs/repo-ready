import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d26o7c_085 import (
    ALLOW,
    DENY,
    INVALID,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    LicensePolicy,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluate_inventory,
    license_ids,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only"}),
    denied=frozenset({"SSPL-1.0"}),
)


def _lic(name):
    return LicenseNode(name)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), _lic("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode((_lic("MIT"), AndNode((_lic("Apache-2.0"), _lic("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode((OrNode((_lic("MIT"), _lic("Apache-2.0"))), _lic("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("MIT AND ((Apache-2.0 OR BSD-3-Clause) AND GPL-2.0-only)")
        inner = AndNode((OrNode((_lic("Apache-2.0"), _lic("BSD-3-Clause"))), _lic("GPL-2.0-only")))
        self.assertEqual(node, AndNode((_lic("MIT"), inner)))

    def test_redundant_parentheses_are_transparent(self) -> None:
        self.assertEqual(parse_expression("((MIT))"), _lic("MIT"))

    def test_same_operator_chain_is_flat(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND BSD-3-Clause AND ISC"),
            AndNode((_lic("MIT"), _lic("BSD-3-Clause"), _lic("ISC"))),
        )


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithNode("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_inside_and(self) -> None:
        node = parse_expression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(node, AndNode((WithNode("Apache-2.0", "LLVM-exception"), _lic("MIT"))))

    def test_with_inside_parentheses_under_or(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH Bison-exception-2.2) OR MIT")
        self.assertEqual(node, OrNode((WithNode("GPL-2.0-only", "Bison-exception-2.2"), _lic("MIT"))))

    def test_license_ids_skip_exceptions(self) -> None:
        node = parse_expression("MIT OR (Apache-2.0 AND GPL-2.0-only WITH Classpath-exception-2.0)")
        self.assertEqual(license_ids(node), ["MIT", "Apache-2.0", "GPL-2.0-only"])


class TestParseSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_input(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_input(self) -> None:
        for value in (None, 7, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "MIT OR", "AND MIT", "OR MIT", "MIT OR OR Apache-2.0", "MIT AND OR BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT)", "()", "MIT AND ()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_lowercase_operator_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operators_are_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT || Apache-2.0", "MIT & Apache-2.0", "MIT AND Apache-2.0 NOT BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_needs_exception(self) -> None:
        for text in ("MIT WITH", "MIT WITH AND", "MIT WITH (LLVM-exception)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_invalid_characters_in_id(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT+bad/id")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestPolicyDecisions(unittest.TestCase):
    def _status(self, expression, policy=POLICY):
        decisions = evaluate_inventory([{"name": "pkg", "license": expression}], policy)
        return decisions[0].status

    def test_allowed_license_passes(self) -> None:
        self.assertEqual(self._status("MIT"), ALLOW)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only"), REVIEW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(self._status("SSPL-1.0"), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self._status("Unknown-1.0"), DENY)

    def test_or_passes_when_one_side_allowed(self) -> None:
        self.assertEqual(self._status("MIT OR SSPL-1.0"), ALLOW)
        self.assertEqual(self._status("GPL-2.0-only OR MIT"), ALLOW)

    def test_and_fails_when_one_side_denied(self) -> None:
        self.assertEqual(self._status("MIT AND SSPL-1.0"), DENY)

    def test_and_with_copyleft_needs_review(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only AND MIT"), REVIEW)

    def test_or_prefers_review_over_deny(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only OR Unknown-1.0"), REVIEW)

    def test_and_binds_tighter_than_or_in_evaluation(self) -> None:
        # Parsed as MIT OR (SSPL-1.0 AND Unknown-1.0): allowed through MIT.
        self.assertEqual(self._status("MIT OR SSPL-1.0 AND Unknown-1.0"), ALLOW)

    def test_with_exception_uses_license_id(self) -> None:
        self.assertEqual(self._status("MIT WITH LLVM-exception"), ALLOW)
        self.assertEqual(self._status("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        self.assertEqual(self._status("SSPL-1.0 WITH Some-exception"), DENY)

    def test_copyleft_set_is_configurable(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), copyleft=frozenset())
        self.assertEqual(self._status("MIT", policy), ALLOW)

    def test_denied_overrides_allowed(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))
        self.assertEqual(self._status("MIT", policy), DENY)

    def test_reason_matches_status(self) -> None:
        decisions = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "SSPL-1.0"}], POLICY
        )
        self.assertEqual(decisions[0].reason, "satisfies the allowlist")
        self.assertEqual(decisions[1].reason, "rejected by license policy")


class TestEvaluateInventory(unittest.TestCase):
    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY), [])

    def test_decisions_keep_input_order_and_fields(self) -> None:
        decisions = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "readline", "license": "GPL-2.0-only"},
                {"name": "vendor", "license": "SSPL-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(
            decisions,
            [
                ComponentDecision("requests", "Apache-2.0", ALLOW, "satisfies the allowlist"),
                ComponentDecision("readline", "GPL-2.0-only", REVIEW, "requires copyleft review"),
                ComponentDecision("vendor", "SSPL-1.0", DENY, "rejected by license policy"),
            ],
        )

    def test_syntax_error_is_invalid_not_raised(self) -> None:
        decisions = evaluate_inventory([{"name": "bad", "license": "MIT AND"}], POLICY)
        self.assertEqual(decisions[0].status, INVALID)
        self.assertEqual(decisions[0].name, "bad")
        self.assertEqual(decisions[0].expression, "MIT AND")

    def test_malformed_records_are_invalid(self) -> None:
        decisions = evaluate_inventory(
            ["MIT", {"license": "MIT"}, {"name": " ", "license": "MIT"}, {"name": "x", "license": None}],
            POLICY,
        )
        self.assertEqual([d.status for d in decisions], [INVALID] * 4)
        self.assertEqual(decisions[0].name, "components[0]")
        self.assertEqual(decisions[1].name, "components[1]")
        self.assertEqual(decisions[3].name, "x")
        self.assertEqual(decisions[3].reason, "license must be a string")

    def test_tuple_input_is_accepted(self) -> None:
        decisions = evaluate_inventory(({"name": "a", "license": "MIT"},), POLICY)
        self.assertEqual(decisions[0].status, ALLOW)

    def test_non_sequence_inventory_raises(self) -> None:
        for value in ("MIT", {"name": "a"}, None):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    evaluate_inventory(value, POLICY)

    def test_non_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([], {"allowed": ["MIT"]})

    def test_decision_to_dict_and_frozen(self) -> None:
        decision = ComponentDecision("a", "MIT", ALLOW, "satisfies the allowlist")
        self.assertEqual(
            decision.to_dict(),
            {"name": "a", "expression": "MIT", "status": ALLOW, "reason": "satisfies the allowlist"},
        )
        with self.assertRaises(FrozenInstanceError):
            decision.status = DENY  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
