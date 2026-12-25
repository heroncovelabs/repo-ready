import unittest

from repo_ready.license_gate_d25o3_073 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseNode,
    OrNode,
    SpdxSyntaxError,
    evaluateExpression,
    evaluatePolicy,
    parseSpdxExpression,
)

ALLOWLIST = ["MIT", "Apache-2.0", "BSD-3-Clause"]


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), LicenseNode("MIT"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(
            parseSpdxExpression("GPL-2.0-only+"),
            LicenseNode("GPL-2.0-only", or_later=True),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        node = parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(
                (
                    LicenseNode("MIT"),
                    AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parseSpdxExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode(
                (
                    OrNode((LicenseNode("MIT"), LicenseNode("Apache-2.0"))),
                    LicenseNode("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parseSpdxExpression("((MIT))")
        self.assertEqual(node, LicenseNode("MIT"))

    def test_with_exception_binds_to_its_license(self) -> None:
        node = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrNode(
                (
                    LicenseNode("GPL-2.0-only", exception="Classpath-exception-2.0"),
                    LicenseNode("MIT"),
                )
            ),
        )

    def test_to_dict_shape(self) -> None:
        node = parseSpdxExpression("MIT AND ISC")
        self.assertEqual(
            node.to_dict(),
            {
                "type": "AND",
                "operands": [
                    {"type": "license", "license_id": "MIT", "or_later": False, "exception": None},
                    {"type": "license", "license_id": "ISC", "or_later": False, "exception": None},
                ],
            },
        )

    def test_non_string_is_type_error(self) -> None:
        for value in (None, 1, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parseSpdxExpression(value)


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND MIT", "MIT AND OR ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT and ISC", "MIT || ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_unknown_license_id_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT OR Not-A-License")

    def test_unknown_exception_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT WITH Made-Up-exception")

    def test_with_requires_exception(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT WITH")

    def test_invalid_characters_are_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT;ISC")

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_allowed_license(self) -> None:
        self.assertEqual(evaluateExpression("MIT", ALLOWLIST), ALLOW)

    def test_or_takes_most_favourable_operand(self) -> None:
        self.assertEqual(evaluateExpression("GPL-3.0-only OR MIT", ALLOWLIST), ALLOW)

    def test_and_takes_least_favourable_operand(self) -> None:
        self.assertEqual(evaluateExpression("MIT AND GPL-3.0-only", ALLOWLIST), REVIEW)

    def test_and_with_denied_operand_is_denied(self) -> None:
        self.assertEqual(evaluateExpression("MIT AND ISC", ALLOWLIST), DENY)

    def test_precedence_or_of_and_group(self) -> None:
        # MIT OR (Apache-2.0 AND ISC): the AND group is denied, MIT wins.
        self.assertEqual(evaluateExpression("MIT OR Apache-2.0 AND ISC", ALLOWLIST), ALLOW)

    def test_parentheses_change_result(self) -> None:
        # (MIT OR Apache-2.0) AND ISC: ISC is not allowed, so the whole is denied.
        self.assertEqual(evaluateExpression("(MIT OR Apache-2.0) AND ISC", ALLOWLIST), DENY)

    def test_nested_and_inside_or_inside_and(self) -> None:
        expression = "(GPL-2.0-only AND MIT) OR (ISC AND MIT)"
        self.assertEqual(evaluateExpression(expression, ALLOWLIST), REVIEW)

    def test_with_exception_does_not_change_decision(self) -> None:
        self.assertEqual(
            evaluateExpression("GPL-2.0-only WITH Classpath-exception-2.0", ALLOWLIST, copyleft=[]),
            DENY,
        )
        self.assertEqual(
            evaluateExpression("MIT WITH LLVM-exception", ALLOWLIST),
            ALLOW,
        )

    def test_denylist_beats_allowlist(self) -> None:
        self.assertEqual(evaluateExpression("MIT", ALLOWLIST, denylist=["MIT"]), DENY)

    def test_copyleft_requires_review(self) -> None:
        self.assertEqual(evaluateExpression("MPL-2.0", ALLOWLIST), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluateExpression("ISC", ALLOWLIST), DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluateExpression("MIT AND", ALLOWLIST)

    def test_bad_policy_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", "MIT")
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", ALLOWLIST, denylist=[""])
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", [1])


class TestPolicy(unittest.TestCase):
    def _component(self, name: str, license_text: str) -> dict:
        return {"name": name, "license": license_text}

    def test_all_allowed_passes(self) -> None:
        result = evaluatePolicy(
            [self._component("a", "MIT"), self._component("b", "Apache-2.0 OR MIT")],
            ALLOWLIST,
        )
        self.assertTrue(result.passed)
        self.assertEqual([item.decision for item in result.decisions], [ALLOW, ALLOW])

    def test_empty_inventory_passes(self) -> None:
        result = evaluatePolicy([], ALLOWLIST)
        self.assertTrue(result.passed)
        self.assertEqual(result.decisions, ())

    def test_denied_component_fails(self) -> None:
        result = evaluatePolicy([self._component("bad", "ISC")], ALLOWLIST)
        self.assertFalse(result.passed)
        decision = result.decisions[0]
        self.assertEqual(decision.name, "bad")
        self.assertEqual(decision.license, "ISC")
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(
            decision.reason, "license is denied by policy or not on the allowlist"
        )

    def test_copyleft_component_needs_review_and_fails(self) -> None:
        result = evaluatePolicy([self._component("lib", "GPL-3.0-only")], ALLOWLIST)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)
        self.assertEqual(result.decisions[0].reason, "copyleft license requires review")

    def test_denylist_component_is_denied(self) -> None:
        result = evaluatePolicy([self._component("x", "MIT")], ALLOWLIST, denylist=["MIT"])
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertFalse(result.passed)

    def test_malformed_expression_is_denied_not_raised(self) -> None:
        result = evaluatePolicy([self._component("broken", "MIT AND")], ALLOWLIST)
        decision = result.decisions[0]
        self.assertEqual(decision.decision, DENY)
        self.assertTrue(decision.reason.startswith("malformed license expression:"))
        self.assertFalse(result.passed)

    def test_decisions_keep_inventory_order(self) -> None:
        components = [
            self._component("c", "MIT"),
            self._component("a", "ISC"),
            self._component("b", "MPL-2.0"),
        ]
        result = evaluatePolicy(components, ALLOWLIST)
        self.assertEqual([item.name for item in result.decisions], ["c", "a", "b"])
        self.assertEqual([item.decision for item in result.decisions], [ALLOW, DENY, REVIEW])

    def test_name_is_stripped(self) -> None:
        result = evaluatePolicy([self._component("  lib  ", "MIT")], ALLOWLIST)
        self.assertEqual(result.decisions[0].name, "lib")

    def test_to_dict_shape(self) -> None:
        result = evaluatePolicy([self._component("a", "MIT")], ALLOWLIST)
        self.assertEqual(
            result.to_dict(),
            {
                "passed": True,
                "decisions": [
                    {
                        "name": "a",
                        "license": "MIT",
                        "decision": ALLOW,
                        "reason": "license is allowed by policy",
                    }
                ],
            },
        )

    def test_components_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(TypeError):
            evaluatePolicy({"name": "a", "license": "MIT"}, ALLOWLIST)

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluatePolicy(["MIT"], ALLOWLIST)

    def test_missing_or_blank_name_is_rejected(self) -> None:
        for component in ({"license": "MIT"}, {"name": "  ", "license": "MIT"}, {"name": 3, "license": "MIT"}):
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    evaluatePolicy([component], ALLOWLIST)

    def test_missing_license_is_rejected(self) -> None:
        for component in ({"name": "a"}, {"name": "a", "license": None}):
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    evaluatePolicy([component], ALLOWLIST)

    def test_invalid_policy_lists_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluatePolicy([], "MIT")
        with self.assertRaises(TypeError):
            evaluatePolicy([], ALLOWLIST, denylist=[None])


if __name__ == "__main__":
    unittest.main()
