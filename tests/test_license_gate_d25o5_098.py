import unittest

from repo_ready.license_gate_d25o5_098 import (
    ALLOW,
    DENY,
    REVIEW,
    ComponentDecision,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_policy,
    license_ids,
    parse_expression,
)

ALLOWED = ["MIT", "Apache-2.0"]


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        # Parsed as MIT OR (GPL-2.0 AND BSD-3-Clause).
        node = parse_expression("MIT OR GPL-2.0 AND BSD-3-Clause")
        self.assertEqual(node.op, "OR")
        self.assertEqual(node.children[0].license.license_id, "MIT")
        self.assertEqual(node.children[1].op, "AND")

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR GPL-2.0) AND BSD-3-Clause")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.children[0].op, "OR")

    def test_license_ids_in_source_order(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (ISC OR MPL-2.0)")
        self.assertEqual(license_ids(node), ["MIT", "Apache-2.0", "ISC", "MPL-2.0"])

    def test_single_license_is_leaf(self) -> None:
        node = parse_expression("MIT")
        self.assertEqual(node.op, "LICENSE")
        self.assertIsNone(node.license.exception)

    def test_with_exception_attaches_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node.op, "LICENSE")
        self.assertEqual(node.license.license_id, "GPL-2.0-only")
        self.assertEqual(node.license.exception, "Classpath-exception-2.0")

    def test_with_binds_before_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(node.op, "AND")
        self.assertEqual(node.children[0].license.exception, "Classpath-exception-2.0")

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT))")
        self.assertEqual(node.op, "LICENSE")
        self.assertEqual(node.license.license_id, "MIT")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertTrue(evaluate_expression("MIT", ALLOWED))
        self.assertFalse(evaluate_expression("GPL-3.0-only", ALLOWED))

    def test_and_needs_both(self) -> None:
        self.assertTrue(evaluate_expression("MIT AND Apache-2.0", ALLOWED))
        self.assertFalse(evaluate_expression("MIT AND GPL-3.0-only", ALLOWED))

    def test_or_needs_one(self) -> None:
        self.assertTrue(evaluate_expression("GPL-3.0-only OR MIT", ALLOWED))
        self.assertFalse(evaluate_expression("GPL-3.0-only OR ISC", ALLOWED))

    def test_nested_precedence_or_and(self) -> None:
        # MIT OR (GPL AND ISC): MIT alone satisfies it.
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND ISC", ALLOWED))
        # GPL OR (MIT AND ISC): ISC is not allowed, GPL is not allowed.
        self.assertFalse(evaluate_expression("GPL-3.0-only OR MIT AND ISC", ALLOWED))

    def test_parentheses_change_result(self) -> None:
        # (GPL OR MIT) AND ISC needs ISC, which is not allowed.
        self.assertFalse(evaluate_expression("(GPL-3.0-only OR MIT) AND ISC", ALLOWED))
        # GPL OR (MIT AND ISC) is also False; (ISC OR MIT) AND Apache is True.
        self.assertTrue(evaluate_expression("(ISC OR MIT) AND Apache-2.0", ALLOWED))

    def test_with_exception_checks_license_id(self) -> None:
        self.assertTrue(evaluate_expression("MIT WITH Some-exception", ALLOWED))
        self.assertFalse(evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", ALLOWED))

    def test_ids_match_case_insensitively(self) -> None:
        self.assertTrue(evaluate_expression("mit", ALLOWED))

    def test_empty_allowed_set_rejects_everything(self) -> None:
        self.assertFalse(evaluate_expression("MIT", []))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_expression(self) -> None:
        for text in (None, 3, ["MIT"]):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "MIT OR ISC))"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT and ISC", "MIT XOR ISC", "MIT & ISC", "MIT || ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_without_license_or_exception(self) -> None:
        for text in ("WITH Classpath-exception-2.0", "MIT WITH", "MIT WITH AND", "(MIT) WITH GCC-exception-3.1"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_empty_parentheses(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("()")

    def test_evaluate_propagates_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", ALLOWED)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))

    def test_bad_allowed_entries(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", "MIT")
        with self.assertRaises(ValueError):
            evaluate_expression("MIT", ["  "])


def _component(name, expression):
    return {"name": name, "license": expression}


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.allowlist = ["MIT", "Apache-2.0", "BSD-3-Clause"]
        self.denylist = ["AGPL-3.0-only"]
        self.review = ["GPL-2.0-only", "LGPL-2.1-only"]

    def _run(self, components):
        return evaluate_policy(components, self.allowlist, self.denylist, self.review)

    def test_allowed_component_passes(self) -> None:
        decisions = self._run([_component("requests", "Apache-2.0 OR MIT")])
        self.assertEqual(
            decisions,
            [ComponentDecision("requests", "Apache-2.0 OR MIT", ALLOW, "satisfied by allowlisted licenses")],
        )

    def test_denylisted_component_fails(self) -> None:
        decisions = self._run([_component("tool", "AGPL-3.0-only")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reason, "denylisted license(s): AGPL-3.0-only")

    def test_copyleft_review_needs_review(self) -> None:
        decisions = self._run([_component("lib", "GPL-2.0-only")])
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_or_with_allowed_alternative_is_allowed(self) -> None:
        decisions = self._run([_component("lib", "GPL-2.0-only OR MIT")])
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_and_with_review_license_needs_review(self) -> None:
        decisions = self._run([_component("lib", "MIT AND LGPL-2.1-only")])
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_unknown_license_fails_closed(self) -> None:
        decisions = self._run([_component("odd", "Proprietary-1.0")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reason, "no satisfying combination of allowlisted licenses")

    def test_denylist_beats_allowlist(self) -> None:
        decisions = evaluate_policy([_component("x", "MIT")], ["MIT"], ["MIT"], [])
        self.assertEqual(decisions[0].decision, DENY)

    def test_denylisted_alternative_does_not_block_allowed_one(self) -> None:
        decisions = self._run([_component("x", "AGPL-3.0-only OR MIT")])
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_malformed_expression_fails_closed(self) -> None:
        decisions = self._run([_component("bad", "MIT AND")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertTrue(decisions[0].reason.startswith("malformed expression:"))

    def test_decisions_keep_input_order(self) -> None:
        components = [
            _component("a", "MIT"),
            _component("b", "AGPL-3.0-only"),
            _component("c", "GPL-2.0-only"),
        ]
        decisions = self._run(components)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, REVIEW])

    def test_empty_inventory(self) -> None:
        self.assertEqual(self._run([]), [])

    def test_names_and_expressions_are_stripped(self) -> None:
        decisions = self._run([_component("  lib ", " MIT ")])
        self.assertEqual(decisions[0].name, "lib")
        self.assertEqual(decisions[0].license, "MIT")

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("lib", "MIT", ALLOW, "ok")
        self.assertEqual(
            decision.to_dict(),
            {"name": "lib", "license": "MIT", "decision": ALLOW, "reason": "ok"},
        )

    def test_components_must_be_a_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy({"name": "x"}, [], [], [])

    def test_malformed_component_raises(self) -> None:
        bad_components = [
            "MIT",
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "x"},
            {"name": "x", "license": "  "},
        ]
        for component in bad_components:
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    self._run([component])

    def test_policy_lists_must_be_collections_of_strings(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], "MIT", [], [])
        with self.assertRaises(ValueError):
            evaluate_policy([], ["MIT", ""], [], [])


if __name__ == "__main__":
    unittest.main()
