import unittest

from repo_ready.license_gate_d25o3_058 import (
    ALLOW,
    DENY,
    REVIEW,
    ComponentDecision,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_policy,
    parse_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(node.kind, "or")
        self.assertEqual(node.children[0].kind, "license")
        self.assertEqual(node.children[0].license_id, "MIT")
        self.assertEqual(node.children[1].kind, "and")
        self.assertEqual(node.license_ids(), ("MIT", "Apache-2.0", "BSD-3-Clause"))

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node.kind, "and")
        self.assertEqual(node.children[0].kind, "or")
        self.assertEqual(node.children[1].license_id, "BSD-3-Clause")

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT)) OR (GPL-2.0-only AND (ISC OR Zlib))")
        self.assertEqual(node.kind, "or")
        self.assertEqual(node.children[1].kind, "and")
        self.assertEqual(node.license_ids(), ("MIT", "GPL-2.0-only", "ISC", "Zlib"))

    def test_chained_operators_are_flat(self) -> None:
        node = parse_expression("A AND B AND C")
        self.assertEqual(node.kind, "and")
        self.assertEqual(len(node.children), 3)

    def test_single_license_is_leaf(self) -> None:
        node = parse_expression("GPL-2.0-or-later")
        self.assertEqual(node.kind, "license")
        self.assertIsNone(node.exception)

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  MIT  ").license_id, "MIT")


class TestParseWith(unittest.TestCase):
    def test_with_exception_attaches_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node.kind, "license")
        self.assertEqual(node.license_id, "GPL-2.0-only")
        self.assertEqual(node.exception, "Classpath-exception-2.0")

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_expression("GPL-2.0-only WITH GCC-exception-2.0 AND MIT")
        self.assertEqual(node.kind, "and")
        self.assertEqual(node.children[0].exception, "GCC-exception-2.0")
        self.assertIsNone(node.children[1].exception)

    def test_with_inside_or_group(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH Bison-exception-2.2) OR MIT")
        self.assertEqual(node.kind, "or")
        self.assertEqual(node.children[0].exception, "Bison-exception-2.2")

    def test_with_after_parenthesis_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT) WITH Foo")


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)

    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operators_are_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses_are_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT) OR ISC", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_without_exception_is_rejected(self) -> None:
        for text in ("GPL-2.0 WITH", "GPL-2.0 WITH AND", "WITH Foo"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR ISC", "MIT NOT ISC", "MIT and ISC", "MIT NAND ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_illegal_character_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT & ISC")

    def test_missing_operand_between_licenses_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT ISC")


class TestEvaluateExpression(unittest.TestCase):
    def test_and_requires_all(self) -> None:
        self.assertTrue(evaluate_expression("MIT AND ISC", {"MIT", "ISC"}))
        self.assertFalse(evaluate_expression("MIT AND ISC", {"MIT"}))

    def test_or_requires_one(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only", {"GPL-3.0-only"}))
        self.assertFalse(evaluate_expression("MIT OR GPL-3.0-only", {"BSD-2-Clause"}))

    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (Apache AND BSD): MIT alone satisfies it.
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", {"MIT"}))
        # (MIT OR Apache) AND BSD: MIT alone does not satisfy it.
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", {"MIT"}))
        self.assertTrue(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", {"Apache-2.0", "BSD-3-Clause"}))

    def test_with_exception_checks_license_only(self) -> None:
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"Classpath-exception-2.0"}))

    def test_empty_allowed_set_denies_everything(self) -> None:
        self.assertFalse(evaluate_expression("MIT", set()))

    def test_bare_string_allowed_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", "MIT")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", {"MIT"})


class TestEvaluatePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.allow = ["MIT", "Apache-2.0", "BSD-3-Clause"]
        self.deny = ["AGPL-3.0-only"]
        self.copyleft = ["GPL-3.0-only"]

    def _run(self, components):
        return evaluate_policy(components, self.allow, self.deny, self.copyleft)

    def test_allowlisted_component_passes(self) -> None:
        (decision,) = self._run([{"name": "requests", "license": "Apache-2.0"}])
        self.assertIsInstance(decision, ComponentDecision)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.name, "requests")
        self.assertEqual(decision.license, "Apache-2.0")

    def test_or_with_one_allowed_branch_passes(self) -> None:
        (decision,) = self._run([{"name": "x", "license": "GPL-3.0-only OR MIT"}])
        self.assertEqual(decision.decision, ALLOW)

    def test_denylisted_only_component_is_denied(self) -> None:
        (decision,) = self._run([{"name": "bad", "license": "AGPL-3.0-only"}])
        self.assertEqual(decision.decision, DENY)

    def test_and_with_denied_branch_is_denied(self) -> None:
        (decision,) = self._run([{"name": "bad", "license": "MIT AND AGPL-3.0-only"}])
        self.assertEqual(decision.decision, DENY)

    def test_copyleft_needs_review(self) -> None:
        (decision,) = self._run([{"name": "gpl", "license": "GPL-3.0-only"}])
        self.assertEqual(decision.decision, REVIEW)

    def test_copyleft_alternative_is_not_forced_to_review(self) -> None:
        (decision,) = self._run([{"name": "dual", "license": "MIT OR GPL-3.0-only"}])
        self.assertEqual(decision.decision, ALLOW)

    def test_unlisted_license_needs_review(self) -> None:
        (decision,) = self._run([{"name": "odd", "license": "WTFPL"}])
        self.assertEqual(decision.decision, REVIEW)

    def test_malformed_license_fails_closed(self) -> None:
        (decision,) = self._run([{"name": "broken", "license": "MIT AND"}])
        self.assertEqual(decision.decision, DENY)
        self.assertTrue(decision.reason.startswith("malformed license"))

    def test_decisions_keep_input_order(self) -> None:
        decisions = self._run(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only"},
                {"name": "c", "license": "WTFPL"},
            ]
        )
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, REVIEW])

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(self._run([]), [])

    def test_to_dict(self) -> None:
        (decision,) = self._run([{"name": "requests", "license": "MIT"}])
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "requests",
                "license": "MIT",
                "decision": ALLOW,
                "reason": "license expression is satisfied by allowed non-copyleft licenses",
            },
        )

    def test_invalid_inventory_raises(self) -> None:
        with self.assertRaises(TypeError):
            self._run({"name": "x", "license": "MIT"})
        for bad in (["MIT"], [{"license": "MIT"}], [{"name": " ", "license": "MIT"}], [{"name": "x", "license": None}]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self._run(bad)

    def test_invalid_policy_lists_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], "MIT")
        with self.assertRaises(ValueError):
            evaluate_policy([], ["  "])


if __name__ == "__main__":
    unittest.main()
