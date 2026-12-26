import unittest

from repo_ready.license_gate_d26o8a_058 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrNode,
    WithException,
    evaluateExpression,
    evaluatePolicy,
    parseExpression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parseExpression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        tree = parseExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode((LicenseRef("MIT"), AndNode((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parseExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode((OrNode((LicenseRef("MIT"), LicenseRef("Apache-2.0"))), LicenseRef("BSD-3-Clause"))),
        )

    def test_nested_groups(self) -> None:
        tree = parseExpression("MIT OR (Apache-2.0 AND (BSD-3-Clause OR ISC))")
        self.assertEqual(
            tree.to_text(),
            "(MIT OR (Apache-2.0 AND (BSD-3-Clause OR ISC)))",
        )

    def test_chained_and_keeps_all_operands(self) -> None:
        tree = parseExpression("MIT AND ISC AND Zlib")
        self.assertEqual(tree, AndNode((LicenseRef("MIT"), LicenseRef("ISC"), LicenseRef("Zlib"))))

    def test_redundant_parentheses_collapse(self) -> None:
        self.assertEqual(parseExpression("((MIT))"), LicenseRef("MIT"))

    def test_no_spaces_around_parentheses(self) -> None:
        self.assertEqual(parseExpression("(MIT)OR(ISC)"), OrNode((LicenseRef("MIT"), LicenseRef("ISC"))))

    def test_plus_suffix_identifier(self) -> None:
        self.assertEqual(parseExpression("GPL-2.0+"), LicenseRef("GPL-2.0+"))


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        self.assertEqual(
            parseExpression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithException(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parseExpression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            tree,
            AndNode((WithException(LicenseRef("Apache-2.0"), "LLVM-exception"), LicenseRef("MIT"))),
        )

    def test_with_inside_or_group(self) -> None:
        tree = parseExpression("(GPL-2.0-only WITH Classpath-exception-2.0) OR MIT")
        self.assertEqual(
            tree,
            OrNode(
                (
                    WithException(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
                    LicenseRef("MIT"),
                )
            ),
        )

    def test_with_text_round_trip(self) -> None:
        tree = parseExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree.to_text(), "GPL-2.0-only WITH Classpath-exception-2.0")


class TestEvaluateExpression(unittest.TestCase):
    def test_or_needs_one_branch(self) -> None:
        tree = parseExpression("MIT OR GPL-3.0-only")
        self.assertTrue(evaluateExpression(tree, {"MIT"}))
        self.assertTrue(evaluateExpression(tree, {"GPL-3.0-only"}))
        self.assertFalse(evaluateExpression(tree, {"ISC"}))

    def test_and_needs_every_branch(self) -> None:
        tree = parseExpression("MIT AND ISC")
        self.assertTrue(evaluateExpression(tree, {"MIT", "ISC"}))
        self.assertFalse(evaluateExpression(tree, {"MIT"}))

    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (GPL AND ISC): MIT alone satisfies it.
        tree = parseExpression("MIT OR GPL-3.0-only AND ISC")
        self.assertTrue(evaluateExpression(tree, {"MIT"}))
        self.assertFalse(evaluateExpression(tree, {"GPL-3.0-only"}))

    def test_with_matches_whole_expression_or_base_license(self) -> None:
        tree = parseExpression("Apache-2.0 WITH LLVM-exception")
        self.assertTrue(evaluateExpression(tree, {"Apache-2.0 WITH LLVM-exception"}))
        self.assertTrue(evaluateExpression(tree, {"Apache-2.0"}))
        self.assertFalse(evaluateExpression(tree, {"LLVM-exception"}))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: object) -> None:
        with self.subTest(text=text):
            with self.assertRaises(LicenseExpressionError):
                parseExpression(text)

    def test_non_string_input(self) -> None:
        for value in (None, 3, ["MIT"], b"MIT"):
            self.assertRejected(value)

    def test_empty_and_blank(self) -> None:
        for value in ("", "   ", "\t\n"):
            self.assertRejected(value)

    def test_dangling_operator(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT WITH"):
            self.assertRejected(value)

    def test_unknown_operator_is_rejected(self) -> None:
        for value in ("MIT XOR ISC", "MIT and ISC", "MIT NOT ISC", "MIT Or ISC"):
            self.assertRejected(value)

    def test_unbalanced_parentheses(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR ISC)", "(MIT OR ISC))"):
            self.assertRejected(value)

    def test_empty_parentheses(self) -> None:
        self.assertRejected("()")
        self.assertRejected("MIT AND ()")

    def test_with_without_identifier_or_exception(self) -> None:
        self.assertRejected("WITH LLVM-exception")
        self.assertRejected("Apache-2.0 WITH")
        self.assertRejected("Apache-2.0 WITH AND")

    def test_with_after_group_is_rejected(self) -> None:
        self.assertRejected("(MIT OR ISC) WITH LLVM-exception")

    def test_invalid_identifier_characters(self) -> None:
        self.assertRejected("MIT!")
        self.assertRejected("MIT,ISC")
        self.assertRejected("Mït")

    def test_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parseExpression("MIT AND")


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "ISC"},
            denylist={"AGPL-3.0-only"},
            copyleft={"GPL-3.0-only", "LGPL-2.1-only"},
        )

    def _decide(self, license_text: str):
        return evaluatePolicy([{"name": "pkg", "license": license_text}], self.policy)[0]

    def test_allowlisted_passes(self) -> None:
        decision = self._decide("MIT")
        self.assertEqual(decision.status, ALLOW)
        self.assertEqual(decision.name, "pkg")
        self.assertEqual(decision.license, "MIT")

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(self._decide("WTFPL").status, DENY)

    def test_denylisted_license_is_denied(self) -> None:
        self.assertEqual(self._decide("AGPL-3.0-only").status, DENY)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self._decide("GPL-3.0-only").status, REVIEW)

    def test_or_with_allowed_branch_passes(self) -> None:
        self.assertEqual(self._decide("GPL-3.0-only OR MIT").status, ALLOW)

    def test_and_with_copyleft_needs_review(self) -> None:
        self.assertEqual(self._decide("MIT AND GPL-3.0-only").status, REVIEW)

    def test_and_with_unlisted_is_denied(self) -> None:
        self.assertEqual(self._decide("MIT AND WTFPL").status, DENY)

    def test_or_of_denied_branches_is_denied(self) -> None:
        self.assertEqual(self._decide("WTFPL OR AGPL-3.0-only").status, DENY)

    def test_nested_precedence_in_policy(self) -> None:
        # MIT OR (GPL AND WTFPL): MIT satisfies it.
        self.assertEqual(self._decide("MIT OR GPL-3.0-only AND WTFPL").status, ALLOW)
        # (MIT OR WTFPL) AND GPL: GPL forces review.
        self.assertEqual(self._decide("(MIT OR WTFPL) AND GPL-3.0-only").status, REVIEW)

    def test_with_exception_matches_whole_text(self) -> None:
        policy = LicensePolicy(allowlist={"Apache-2.0 WITH LLVM-exception"})
        decision = evaluatePolicy([{"name": "a", "license": "Apache-2.0 WITH LLVM-exception"}], policy)[0]
        self.assertEqual(decision.status, ALLOW)
        other = evaluatePolicy([{"name": "a", "license": "Apache-2.0 WITH Other"}], policy)[0]
        self.assertEqual(other.status, DENY)

    def test_denylist_beats_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})
        self.assertEqual(evaluatePolicy([{"name": "a", "license": "MIT"}], policy)[0].status, DENY)

    def test_empty_allowlist_denies_everything(self) -> None:
        decision = evaluatePolicy([{"name": "a", "license": "MIT"}], LicensePolicy())[0]
        self.assertEqual(decision.status, DENY)

    def test_inventory_keeps_order_and_no_components_is_empty(self) -> None:
        components = [
            {"name": "first", "license": "MIT"},
            {"name": "second", "license": "GPL-3.0-only"},
            {"name": "third", "license": "WTFPL"},
        ]
        decisions = evaluatePolicy(components, self.policy)
        self.assertEqual([d.name for d in decisions], ["first", "second", "third"])
        self.assertEqual([d.status for d in decisions], [ALLOW, REVIEW, DENY])
        self.assertEqual(evaluatePolicy([], self.policy), [])
        self.assertEqual(evaluatePolicy((), self.policy), [])

    def test_malformed_expression_is_denied_with_message(self) -> None:
        decision = self._decide("MIT XOR ISC")
        self.assertEqual(decision.status, DENY)
        self.assertIn("XOR", decision.message)

    def test_decision_to_dict(self) -> None:
        decision = self._decide("MIT")
        self.assertEqual(
            decision.to_dict(),
            {"name": "pkg", "license": "MIT", "status": ALLOW, "message": "all licenses are allowlisted"},
        )

    def test_bad_component_raises(self) -> None:
        for components in (
            ["MIT"],
            [{"license": "MIT"}],
            [{"name": " ", "license": "MIT"}],
            [{"name": "a"}],
            [{"name": "a", "license": ""}],
            [{"name": "a", "license": 3}],
        ):
            with self.subTest(components=components):
                with self.assertRaises(LicenseExpressionError):
                    evaluatePolicy(components, self.policy)

    def test_bad_arguments_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            evaluatePolicy({"name": "a", "license": "MIT"}, self.policy)
        with self.assertRaises(TypeError):
            evaluatePolicy([], {"MIT"})

    def test_bad_policy_lists_raise(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(denylist={""})


if __name__ == "__main__":
    unittest.main()
