import unittest

from repo_ready.license_gate_d25o3_146 import (
    ALLOWED,
    DENIED,
    REVIEW,
    And,
    ComponentDecision,
    License,
    Or,
    SpdxSyntaxError,
    With,
    evaluate_policy,
    parse_expression,
)

POLICY = {
    "allow": ["MIT", "Apache-2.0", "BSD-3-Clause"],
    "deny": ["AGPL-3.0-only"],
    "copyleft_review": ["GPL-2.0-only", "GPL-3.0-only"],
}


def _component(name, license_expr):
    return {"name": name, "license": license_expr}


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_and_before_or_on_left(self) -> None:
        tree = parse_expression("MIT AND BSD-3-Clause OR Apache-2.0")
        self.assertEqual(
            tree,
            Or(And(License("MIT"), License("BSD-3-Clause")), License("Apache-2.0")),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("MIT OR ((Apache-2.0 AND BSD-3-Clause) OR GPL-2.0-only)")
        self.assertEqual(
            tree,
            Or(
                License("MIT"),
                Or(
                    And(License("Apache-2.0"), License("BSD-3-Clause")),
                    License("GPL-2.0-only"),
                ),
            ),
        )

    def test_chained_and_is_left_associative(self) -> None:
        tree = parse_expression("MIT AND BSD-3-Clause AND Apache-2.0")
        self.assertEqual(
            tree,
            And(And(License("MIT"), License("BSD-3-Clause")), License("Apache-2.0")),
        )

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  ( MIT )  "), License("MIT"))


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            tree,
            With(License("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_inside_and(self) -> None:
        tree = parse_expression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            tree,
            And(With(License("Apache-2.0"), "LLVM-exception"), License("MIT")),
        )

    def test_with_in_parentheses_inside_or(self) -> None:
        tree = parse_expression("(GPL-2.0-only WITH Bison-exception-2.2) OR MIT")
        self.assertEqual(
            tree,
            Or(With(License("GPL-2.0-only"), "Bison-exception-2.2"), License("MIT")),
        )

    def test_with_cannot_follow_a_compound(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR BSD-3-Clause) WITH LLVM-exception")

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_expression("MIT AND BSD-3-Clause WITH X")
        self.assertEqual(tree, And(License("MIT"), With(License("BSD-3-Clause"), "X")))

    def test_double_with_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT WITH A WITH B")


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR BSD-3-Clause", "MIT and BSD-3-Clause", "MIT || BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operator_is_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "WITH MIT"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses_are_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_missing_operator_between_ids_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT BSD-3-Clause")

    def test_illegal_character_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT, BSD-3-Clause")

    def test_with_without_exception_id_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0-only WITH ")


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        decisions = evaluate_policy([_component("a", "MIT")], POLICY)
        self.assertEqual(
            decisions,
            [ComponentDecision("a", "MIT", ALLOWED, "license expression satisfied by allow list")],
        )

    def test_unknown_license_is_denied(self) -> None:
        decisions = evaluate_policy([_component("b", "WTFPL")], POLICY)
        self.assertEqual(decisions[0].decision, DENIED)

    def test_denylisted_license_is_denied(self) -> None:
        decisions = evaluate_policy([_component("c", "AGPL-3.0-only")], POLICY)
        self.assertEqual(decisions[0].decision, DENIED)

    def test_copyleft_review_license_needs_review(self) -> None:
        decisions = evaluate_policy([_component("d", "GPL-2.0-only")], POLICY)
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reason, "license expression requires copyleft review")

    def test_or_with_allowed_side_passes(self) -> None:
        decisions = evaluate_policy([_component("e", "GPL-2.0-only OR MIT")], POLICY)
        self.assertEqual(decisions[0].decision, ALLOWED)

    def test_or_with_only_denied_sides_fails(self) -> None:
        decisions = evaluate_policy([_component("f", "AGPL-3.0-only OR WTFPL")], POLICY)
        self.assertEqual(decisions[0].decision, DENIED)

    def test_and_with_denied_side_fails(self) -> None:
        decisions = evaluate_policy([_component("g", "MIT AND AGPL-3.0-only")], POLICY)
        self.assertEqual(decisions[0].decision, DENIED)

    def test_and_with_review_side_needs_review(self) -> None:
        decisions = evaluate_policy([_component("h", "MIT AND GPL-3.0-only")], POLICY)
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_or_prefers_allowed_over_review(self) -> None:
        decisions = evaluate_policy([_component("i", "GPL-3.0-only OR Apache-2.0")], POLICY)
        self.assertEqual(decisions[0].decision, ALLOWED)

    def test_or_of_review_and_denied_needs_review(self) -> None:
        decisions = evaluate_policy([_component("j", "AGPL-3.0-only OR GPL-3.0-only")], POLICY)
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_with_exception_judges_the_license_id(self) -> None:
        decisions = evaluate_policy(
            [_component("k", "Apache-2.0 WITH LLVM-exception")], POLICY
        )
        self.assertEqual(decisions[0].decision, ALLOWED)
        self.assertEqual(decisions[0].license, "Apache-2.0 WITH LLVM-exception")

    def test_nested_expression_evaluates_precedence(self) -> None:
        # (MIT AND WTFPL) OR BSD-3-Clause: the OR's right side is allowed.
        decisions = evaluate_policy(
            [_component("l", "(MIT AND WTFPL) OR BSD-3-Clause")], POLICY
        )
        self.assertEqual(decisions[0].decision, ALLOWED)
        # MIT OR WTFPL AND BSD-3-Clause parses as MIT OR (WTFPL AND BSD): allowed via MIT.
        decisions = evaluate_policy([_component("m", "MIT OR WTFPL AND BSD-3-Clause")], POLICY)
        self.assertEqual(decisions[0].decision, ALLOWED)
        # (MIT OR WTFPL) AND WTFPL: denied.
        decisions = evaluate_policy([_component("n", "(MIT OR WTFPL) AND WTFPL")], POLICY)
        self.assertEqual(decisions[0].decision, DENIED)

    def test_decisions_keep_input_order(self) -> None:
        components = [
            _component("z", "WTFPL"),
            _component("a", "MIT"),
            _component("m", "GPL-2.0-only"),
        ]
        decisions = evaluate_policy(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["z", "a", "m"])
        self.assertEqual([d.decision for d in decisions], [DENIED, ALLOWED, REVIEW])

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_policy([], POLICY), [])

    def test_empty_policy_denies_everything(self) -> None:
        decisions = evaluate_policy([_component("a", "MIT")], {})
        self.assertEqual(decisions[0].decision, DENIED)

    def test_to_dict(self) -> None:
        decision = evaluate_policy([_component("a", "MIT")], POLICY)[0]
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "a",
                "license": "MIT",
                "decision": ALLOWED,
                "reason": "license expression satisfied by allow list",
            },
        )


class TestPolicyValidation(unittest.TestCase):
    def test_malformed_expression_propagates(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_policy([_component("a", "MIT XOR BSD")], POLICY)

    def test_non_sequence_components_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy({"name": "a"}, POLICY)

    def test_non_mapping_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], ["MIT"])

    def test_string_policy_list_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_policy([], {"allow": "MIT"})

    def test_blank_policy_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_policy([], {"allow": ["MIT", " "]})

    def test_bad_component_raises(self) -> None:
        bad = [
            "MIT",
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "a"},
            {"name": "a", "license": None},
        ]
        for component in bad:
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    evaluate_policy([component], POLICY)


if __name__ == "__main__":
    unittest.main()
