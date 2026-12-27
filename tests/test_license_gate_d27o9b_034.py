import unittest

from repo_ready.license_gate_d27o9b_034 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseRef,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluateComponents,
    evaluateExpression,
    parseSpdxExpression,
)


def _component(name, license_expr):
    return {"name": name, "license": license_expr}


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode(
                (
                    LicenseRef("MIT"),
                    AndNode((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parseSpdxExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode(
                (
                    OrNode((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    LicenseRef("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parseSpdxExpression("((MIT))")
        self.assertEqual(tree, LicenseRef("MIT"))

    def test_same_operator_chains_flatten(self) -> None:
        tree = parseSpdxExpression("A AND B AND C")
        self.assertEqual(
            tree,
            AndNode((LicenseRef("A"), LicenseRef("B"), LicenseRef("C"))),
        )

    def test_with_exception(self) -> None:
        tree = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree, WithNode(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            tree,
            AndNode(
                (
                    WithNode(LicenseRef("GPL-2.0-only"), "Classpath-exception-2.0"),
                    LicenseRef("MIT"),
                )
            ),
        )

    def test_license_ref_identifier(self) -> None:
        self.assertEqual(parseSpdxExpression("LicenseRef-Acme-1"), LicenseRef("LicenseRef-Acme-1"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parseSpdxExpression("GPL-2.0+"), LicenseRef("GPL-2.0+"))


class TestEvaluateExpression(unittest.TestCase):
    def test_and_needs_every_operand(self) -> None:
        tree = parseSpdxExpression("MIT AND BSD-3-Clause")
        self.assertTrue(evaluateExpression(tree, {"MIT", "BSD-3-Clause"}))
        self.assertFalse(evaluateExpression(tree, {"MIT"}))

    def test_or_needs_one_operand(self) -> None:
        tree = parseSpdxExpression("MIT OR GPL-3.0-only")
        self.assertTrue(evaluateExpression(tree, {"GPL-3.0-only"}))
        self.assertFalse(evaluateExpression(tree, {"Apache-2.0"}))

    def test_nested_precedence_result(self) -> None:
        # MIT OR (Apache-2.0 AND GPL-3.0-only): MIT alone satisfies it.
        tree = parseSpdxExpression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertTrue(evaluateExpression(tree, {"MIT"}))
        self.assertFalse(evaluateExpression(tree, {"Apache-2.0"}))
        self.assertTrue(evaluateExpression(tree, {"Apache-2.0", "GPL-3.0-only"}))

    def test_with_satisfied_by_base_license(self) -> None:
        tree = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluateExpression(tree, {"GPL-2.0-only"}))
        self.assertFalse(evaluateExpression(tree, {"Classpath-exception-2.0"}))

    def test_empty_allowed_set_denies(self) -> None:
        self.assertFalse(evaluateExpression(parseSpdxExpression("MIT"), set()))

    def test_allowed_must_be_collection(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluateExpression(parseSpdxExpression("MIT"), "MIT")


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_empty_and_blank_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unbalanced_parentheses(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT) OR Apache-2.0", "(MIT))"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_empty_parentheses(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("()")

    def test_missing_operand(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR BSD-3-Clause"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_lowercase_operator_is_unknown(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT and BSD-3-Clause")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT XOR BSD-3-Clause")

    def test_adjacent_licenses_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT BSD-3-Clause")

    def test_with_without_exception(self) -> None:
        for value in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "GPL-2.0-only WITH (X)"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_with_on_compound_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_invalid_identifier_characters(self) -> None:
        for value in ("MIT,", "M@T", "\"MIT\""):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)


class TestEvaluateComponentsPolicies(unittest.TestCase):
    def test_no_policies_allows_permissive(self) -> None:
        decisions = evaluateComponents([_component("requests", "Apache-2.0")])
        self.assertEqual(decisions[0].decision, ALLOW)
        self.assertEqual(decisions[0].reasons, ())

    def test_allowlist_pass_and_fail(self) -> None:
        components = [
            _component("a", "MIT"),
            _component("b", "Proprietary"),
        ]
        decisions = evaluateComponents(components, allowlist={"MIT", "Apache-2.0"})
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY])
        self.assertEqual([d.name for d in decisions], ["a", "b"])

    def test_allowlist_or_alternative_passes(self) -> None:
        decisions = evaluateComponents(
            [_component("dual", "Proprietary OR MIT")], allowlist={"MIT"}
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_allowlist_and_requires_all(self) -> None:
        decisions = evaluateComponents(
            [_component("both", "MIT AND Proprietary")], allowlist={"MIT"}
        )
        self.assertEqual(decisions[0].decision, DENY)

    def test_denylist_blocks_component(self) -> None:
        decisions = evaluateComponents(
            [_component("bad", "AGPL-3.0-only"), _component("ok", "MIT")],
            denylist={"AGPL-3.0-only"},
        )
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("denied license(s): AGPL-3.0-only",))
        self.assertEqual(decisions[1].decision, ALLOW)

    def test_denylist_or_alternative_rescues(self) -> None:
        decisions = evaluateComponents(
            [_component("dual", "AGPL-3.0-only OR MIT")], denylist={"AGPL-3.0-only"}
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_denylist_and_cannot_be_rescued(self) -> None:
        decisions = evaluateComponents(
            [_component("both", "MIT AND AGPL-3.0-only")], denylist={"AGPL-3.0-only"}
        )
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("denied license(s): AGPL-3.0-only",))

    def test_copyleft_needs_review(self) -> None:
        decisions = evaluateComponents([_component("gpl", "GPL-3.0-only")])
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reasons, ("copyleft license requires review",))

    def test_copyleft_or_permissive_alternative_is_allowed(self) -> None:
        decisions = evaluateComponents([_component("dual", "GPL-2.0-only OR MIT")])
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_copyleft_and_permissive_needs_review(self) -> None:
        decisions = evaluateComponents([_component("mix", "GPL-2.0-only AND MIT")])
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_copyleft_review_can_be_disabled(self) -> None:
        decisions = evaluateComponents(
            [_component("gpl", "GPL-3.0-only")], copyleft_review=False
        )
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_custom_copyleft_set(self) -> None:
        decisions = evaluateComponents(
            [_component("eupl", "EUPL-1.2")], copyleft={"EUPL-1.2"}
        )
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_denial_takes_precedence_over_review(self) -> None:
        decisions = evaluateComponents(
            [_component("gpl", "GPL-3.0-only")],
            denylist={"GPL-3.0-only"},
        )
        self.assertEqual(decisions[0].decision, DENY)

    def test_allowlist_failure_is_reported_before_review(self) -> None:
        decisions = evaluateComponents(
            [_component("gpl", "GPL-3.0-only")], allowlist={"MIT"}
        )
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(
            decisions[0].reasons,
            ("license expression is not satisfiable by the allowlist",),
        )

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluateComponents([]), [])

    def test_decision_to_dict(self) -> None:
        decision = evaluateComponents([_component("a", "MIT")])[0]
        self.assertEqual(
            decision.to_dict(),
            {"name": "a", "license": "MIT", "decision": ALLOW, "reasons": ()},
        )


class TestEvaluateComponentsErrors(unittest.TestCase):
    def test_syntax_error_fails_closed(self) -> None:
        decisions = evaluateComponents([_component("broken", "MIT AND")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertTrue(decisions[0].reasons[0].startswith("invalid license expression:"))

    def test_unknown_operator_fails_closed(self) -> None:
        decisions = evaluateComponents([_component("weird", "MIT XOR GPL-2.0-only")])
        self.assertEqual(decisions[0].decision, DENY)

    def test_non_mapping_component_denied(self) -> None:
        decisions = evaluateComponents(["MIT"])
        self.assertEqual(decisions[0].name, "components[0]")
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("component must be a mapping",))

    def test_blank_name_denied(self) -> None:
        for name in ("", "   ", None):
            with self.subTest(name=name):
                decisions = evaluateComponents([{"name": name, "license": "MIT"}])
                self.assertEqual(decisions[0].decision, DENY)
                self.assertEqual(decisions[0].name, "components[0]")
                self.assertEqual(decisions[0].reasons, ("name must be a non-empty string",))

    def test_non_string_license_denied(self) -> None:
        decisions = evaluateComponents([{"name": "x", "license": None}])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("license must be a string",))

    def test_components_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponents({"name": "x", "license": "MIT"})

    def test_policy_collections_must_be_valid(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponents([], allowlist="MIT")
        with self.assertRaises(TypeError):
            evaluateComponents([], denylist=[""])
        with self.assertRaises(TypeError):
            evaluateComponents([], denylist=[3])
        with self.assertRaises(TypeError):
            evaluateComponents([], copyleft_review="yes")
        with self.assertRaises(TypeError):
            evaluateComponents([], copyleft=["GPL-2.0-only", None])


class TestAwkwardInputs(unittest.TestCase):
    def test_empty_allowlist_denies_every_component(self) -> None:
        decisions = evaluateComponents([_component("a", "MIT")], allowlist=set())
        self.assertEqual(decisions[0].decision, DENY)

    def test_empty_license_string_is_denied_not_allowed(self) -> None:
        decisions = evaluateComponents([_component("blank", "")])
        self.assertEqual(decisions[0].decision, DENY)
        self.assertTrue(decisions[0].reasons[0].startswith("invalid license expression:"))

    def test_component_after_failed_one_is_still_evaluated(self) -> None:
        components = [
            _component("broken", "MIT AND"),
            _component("gpl", "GPL-3.0-only"),
            _component("last", "MIT"),
        ]
        decisions = evaluateComponents(components)
        self.assertEqual([d.name for d in decisions], ["broken", "gpl", "last"])
        self.assertEqual([d.decision for d in decisions], [DENY, REVIEW, ALLOW])


if __name__ == "__main__":
    unittest.main()
