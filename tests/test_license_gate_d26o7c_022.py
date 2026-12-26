import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d26o7c_022 import (
    FAIL,
    PASS,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluateExpression,
    evaluateInventory,
    parseExpression,
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseExpression("MIT"), LicenseNode("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parseExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode((LicenseNode("MIT"), AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parseExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode((OrNode((LicenseNode("MIT"), LicenseNode("Apache-2.0"))), LicenseNode("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parseExpression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            tree,
            AndNode(
                (
                    LicenseNode("MIT"),
                    OrNode((LicenseNode("BSD-3-Clause"), AndNode((LicenseNode("ISC"), LicenseNode("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        tree = parseExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(tree, WithNode(LicenseNode("GPL-2.0-only"), "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parseExpression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(
            tree,
            AndNode(
                (WithNode(LicenseNode("GPL-2.0-only"), "Classpath-exception-2.0"), LicenseNode("MIT"))
            ),
        )

    def test_or_later_suffix_is_part_of_identifier(self) -> None:
        self.assertEqual(parseExpression("GPL-2.0+"), LicenseNode("GPL-2.0+"))

    def test_operators_are_case_sensitive(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT and Apache-2.0")

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(parseExpression("  (MIT)AND(ISC)  "), AndNode((LicenseNode("MIT"), LicenseNode("ISC"))))

    def test_licenses_collects_identifiers(self) -> None:
        tree = parseExpression("MIT AND (GPL-2.0-only WITH Classpath-exception-2.0 OR ISC)")
        self.assertEqual(tree.licenses(), frozenset({"MIT", "GPL-2.0-only", "ISC"}))


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(value)

    def test_empty_and_blank_rejected(self) -> None:
        for value in ("", "   ", "\t\n"):
            with self.subTest(value=repr(value)):
                with self.assertRaisesRegex(SpdxSyntaxError, "empty"):
                    parseExpression(value)

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT XOR Apache-2.0")

    def test_dangling_operator_rejected(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(value)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(value)

    def test_with_needs_exception_id(self) -> None:
        for value in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "GPL-2.0-only WITH (MIT)"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(value)

    def test_chained_with_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("GPL-2.0-only WITH A-exc WITH B-exc")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT; ISC")

    def test_missing_operand_between_licenses_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT ISC")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_and_requires_all(self) -> None:
        tree = parseExpression("MIT AND ISC")
        self.assertTrue(evaluateExpression(tree, {"MIT", "ISC"}))
        self.assertFalse(evaluateExpression(tree, {"MIT"}))

    def test_or_requires_one(self) -> None:
        tree = parseExpression("MIT OR ISC")
        self.assertTrue(evaluateExpression(tree, {"ISC"}))
        self.assertFalse(evaluateExpression(tree, {"Zlib"}))

    def test_nested_precedence_result(self) -> None:
        tree = parseExpression("MIT OR ISC AND Zlib")
        self.assertTrue(evaluateExpression(tree, {"MIT"}))
        self.assertFalse(evaluateExpression(parseExpression("(MIT OR ISC) AND Zlib"), {"MIT"}))

    def test_with_is_satisfied_by_its_license(self) -> None:
        tree = parseExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluateExpression(tree, {"GPL-2.0-only"}))
        self.assertFalse(evaluateExpression(tree, {"Classpath-exception-2.0"}))


class TestEvaluateInventory(unittest.TestCase):
    def test_no_policy_passes_clean_components(self) -> None:
        decisions = evaluateInventory([{"name": "requests", "license": "Apache-2.0"}])
        self.assertEqual(decisions, [ComponentDecision("requests", "Apache-2.0", PASS, ())])

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluateInventory([]), [])
        self.assertEqual(evaluateInventory(()), [])

    def test_decisions_keep_input_order(self) -> None:
        components = [
            {"name": "b", "license": "MIT"},
            {"name": "a", "license": "ISC"},
        ]
        self.assertEqual([d.name for d in evaluateInventory(components)], ["b", "a"])

    def test_allowlist_pass_and_fail(self) -> None:
        components = [
            {"name": "ok", "license": "MIT OR Zlib"},
            {"name": "bad", "license": "MIT AND Zlib"},
            {"name": "none", "license": "Zlib"},
        ]
        decisions = evaluateInventory(components, allowlist=["MIT"])
        self.assertEqual(decisions[0].status, PASS)
        self.assertEqual(decisions[1], ComponentDecision("bad", "MIT AND Zlib", FAIL, ("license not in allowlist",)))
        self.assertEqual(decisions[2].status, FAIL)

    def test_denylist_fails_component(self) -> None:
        decisions = evaluateInventory(
            [{"name": "x", "license": "MIT AND GPL-3.0-only"}],
            denylist={"GPL-3.0-only"},
        )
        self.assertEqual(decisions[0].status, FAIL)
        self.assertEqual(decisions[0].reasons, ("denied license: GPL-3.0-only",))

    def test_denied_alternative_in_or_still_passes(self) -> None:
        decisions = evaluateInventory([{"name": "x", "license": "GPL-3.0-only OR MIT"}], denylist=["GPL-3.0-only"])
        self.assertEqual(decisions[0].status, PASS)

    def test_denylist_checked_before_allowlist(self) -> None:
        decisions = evaluateInventory(
            [{"name": "x", "license": "GPL-3.0-only"}],
            allowlist=["MIT"],
            denylist=["GPL-3.0-only"],
        )
        self.assertEqual(decisions[0].reasons, ("denied license: GPL-3.0-only",))

    def test_copyleft_needs_review(self) -> None:
        decisions = evaluateInventory([{"name": "x", "license": "GPL-2.0-only"}])
        self.assertEqual(decisions[0].status, REVIEW)
        self.assertEqual(decisions[0].reasons, ("copyleft license needs review: GPL-2.0-only",))

    def test_copyleft_alternative_with_permissive_choice_passes(self) -> None:
        decisions = evaluateInventory([{"name": "x", "license": "GPL-2.0-only OR MIT"}])
        self.assertEqual(decisions[0].status, PASS)

    def test_copyleft_and_permissive_needs_review(self) -> None:
        decisions = evaluateInventory([{"name": "x", "license": "MIT AND MPL-2.0"}])
        self.assertEqual(decisions[0].status, REVIEW)

    def test_syntax_error_fails_closed(self) -> None:
        decisions = evaluateInventory([{"name": "x", "license": "MIT XOR ISC"}])
        self.assertEqual(decisions[0].status, FAIL)
        self.assertTrue(decisions[0].reasons[0].startswith("syntax error:"))

    def test_to_dict(self) -> None:
        decision = ComponentDecision("x", "MIT", PASS, ())
        self.assertEqual(decision.to_dict(), {"name": "x", "license": "MIT", "status": "pass", "reasons": []})

    def test_decision_is_frozen(self) -> None:
        decision = ComponentDecision("x", "MIT", PASS, ())
        with self.assertRaises(FrozenInstanceError):
            decision.status = FAIL  # type: ignore[misc]

    def test_components_must_be_list(self) -> None:
        with self.assertRaises(TypeError):
            evaluateInventory({"name": "x", "license": "MIT"})

    def test_malformed_component_rejected(self) -> None:
        for component in ("MIT", {"license": "MIT"}, {"name": " ", "license": "MIT"}, {"name": "x"}):
            with self.subTest(component=component):
                with self.assertRaises(ValueError):
                    evaluateInventory([component])

    def test_malformed_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluateInventory([], allowlist="MIT")
        with self.assertRaises(ValueError):
            evaluateInventory([], denylist=["MIT", ""])


if __name__ == "__main__":
    unittest.main()
