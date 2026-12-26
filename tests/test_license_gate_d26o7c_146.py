import unittest

from repo_ready.license_gate_d26o7c_146 import (
    ALLOWED,
    DENIED,
    INVALID,
    REVIEW,
    AndExpr,
    ComponentDecision,
    LicenseRef,
    OrExpr,
    SpdxSyntaxError,
    evaluateComponentPolicy,
    parseSpdxExpression,
    spdxLicenseIds,
)


def _component(name, license_expr):
    return {"name": name, "license": license_expr}


class TestParsePrecedence(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # MIT OR Apache-2.0 AND BSD-3-Clause == MIT OR (Apache-2.0 AND BSD-3-Clause)
        expected = OrExpr(
            LicenseRef("MIT"),
            AndExpr(LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")),
        )
        self.assertEqual(parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause"), expected)

    def test_parentheses_override_precedence(self) -> None:
        expected = AndExpr(
            OrExpr(LicenseRef("MIT"), LicenseRef("Apache-2.0")),
            LicenseRef("BSD-3-Clause"),
        )
        self.assertEqual(parseSpdxExpression("(MIT OR Apache-2.0) AND BSD-3-Clause"), expected)

    def test_nested_parentheses(self) -> None:
        node = parseSpdxExpression("((MIT))")
        self.assertEqual(node, LicenseRef("MIT"))

    def test_and_is_left_associative(self) -> None:
        expected = AndExpr(AndExpr(LicenseRef("A"), LicenseRef("B")), LicenseRef("C"))
        self.assertEqual(parseSpdxExpression("A AND B AND C"), expected)

    def test_leaves_are_listed_in_source_order(self) -> None:
        node = parseSpdxExpression("GPL-2.0-only OR (MIT AND BSD-2-Clause)")
        self.assertEqual(
            [leaf.license_id for leaf in spdxLicenseIds(node)],
            ["GPL-2.0-only", "MIT", "BSD-2-Clause"],
        )

    def test_with_binds_to_its_license(self) -> None:
        expected = AndExpr(
            LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
            LicenseRef("MIT"),
        )
        self.assertEqual(
            parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            expected,
        )

    def test_with_exception_in_parentheses(self) -> None:
        node = parseSpdxExpression("(GPL-3.0-or-later WITH GCC-exception-3.1)")
        self.assertEqual(node, LicenseRef("GPL-3.0-or-later", "GCC-exception-3.1"))

    def test_identifier_with_plus_suffix(self) -> None:
        self.assertEqual(parseSpdxExpression("GPL-2.0+"), LicenseRef("GPL-2.0+"))


class TestParseSyntaxErrors(unittest.TestCase):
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
        for value in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_dangling_operator(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR BSD-3-Clause"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unknown_operator_rejected(self) -> None:
        for value in ("MIT XOR BSD-3-Clause", "MIT NOT Apache-2.0", "MIT and BSD-3-Clause"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_with_requires_exception(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("GPL-2.0-only WITH")

    def test_with_exception_must_be_identifier(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("GPL-2.0-only WITH AND")

    def test_missing_license_between_operators(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT (AND) BSD-3-Clause")

    def test_invalid_identifier_characters(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT/Apache")

    def test_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT BSD-3-Clause")


class TestPolicyPass(unittest.TestCase):
    def test_allowed_component(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("requests", "Apache-2.0")],
            {"allow": ["Apache-2.0", "MIT"]},
        )
        self.assertEqual(
            decisions,
            [ComponentDecision("requests", "Apache-2.0", ALLOWED, ("Apache-2.0",),
                               "all licenses are permitted by policy")],
        )

    def test_or_with_one_allowed_branch_is_allowed(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("lib", "GPL-2.0-only OR MIT")],
            {"allow": ["MIT"], "deny": ["GPL-2.0-only"]},
        )
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_no_policy_sets_allows_everything(self) -> None:
        decisions = evaluateComponentPolicy([_component("x", "Anything-1.0")], {})
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluateComponentPolicy([], {"deny": ["GPL-3.0-only"]}), [])

    def test_tuple_inventory_accepted(self) -> None:
        decisions = evaluateComponentPolicy((_component("a", "MIT"),), {})
        self.assertEqual(len(decisions), 1)


class TestPolicyDeniedAndReview(unittest.TestCase):
    def test_denied_license(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("bad", "GPL-3.0-only")],
            {"deny": ["GPL-3.0-only"]},
        )
        self.assertEqual(decisions[0].status, DENIED)
        self.assertEqual(decisions[0].licenses, ("GPL-3.0-only",))

    def test_and_with_denied_branch_is_denied(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("mix", "MIT AND GPL-3.0-only")],
            {"deny": ["GPL-3.0-only"]},
        )
        self.assertEqual(decisions[0].status, DENIED)

    def test_license_outside_allowlist_is_denied(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("unknown", "Proprietary")],
            {"allow": ["MIT"]},
        )
        self.assertEqual(decisions[0].status, DENIED)

    def test_copyleft_needs_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("db", "AGPL-3.0-only")],
            {"allow": ["AGPL-3.0-only", "MIT"], "copyleft": ["AGPL-3.0-only"]},
        )
        self.assertEqual(decisions[0].status, REVIEW)

    def test_or_with_permissive_branch_avoids_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("db", "AGPL-3.0-only OR MIT")],
            {"copyleft": ["AGPL-3.0-only"]},
        )
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_and_with_copyleft_needs_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [_component("db", "(AGPL-3.0-only OR GPL-2.0-only) AND MIT")],
            {"copyleft": ["AGPL-3.0-only", "GPL-2.0-only"]},
        )
        self.assertEqual(decisions[0].status, REVIEW)

    def test_mixed_inventory_keeps_order_and_decisions(self) -> None:
        inventory = [
            _component("ok", "MIT"),
            _component("bad", "GPL-3.0-only"),
            _component("review", "AGPL-3.0-only"),
        ]
        decisions = evaluateComponentPolicy(
            inventory,
            {"deny": ["GPL-3.0-only"], "copyleft": ["AGPL-3.0-only"]},
        )
        self.assertEqual([d.name for d in decisions], ["ok", "bad", "review"])
        self.assertEqual([d.status for d in decisions], [ALLOWED, DENIED, REVIEW])

    def test_to_dict(self) -> None:
        decision = evaluateComponentPolicy([_component("a", "MIT")], {})[0]
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "a",
                "expression": "MIT",
                "status": ALLOWED,
                "licenses": ("MIT",),
                "reason": "all licenses are permitted by policy",
            },
        )


class TestPolicyInvalidComponents(unittest.TestCase):
    def test_syntax_error_yields_invalid_decision(self) -> None:
        decisions = evaluateComponentPolicy([_component("broken", "MIT AND")], {})
        self.assertEqual(decisions[0].status, INVALID)
        self.assertEqual(decisions[0].licenses, ())
        self.assertIn("unexpected end", decisions[0].reason)

    def test_non_mapping_component(self) -> None:
        decisions = evaluateComponentPolicy(["MIT"], {})
        self.assertEqual(decisions[0].status, INVALID)
        self.assertEqual(decisions[0].name, "components[0]")

    def test_blank_or_missing_name(self) -> None:
        for component in ({"license": "MIT"}, {"name": " ", "license": "MIT"}):
            with self.subTest(component=component):
                decisions = evaluateComponentPolicy([component], {})
                self.assertEqual(decisions[0].status, INVALID)
                self.assertEqual(decisions[0].name, "components[0]")

    def test_missing_license_is_invalid(self) -> None:
        decisions = evaluateComponentPolicy([{"name": "x"}], {})
        self.assertEqual(decisions[0].status, INVALID)


class TestPolicyInputValidation(unittest.TestCase):
    def test_components_must_be_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponentPolicy({"name": "x"}, {})

    def test_policy_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponentPolicy([], ["MIT"])

    def test_policy_set_must_be_collection(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponentPolicy([], {"deny": "GPL-3.0-only"})

    def test_policy_set_entries_must_be_non_blank_strings(self) -> None:
        for bad in ([""], ["  "], [3]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    evaluateComponentPolicy([], {"allow": bad})


if __name__ == "__main__":
    unittest.main()
