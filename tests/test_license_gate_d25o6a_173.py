import unittest

from repo_ready.license_gate_d25o6a_173 import (
    ALLOWED,
    DENIED,
    REVIEW,
    UNLISTED,
    AndNode,
    LicenseNode,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluateComponents,
    evaluateExpression,
    parseSpdxExpression,
)

POLICY = {
    "allow": ["MIT", "Apache-2.0", "BSD-3-Clause"],
    "deny": ["AGPL-3.0-only"],
    "copyleft": ["GPL-2.0-only", "GPL-3.0-only"],
}


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), LicenseNode("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            OrNode(
                (
                    LicenseNode("MIT"),
                    AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parseSpdxExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            AndNode(
                (
                    OrNode((LicenseNode("MIT"), LicenseNode("Apache-2.0"))),
                    LicenseNode("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parseSpdxExpression("MIT AND (GPL-2.0-only OR (BSD-3-Clause AND ISC))")
        self.assertEqual(
            tree,
            AndNode(
                (
                    LicenseNode("MIT"),
                    OrNode(
                        (
                            LicenseNode("GPL-2.0-only"),
                            AndNode((LicenseNode("BSD-3-Clause"), LicenseNode("ISC"))),
                        )
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithNode(LicenseNode("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_before_and(self) -> None:
        tree = parseSpdxExpression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            tree,
            AndNode(
                (
                    WithNode(LicenseNode("Apache-2.0"), "LLVM-exception"),
                    LicenseNode("MIT"),
                )
            ),
        )

    def test_whitespace_is_free_form(self) -> None:
        self.assertEqual(parseSpdxExpression("  ( MIT )  "), LicenseNode("MIT"))


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_blank_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_dangling_operator_rejected(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unknown_operator_rejected(self) -> None:
        for value in ("MIT XOR ISC", "MIT and ISC", "MIT NOT ISC", "MIT + ISC"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_with_without_exception_rejected(self) -> None:
        for value in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_two_licenses_without_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT ISC")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT; ISC")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_allowed(self) -> None:
        self.assertEqual(evaluateExpression("MIT", POLICY), ALLOWED)

    def test_single_denied_review_unlisted(self) -> None:
        self.assertEqual(evaluateExpression("AGPL-3.0-only", POLICY), DENIED)
        self.assertEqual(evaluateExpression("GPL-3.0-only", POLICY), REVIEW)
        self.assertEqual(evaluateExpression("WTFPL", POLICY), UNLISTED)

    def test_or_passes_when_one_branch_allowed(self) -> None:
        self.assertEqual(evaluateExpression("AGPL-3.0-only OR MIT", POLICY), ALLOWED)

    def test_and_fails_when_one_branch_denied(self) -> None:
        self.assertEqual(evaluateExpression("MIT AND AGPL-3.0-only", POLICY), DENIED)

    def test_and_with_unlisted_is_unlisted(self) -> None:
        self.assertEqual(evaluateExpression("MIT AND WTFPL", POLICY), UNLISTED)

    def test_nested_precedence_decision(self) -> None:
        # Apache-2.0 AND BSD-3-Clause is allowed, so the OR is allowed even
        # though the GPL branch alone would need review.
        self.assertEqual(
            evaluateExpression("GPL-3.0-only OR Apache-2.0 AND BSD-3-Clause", POLICY), ALLOWED
        )
        # Parentheses force the AND over GPL, so the result needs review.
        self.assertEqual(
            evaluateExpression("(GPL-3.0-only OR MIT) AND GPL-2.0-only", POLICY), REVIEW
        )

    def test_with_exception_evaluates_license_part(self) -> None:
        self.assertEqual(
            evaluateExpression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY), REVIEW
        )
        self.assertEqual(evaluateExpression("MIT WITH LLVM-exception", POLICY), ALLOWED)

    def test_deny_beats_copyleft_and_allow(self) -> None:
        policy = {"allow": ["X"], "deny": ["X"], "copyleft": ["X"]}
        self.assertEqual(evaluateExpression("X", policy), DENIED)

    def test_copyleft_beats_allow(self) -> None:
        policy = {"allow": ["X"], "copyleft": ["X"]}
        self.assertEqual(evaluateExpression("X", policy), REVIEW)

    def test_empty_policy_leaves_everything_unlisted(self) -> None:
        self.assertEqual(evaluateExpression("MIT", {}), UNLISTED)

    def test_bad_policy_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", ["MIT"])
        with self.assertRaises(ValueError):
            evaluateExpression("MIT", {"allowed": ["MIT"]})
        with self.assertRaises(ValueError):
            evaluateExpression("MIT", {"allow": "MIT"})
        with self.assertRaises(ValueError):
            evaluateExpression("MIT", {"allow": [""]})


class TestEvaluateComponents(unittest.TestCase):
    def test_per_component_decisions(self) -> None:
        components = [
            {"name": "web", "license": "MIT OR GPL-3.0-only"},
            {"name": "db", "license": "AGPL-3.0-only"},
            {"name": "ui", "license": "GPL-3.0-only"},
            {"name": "misc", "license": "WTFPL"},
        ]
        decisions = evaluateComponents(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["web", "db", "ui", "misc"])
        self.assertEqual(
            [d.status for d in decisions], [ALLOWED, DENIED, REVIEW, UNLISTED]
        )

    def test_decision_fields(self) -> None:
        (decision,) = evaluateComponents(
            [{"name": "core", "license": " Apache-2.0 AND MIT "}], POLICY
        )
        self.assertEqual(decision.name, "core")
        self.assertEqual(decision.expression, "Apache-2.0 AND MIT")
        self.assertEqual(decision.status, ALLOWED)
        self.assertEqual(decision.licenses, ("Apache-2.0", "MIT"))
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "core",
                "expression": "Apache-2.0 AND MIT",
                "status": ALLOWED,
                "licenses": ["Apache-2.0", "MIT"],
                "reason": "expression satisfied by allowed license(s): Apache-2.0, MIT",
            },
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluateComponents([], POLICY), [])

    def test_tuple_inventory_accepted(self) -> None:
        decisions = evaluateComponents(({"name": "a", "license": "MIT"},), POLICY)
        self.assertEqual([d.status for d in decisions], [ALLOWED])

    def test_with_exception_licenses_exclude_exception(self) -> None:
        (decision,) = evaluateComponents(
            [{"name": "a", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}], POLICY
        )
        self.assertEqual(decision.licenses, ("GPL-2.0-only",))
        self.assertEqual(decision.status, REVIEW)

    def test_malformed_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponents({"name": "a"}, POLICY)
        with self.assertRaises(ValueError):
            evaluateComponents(["a"], POLICY)
        with self.assertRaises(ValueError):
            evaluateComponents([{"name": " ", "license": "MIT"}], POLICY)
        with self.assertRaises(ValueError):
            evaluateComponents([{"name": "a"}], POLICY)
        with self.assertRaises(SpdxSyntaxError):
            evaluateComponents([{"name": "a", "license": "MIT OR"}], POLICY)

    def test_to_dict_has_list_licenses(self) -> None:
        (decision,) = evaluateComponents([{"name": "a", "license": "MIT"}], POLICY)
        self.assertEqual(decision.to_dict()["licenses"], ["MIT"])


if __name__ == "__main__":
    unittest.main()
