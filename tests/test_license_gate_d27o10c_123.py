import unittest

from repo_ready.license_gate_d27o10c_123 import (
    STATUS_BLOCKED,
    STATUS_INVALID,
    STATUS_PASS,
    STATUS_REVIEW,
    AndNode,
    LicenseRef,
    OrNode,
    SpdxSyntaxError,
    WithNode,
    evaluateComponentPolicy,
    evaluateSpdxExpression,
    licenseIds,
    parseSpdxExpression,
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.operands[0], LicenseRef("MIT"))
        self.assertIsInstance(node.operands[1], AndNode)
        self.assertEqual(
            node.operands[1].operands,
            (LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parseSpdxExpression("(MIT OR ISC) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.operands[0], OrNode)
        self.assertEqual(node.operands[1], LicenseRef("BSD-3-Clause"))

    def test_nested_parentheses(self) -> None:
        node = parseSpdxExpression("((MIT))")
        self.assertEqual(node, LicenseRef("MIT"))

    def test_with_exception(self) -> None:
        node = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, WithNode(LicenseRef("GPL-2.0-only", "Classpath-exception-2.0")))
        self.assertEqual(node.license_id, "GPL-2.0-only")
        self.assertEqual(node.exception, "Classpath-exception-2.0")

    def test_with_inside_or(self) -> None:
        node = parseSpdxExpression("MIT OR GPL-2.0 WITH GCC-exception-3.1")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.operands[1], WithNode(LicenseRef("GPL-2.0", "GCC-exception-3.1")))

    def test_or_later_suffix_is_kept_in_id(self) -> None:
        self.assertEqual(parseSpdxExpression("GPL-2.0+"), LicenseRef("GPL-2.0+"))

    def test_license_ids_collects_all_ids(self) -> None:
        node = parseSpdxExpression("(MIT OR GPL-3.0) AND ISC WITH Foo-exc")
        self.assertEqual(licenseIds(node), frozenset({"MIT", "GPL-3.0", "ISC"}))

    def test_surrounding_whitespace_is_allowed(self) -> None:
        self.assertEqual(parseSpdxExpression("  MIT  "), LicenseRef("MIT"))


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_empty_and_blank_rejected(self) -> None:
        for value in ("", "   ", "\t\n"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unbalanced_parentheses(self) -> None:
        for value in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_dangling_operator(self) -> None:
        for value in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC", "AND"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_unknown_operator_is_rejected(self) -> None:
        for value in ("MIT XOR ISC", "MIT and ISC", "MIT NOT ISC", "MIT || ISC"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_with_without_exception_rejected(self) -> None:
        for value in ("GPL-2.0 WITH", "GPL-2.0 WITH AND MIT", "GPL-2.0 WITH (MIT)"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_invalid_characters_rejected(self) -> None:
        for value in ("MIT;ISC", "MIT & ISC", "MIT,ISC"):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(value)

    def test_syntax_error_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parseSpdxExpression("")


class TestEvaluation(unittest.TestCase):
    def test_single_license_allowed(self) -> None:
        self.assertTrue(evaluateSpdxExpression("MIT", {"MIT"}))
        self.assertFalse(evaluateSpdxExpression("MIT", {"ISC"}))

    def test_and_requires_all(self) -> None:
        self.assertTrue(evaluateSpdxExpression("MIT AND ISC", {"MIT", "ISC"}))
        self.assertFalse(evaluateSpdxExpression("MIT AND ISC", {"MIT"}))

    def test_or_requires_one(self) -> None:
        self.assertTrue(evaluateSpdxExpression("MIT OR GPL-3.0", {"GPL-3.0"}))
        self.assertFalse(evaluateSpdxExpression("MIT OR GPL-3.0", {"ISC"}))

    def test_nested_and_or_precedence(self) -> None:
        # MIT OR (GPL AND ISC): only ISC allowed -> MIT unavailable, GPL missing.
        self.assertFalse(evaluateSpdxExpression("MIT OR GPL-3.0 AND ISC", {"ISC"}))
        # MIT allowed alone satisfies the OR branch.
        self.assertTrue(evaluateSpdxExpression("MIT OR GPL-3.0 AND ISC", {"MIT"}))
        # Parentheses change the meaning: (MIT OR GPL) AND ISC needs ISC.
        self.assertFalse(evaluateSpdxExpression("(MIT OR GPL-3.0) AND ISC", {"MIT"}))
        self.assertTrue(evaluateSpdxExpression("(MIT OR GPL-3.0) AND ISC", {"MIT", "ISC"}))

    def test_with_exception_counts_by_license_id(self) -> None:
        self.assertTrue(
            evaluateSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"})
        )
        self.assertFalse(evaluateSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0", set()))

    def test_allowed_entries_are_trimmed(self) -> None:
        self.assertTrue(evaluateSpdxExpression("MIT", [" MIT "]))

    def test_allowed_invalid_types_raise(self) -> None:
        for allowed in ("MIT", None, [""], [3], {"MIT": 1}):
            with self.subTest(allowed=allowed):
                with self.assertRaises(TypeError):
                    evaluateSpdxExpression("MIT", allowed)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluateSpdxExpression("MIT AND", {"MIT"})


class TestComponentPolicy(unittest.TestCase):
    def test_allowlist_pass_and_fail(self) -> None:
        decisions = evaluateComponentPolicy(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "left-pad", "license": "WTFPL"},
            ],
            allowlist={"Apache-2.0", "MIT"},
        )
        self.assertEqual(decisions[0].status, STATUS_PASS)
        self.assertEqual(decisions[1].status, STATUS_BLOCKED)
        self.assertEqual(
            decisions[1].reasons, ("expression is not satisfied by the allowlist",)
        )

    def test_denylist_blocks_only_unavoidable_licenses(self) -> None:
        decisions = evaluateComponentPolicy(
            [
                {"name": "a", "license": "MIT OR GPL-3.0"},
                {"name": "b", "license": "MIT AND GPL-3.0"},
                {"name": "c", "license": "GPL-3.0"},
            ],
            denylist={"GPL-3.0"},
        )
        # Denial is not avoidable only for "b" and "c"; "a" still names GPL-3.0,
        # so the copyleft review applies to it instead of a denial.
        self.assertEqual(decisions[0].status, STATUS_REVIEW)
        self.assertEqual(decisions[1].status, STATUS_BLOCKED)
        self.assertEqual(decisions[2].status, STATUS_BLOCKED)

    def test_copyleft_requires_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "lib", "license": "LGPL-2.1-only"}, {"name": "x", "license": "MIT"}]
        )
        self.assertEqual(decisions[0].status, STATUS_REVIEW)
        self.assertEqual(decisions[0].reasons, ("copyleft license requires review: LGPL-2.1-only",))
        self.assertEqual(decisions[1].status, STATUS_PASS)

    def test_blocked_takes_precedence_over_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "lib", "license": "GPL-3.0"}], allowlist={"MIT"}
        )
        self.assertEqual(decisions[0].status, STATUS_BLOCKED)

    def test_or_with_permissive_option_avoids_copyleft_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "lib", "license": "MIT OR GPL-3.0"}]
        )
        self.assertEqual(decisions[0].status, STATUS_REVIEW)

    def test_empty_allowlist_blocks_every_component(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "a", "license": "MIT"}], allowlist=set()
        )
        self.assertEqual(decisions[0].status, STATUS_BLOCKED)

    def test_denied_license_under_with_exception_is_blocked(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "a", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}],
            denylist={"GPL-2.0-only"},
        )
        self.assertEqual(decisions[0].status, STATUS_BLOCKED)

    def test_allowlisted_copyleft_still_requires_review(self) -> None:
        decisions = evaluateComponentPolicy(
            [{"name": "a", "license": "LGPL-2.1-only"}], allowlist={"LGPL-2.1-only"}
        )
        self.assertEqual(decisions[0].status, STATUS_REVIEW)

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluateComponentPolicy([]), [])

    def test_no_policy_passes_permissive(self) -> None:
        decisions = evaluateComponentPolicy(({"name": "a", "license": "ISC"},))
        self.assertEqual(decisions[0].status, STATUS_PASS)
        self.assertEqual(decisions[0].reasons, ("all policies satisfied",))

    def test_malformed_expression_is_invalid(self) -> None:
        decisions = evaluateComponentPolicy([{"name": "a", "license": "MIT XOR ISC"}])
        self.assertEqual(decisions[0].status, STATUS_INVALID)
        self.assertEqual(decisions[0].expression, "MIT XOR ISC")

    def test_malformed_records_are_invalid(self) -> None:
        decisions = evaluateComponentPolicy(
            [
                "not-a-mapping",
                {"license": "MIT"},
                {"name": "  ", "license": "MIT"},
                {"name": "b"},
                {"name": "c", "license": 5},
            ]
        )
        self.assertEqual([d.status for d in decisions], [STATUS_INVALID] * 5)
        self.assertEqual(decisions[0].name, "components[0]")
        self.assertEqual(decisions[1].name, "components[1]")
        self.assertEqual(decisions[3].reasons, ("license must be a string",))

    def test_decision_to_dict(self) -> None:
        decision = evaluateComponentPolicy([{"name": "a", "license": "MIT"}])[0]
        self.assertEqual(
            decision.to_dict(),
            {"name": "a", "expression": "MIT", "status": STATUS_PASS, "reasons": ["all policies satisfied"]},
        )

    def test_invalid_policy_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponentPolicy({"name": "a"})
        with self.assertRaises(TypeError):
            evaluateComponentPolicy([], allowlist="MIT")
        with self.assertRaises(TypeError):
            evaluateComponentPolicy([], denylist=[""])


if __name__ == "__main__":
    unittest.main()
