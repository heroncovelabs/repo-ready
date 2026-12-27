import unittest

from repo_ready.license_gate_d27o9a_085 import (
    ALLOWED,
    DENIED,
    INVALID,
    REVIEW,
    AndExpr,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    SpdxSyntaxError,
    WithException,
    evaluateExpression,
    evaluateInventory,
    parseExpression,
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parseExpression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # "A OR B AND C" must read as "A OR (B AND C)".
        self.assertEqual(
            parseExpression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpr(LicenseRef("MIT"), AndExpr(LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parseExpression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndExpr(OrExpr(LicenseRef("MIT"), LicenseRef("Apache-2.0")), LicenseRef("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parseExpression("((MIT))"),
            LicenseRef("MIT"),
        )
        self.assertEqual(
            parseExpression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpr(
                LicenseRef("MIT"),
                OrExpr(LicenseRef("BSD-3-Clause"), AndExpr(LicenseRef("ISC"), LicenseRef("Zlib"))),
            ),
        )

    def test_with_exception_binds_to_its_license(self) -> None:
        self.assertEqual(
            parseExpression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            OrExpr(WithException("GPL-2.0-only", "Classpath-exception-2.0"), LicenseRef("MIT")),
        )

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(parseExpression("MIT or ISC"), OrExpr(LicenseRef("MIT"), LicenseRef("ISC")))
        self.assertEqual(parseExpression("MIT and ISC"), AndExpr(LicenseRef("MIT"), LicenseRef("ISC")))

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(parseExpression("  (MIT\tAND   ISC)  "), AndExpr(LicenseRef("MIT"), LicenseRef("ISC")))

    def test_same_operator_is_left_associative(self) -> None:
        self.assertEqual(
            parseExpression("A OR B OR C"),
            OrExpr(OrExpr(LicenseRef("A"), LicenseRef("B")), LicenseRef("C")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_non_string_raises_type_error(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parseExpression(value)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT WITH"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_unknown_operator_fails_closed(self) -> None:
        for text in ("MIT XOR ISC", "MIT NOT ISC", "MIT && ISC"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "MIT OR ISC)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_empty_group(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("()")

    def test_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("MIT ISC")

    def test_with_needs_exception_identifier(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("GPL-2.0-only WITH AND MIT")

    def test_with_after_parenthesised_group_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseExpression("(MIT) WITH Classpath-exception-2.0")

    def test_invalid_identifier_characters(self) -> None:
        for text in ("MIT!", "M@T", "GPL/2"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseExpression(text)

    def test_syntax_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertTrue(evaluateExpression("MIT", ["MIT"]))
        self.assertFalse(evaluateExpression("MIT", ["ISC"]))

    def test_and_needs_both(self) -> None:
        self.assertTrue(evaluateExpression("MIT AND ISC", ["MIT", "ISC"]))
        self.assertFalse(evaluateExpression("MIT AND ISC", ["MIT"]))

    def test_or_needs_one(self) -> None:
        self.assertTrue(evaluateExpression("MIT OR ISC", ["ISC"]))
        self.assertFalse(evaluateExpression("MIT OR ISC", ["BSD-3-Clause"]))

    def test_nested_precedence_in_evaluation(self) -> None:
        # "MIT OR ISC AND Zlib" is "MIT OR (ISC AND Zlib)": MIT alone passes.
        self.assertTrue(evaluateExpression("MIT OR ISC AND Zlib", ["MIT"]))
        # "(MIT OR ISC) AND Zlib" needs Zlib in every case.
        self.assertFalse(evaluateExpression("(MIT OR ISC) AND Zlib", ["MIT"]))
        self.assertTrue(evaluateExpression("(MIT OR ISC) AND Zlib", ["ISC", "Zlib"]))

    def test_with_term_judged_by_license(self) -> None:
        self.assertTrue(evaluateExpression("GPL-2.0-only WITH Classpath-exception-2.0", ["GPL-2.0-only"]))
        self.assertFalse(evaluateExpression("GPL-2.0-only WITH Classpath-exception-2.0", ["MIT"]))

    def test_empty_allowed_set_denies_everything(self) -> None:
        self.assertFalse(evaluateExpression("MIT", []))

    def test_bad_allowed_entries_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", "MIT")
        with self.assertRaises(TypeError):
            evaluateExpression("MIT", ["MIT", 3])

    def test_bad_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluateExpression("MIT XOR ISC", ["MIT"])


class TestPolicyDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only"}),
            denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
        )

    def _status(self, license_text: str) -> str:
        result = evaluateInventory([{"name": "pkg", "license": license_text}], self.policy)
        return result.decisions[0].status

    def test_allowlisted_license_is_allowed(self) -> None:
        self.assertEqual(self._status("MIT"), ALLOWED)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(self._status("ISC"), DENIED)

    def test_denylisted_license_is_denied(self) -> None:
        self.assertEqual(self._status("AGPL-3.0-only"), DENIED)

    def test_or_with_allowed_branch_is_allowed(self) -> None:
        self.assertEqual(self._status("ISC OR MIT"), ALLOWED)

    def test_or_with_only_denied_branches_is_denied(self) -> None:
        self.assertEqual(self._status("ISC OR SSPL-1.0"), DENIED)

    def test_and_with_denied_term_is_denied(self) -> None:
        self.assertEqual(self._status("MIT AND SSPL-1.0"), DENIED)

    def test_and_with_unlisted_term_is_denied(self) -> None:
        self.assertEqual(self._status("MIT AND ISC"), DENIED)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only"), REVIEW)

    def test_copyleft_or_permissive_is_allowed(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only OR MIT"), ALLOWED)

    def test_copyleft_and_permissive_needs_review(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only AND MIT"), REVIEW)

    def test_invalid_expression_is_invalid(self) -> None:
        self.assertEqual(self._status("MIT XOR ISC"), INVALID)

    def test_decision_carries_reason_and_license(self) -> None:
        result = evaluateInventory([{"name": "left-pad", "license": "ISC"}], self.policy)
        decision = result.decisions[0]
        self.assertEqual(decision.name, "left-pad")
        self.assertEqual(decision.license, "ISC")
        self.assertEqual(decision.reason, "not satisfied by allowlist")


class TestInventory(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(allowlist=frozenset({"MIT", "ISC"}), denylist=frozenset({"SSPL-1.0"}))

    def test_all_allowed_passes(self) -> None:
        components = [{"name": "a", "license": "MIT"}, {"name": "b", "license": "ISC OR MIT"}]
        result = evaluateInventory(components, self.policy)
        self.assertTrue(result.passed)
        self.assertEqual([d.name for d in result.decisions], ["a", "b"])

    def test_one_denied_component_fails_gate(self) -> None:
        components = [{"name": "a", "license": "MIT"}, {"name": "b", "license": "SSPL-1.0"}]
        result = evaluateInventory(components, self.policy)
        self.assertFalse(result.passed)
        self.assertEqual([d.name for d in result.by_status(DENIED)], ["b"])
        self.assertEqual([d.name for d in result.by_status(ALLOWED)], ["a"])

    def test_empty_inventory_does_not_pass(self) -> None:
        result = evaluateInventory([], self.policy)
        self.assertEqual(result.decisions, ())
        self.assertFalse(result.passed)

    def test_malformed_component_is_invalid_not_raised(self) -> None:
        components = ["not-a-mapping", {"license": "MIT"}, {"name": " ", "license": "MIT"}, {"name": "c"}]
        result = evaluateInventory(components, self.policy)
        self.assertEqual([d.status for d in result.decisions], [INVALID] * 4)
        self.assertEqual(result.decisions[0].name, "components[0]")
        self.assertEqual(result.decisions[1].name, "components[1]")
        self.assertFalse(result.passed)

    def test_to_dict(self) -> None:
        result = evaluateInventory([{"name": "a", "license": "MIT"}], self.policy)
        self.assertEqual(
            result.to_dict(),
            {
                "passed": True,
                "decisions": [{"name": "a", "license": "MIT", "status": ALLOWED, "reason": "satisfied by allowlist"}],
            },
        )

    def test_bad_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            evaluateInventory({"name": "a", "license": "MIT"}, self.policy)
        with self.assertRaises(TypeError):
            evaluateInventory([], {"allowlist": ["MIT"]})

    def test_policy_rejects_non_string_entries(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist=frozenset({3}))


if __name__ == "__main__":
    unittest.main()
