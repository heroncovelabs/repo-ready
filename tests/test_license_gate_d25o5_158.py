import unittest

from repo_ready.license_gate_d25o5_158 import (
    FAIL,
    PASS,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    LicensePolicy,
    OrNode,
    SpdxSyntaxError,
    evaluate_inventory,
    gate_passes,
    parse_spdx_expression,
    spdx_license_ids,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "Zlib"}),
    deny=frozenset({"AGPL-3.0-only"}),
    copyleft=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


def _lic(identifier, exception=None):
    return LicenseNode(identifier, exception)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_spdx_expression("MIT"), _lic("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        tree = parse_spdx_expression("MIT OR Apache-2.0 AND Zlib")
        self.assertEqual(
            tree,
            OrNode((_lic("MIT"), AndNode((_lic("Apache-2.0"), _lic("Zlib"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        # (A OR B) AND C
        tree = parse_spdx_expression("(MIT OR Apache-2.0) AND Zlib")
        self.assertEqual(
            tree,
            AndNode((OrNode((_lic("MIT"), _lic("Apache-2.0"))), _lic("Zlib"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_spdx_expression("MIT AND ((Zlib OR BSD-3-Clause) AND (Apache-2.0 OR GPL-2.0-only))")
        self.assertEqual(
            tree,
            AndNode(
                (
                    _lic("MIT"),
                    AndNode(
                        (
                            OrNode((_lic("Zlib"), _lic("BSD-3-Clause"))),
                            OrNode((_lic("Apache-2.0"), _lic("GPL-2.0-only"))),
                        )
                    ),
                )
            ),
        )

    def test_same_operator_chain_is_flat(self) -> None:
        self.assertEqual(
            parse_spdx_expression("MIT AND Zlib AND BSD-3-Clause"),
            AndNode((_lic("MIT"), _lic("Zlib"), _lic("BSD-3-Clause"))),
        )

    def test_redundant_parentheses_are_transparent(self) -> None:
        self.assertEqual(parse_spdx_expression("((MIT))"), _lic("MIT"))

    def test_extra_whitespace_is_ignored(self) -> None:
        self.assertEqual(
            parse_spdx_expression("  MIT\tOR(Zlib)  "),
            OrNode((_lic("MIT"), _lic("Zlib"))),
        )

    def test_spdx_ids_with_plus_and_dots(self) -> None:
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), _lic("GPL-2.0+"))


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            _lic("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        tree = parse_spdx_expression("MIT AND GPL-2.0-only WITH Bison-exception-2.2")
        self.assertEqual(
            tree,
            AndNode((_lic("MIT"), _lic("GPL-2.0-only", "Bison-exception-2.2"))),
        )

    def test_with_inside_parentheses(self) -> None:
        tree = parse_spdx_expression("(GPL-2.0-only WITH Font-exception-2.0) OR MIT")
        self.assertEqual(
            tree,
            OrNode((_lic("GPL-2.0-only", "Font-exception-2.0"), _lic("MIT"))),
        )

    def test_ids_helper_drops_exceptions(self) -> None:
        self.assertEqual(
            spdx_license_ids("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            ("GPL-2.0-only", "MIT"),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_expressions(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_unknown_lower_case_operator(self) -> None:
        for text in ("MIT and Zlib", "MIT or Zlib", "MIT with Zlib"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_unknown_word_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("MIT XOR Zlib")

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR Zlib)", "MIT OR Zlib)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_empty_parentheses(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("()")

    def test_with_without_exception_id(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "GPL-2.0-only WITH (MIT)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_with_after_compound_expression(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("(MIT OR Zlib) WITH Classpath-exception-2.0")

    def test_double_with(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("GPL-2.0-only WITH A-exception WITH B-exception")

    def test_invalid_identifier_characters(self) -> None:
        for text in ("MIT;", "M!T", "MIT,Zlib", "-MIT"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_two_ids_without_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression("MIT Zlib")

    def test_non_string_expression_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_excessive_nesting_is_rejected(self) -> None:
        text = "(" * 100 + "MIT" + ")" * 100
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx_expression(text)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestPolicyClassify(unittest.TestCase):
    def test_each_list_maps_to_its_decision(self) -> None:
        self.assertEqual(POLICY.classify("MIT"), PASS)
        self.assertEqual(POLICY.classify("GPL-2.0-only"), REVIEW)
        self.assertEqual(POLICY.classify("AGPL-3.0-only"), FAIL)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(POLICY.classify("Proprietary-1.0"), FAIL)

    def test_matching_ignores_case(self) -> None:
        self.assertEqual(POLICY.classify("mit"), PASS)
        self.assertEqual(POLICY.classify("agpl-3.0-ONLY"), FAIL)

    def test_deny_beats_allow_and_copyleft(self) -> None:
        policy = LicensePolicy(allow={"X"}, copyleft={"X"}, deny={"X"})
        self.assertEqual(policy.classify("X"), FAIL)

    def test_copyleft_beats_allow(self) -> None:
        policy = LicensePolicy(allow={"X"}, copyleft={"X"})
        self.assertEqual(policy.classify("X"), REVIEW)

    def test_empty_policy_fails_everything(self) -> None:
        self.assertEqual(LicensePolicy().classify("MIT"), FAIL)

    def test_invalid_policy_entries_raise(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allow={""})
        with self.assertRaises(ValueError):
            LicensePolicy(deny={3})
        with self.assertRaises(TypeError):
            LicensePolicy(allow="MIT")  # type: ignore[arg-type]


class TestExpressionDecisions(unittest.TestCase):
    def _decide(self, expression):
        result = evaluate_inventory([{"name": "pkg", "license": expression}], POLICY)
        return result[0].decision

    def test_and_takes_worst_operand(self) -> None:
        self.assertEqual(self._decide("MIT AND Zlib"), PASS)
        self.assertEqual(self._decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self._decide("MIT AND AGPL-3.0-only"), FAIL)

    def test_or_takes_best_operand(self) -> None:
        self.assertEqual(self._decide("GPL-2.0-only OR MIT"), PASS)
        self.assertEqual(self._decide("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)
        self.assertEqual(self._decide("AGPL-3.0-only OR Proprietary-1.0"), FAIL)

    def test_precedence_in_decision(self) -> None:
        # MIT OR (AGPL AND Zlib): MIT alone satisfies the OR.
        self.assertEqual(self._decide("MIT OR AGPL-3.0-only AND Zlib"), PASS)
        # (MIT OR AGPL) AND GPL: the AND takes the review from GPL.
        self.assertEqual(self._decide("(MIT OR AGPL-3.0-only) AND GPL-2.0-only"), REVIEW)
        # (MIT AND AGPL) OR Zlib: the OR side with Zlib passes.
        self.assertEqual(self._decide("(MIT AND AGPL-3.0-only) OR Zlib"), PASS)
        # (MIT AND AGPL) OR GPL: best is review.
        self.assertEqual(self._decide("(MIT AND AGPL-3.0-only) OR GPL-2.0-only"), REVIEW)

    def test_with_exception_is_judged_on_license_id(self) -> None:
        self.assertEqual(self._decide("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        self.assertEqual(self._decide("MIT WITH Some-exception"), PASS)
        self.assertEqual(self._decide("AGPL-3.0-only WITH Some-exception"), FAIL)


class TestEvaluateInventory(unittest.TestCase):
    def test_per_component_decisions_keep_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "GPL-2.0-only"},
            {"name": "gamma", "license": "AGPL-3.0-only"},
            {"name": "delta", "license": None},
            {"name": "epsilon", "license": "MIT AND"},
            {"name": "zeta", "license": "Mystery-1.0"},
        ]
        decisions = evaluate_inventory(components, POLICY)
        self.assertEqual(
            decisions,
            [
                ComponentDecision("alpha", "MIT", PASS, "allowed"),
                ComponentDecision("beta", "GPL-2.0-only", REVIEW, "copyleft license needs review"),
                ComponentDecision("gamma", "AGPL-3.0-only", FAIL, "license not allowed"),
                ComponentDecision("delta", None, FAIL, "no license declared"),
                ComponentDecision(
                    "epsilon",
                    "MIT AND",
                    FAIL,
                    "malformed expression: unexpected end of expression",
                ),
                ComponentDecision("zeta", "Mystery-1.0", FAIL, "license not allowed"),
            ],
        )

    def test_blank_license_is_no_license(self) -> None:
        decisions = evaluate_inventory([{"name": "x", "license": "   "}], POLICY)
        self.assertEqual(decisions[0].decision, FAIL)
        self.assertIsNone(decisions[0].expression)

    def test_name_is_stripped(self) -> None:
        decisions = evaluate_inventory([{"name": "  pkg  ", "license": "MIT"}], POLICY)
        self.assertEqual(decisions[0].name, "pkg")

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY), [])

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("alpha", "MIT", PASS, "allowed")
        self.assertEqual(
            decision.to_dict(),
            {"name": "alpha", "expression": "MIT", "decision": PASS, "reason": "allowed"},
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a", "license": "MIT"}, POLICY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_inventory([], "policy")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            evaluate_inventory(["pkg"], POLICY)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"license": "MIT"}], POLICY)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": "  ", "license": "MIT"}], POLICY)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": "a", "license": 5}], POLICY)


class TestGatePasses(unittest.TestCase):
    def test_no_failures_passes(self) -> None:
        decisions = [ComponentDecision("a", "MIT", PASS, "ok"), ComponentDecision("b", "GPL-2.0-only", REVIEW, "r")]
        self.assertTrue(gate_passes(decisions))

    def test_any_failure_blocks(self) -> None:
        decisions = [ComponentDecision("a", "MIT", PASS, "ok"), ComponentDecision("b", None, FAIL, "no")]
        self.assertFalse(gate_passes(decisions))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(gate_passes([]))

    def test_end_to_end_policy_gate(self) -> None:
        clean = evaluate_inventory([{"name": "a", "license": "MIT OR Zlib"}], POLICY)
        blocked = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}], POLICY
        )
        self.assertTrue(gate_passes(clean))
        self.assertFalse(gate_passes(blocked))

    def test_invalid_decisions_raise(self) -> None:
        with self.assertRaises(TypeError):
            gate_passes("pass")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            gate_passes(["pass"])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
