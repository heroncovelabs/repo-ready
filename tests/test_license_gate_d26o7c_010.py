import unittest

from repo_ready.license_gate_d26o7c_010 import (
    ALLOWED,
    DENIED,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    OrNode,
    PolicyError,
    SpdxSyntaxError,
    WithNode,
    evaluate_expression,
    evaluate_gate,
    parse_expression,
)

POLICY = {
    "allow": ["MIT", "Apache-2.0", "BSD-3-Clause"],
    "deny": ["GPL-3.0-only"],
    "copyleft": ["LGPL-2.1-only"],
}


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_plus_suffix_is_part_of_id(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseNode("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrNode(
                (
                    LicenseNode("MIT"),
                    AndNode((LicenseNode("Apache-2.0"), LicenseNode("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            AndNode(
                (
                    OrNode((LicenseNode("MIT"), LicenseNode("Apache-2.0"))),
                    LicenseNode("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT))"),
            LicenseNode("MIT"),
        )

    def test_chained_and_is_flat(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND BSD-3-Clause AND Apache-2.0"),
            AndNode((LicenseNode("MIT"), LicenseNode("BSD-3-Clause"), LicenseNode("Apache-2.0"))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            WithNode(LicenseNode("GPL-2.0-only"), "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0"),
            AndNode(
                (
                    LicenseNode("MIT"),
                    WithNode(LicenseNode("GPL-2.0-only"), "Classpath-exception-2.0"),
                )
            ),
        )


class TestParseSyntaxErrors(unittest.TestCase):
    def test_bad_inputs_raise(self) -> None:
        bad = [
            None,
            "",
            "   ",
            "MIT AND",
            "AND MIT",
            "MIT OR OR GPL-2.0",
            "MIT XOR GPL-2.0",
            "MIT & GPL-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH WITH Classpath-exception-2.0",
            "MIT WITH (GPL-2.0)",
            "MIT WITH GPL-2.0 WITH Classpath-exception-2.0",
            "(MIT WITH GPL-2.0) WITH Classpath-exception-2.0",
            "MIT GPL-2.0",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))

    def test_unknown_operator_raises(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT NOT GPL-3.0-only", "MIT and Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_fails_gate(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_gate([{"name": "pkg", "license": "MIT XOR Apache-2.0"}], POLICY)


class TestEvaluateExpression(unittest.TestCase):
    def test_and_needs_every_operand(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", POLICY), DENIED)

    def test_or_needs_one_operand(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0-only", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("GPL-3.0-only OR Unknown-1.0", POLICY), DENIED)

    def test_and_binds_tighter_than_or_in_evaluation(self) -> None:
        # Parsed as MIT OR (GPL-3.0-only AND LGPL-2.1-only): MIT alone passes.
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0-only AND LGPL-2.1-only", POLICY), ALLOWED)
        # Parsed as (MIT OR GPL-3.0-only) AND LGPL-2.1-only: needs review.
        self.assertEqual(evaluate_expression("(MIT OR GPL-3.0-only) AND LGPL-2.1-only", POLICY), REVIEW)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("LGPL-2.1-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("LGPL-2.1-only OR GPL-3.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY), REVIEW)

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            evaluate_expression("(MIT OR (GPL-3.0-only AND LGPL-2.1-only)) AND Apache-2.0", POLICY),
            ALLOWED,
        )

    def test_with_exception_keeps_license_classification(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH Classpath-exception-2.0", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("LGPL-2.1-only WITH Classpath-exception-2.0", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("GPL-3.0-only WITH Classpath-exception-2.0", POLICY), DENIED)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("WTFPL", POLICY), DENIED)

    def test_empty_policy_denies_everything(self) -> None:
        self.assertEqual(evaluate_expression("MIT", {}), DENIED)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", POLICY)


class TestPolicyValidation(unittest.TestCase):
    def test_policy_must_be_mapping(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", ["MIT"])

    def test_unknown_policy_key(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", {"allowed": ["MIT"]})

    def test_list_must_not_be_a_string(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", {"allow": "MIT"})

    def test_list_entries_must_be_non_empty_strings(self) -> None:
        for allow in ([""], [3], [None]):
            with self.subTest(allow=allow):
                with self.assertRaises(PolicyError):
                    evaluate_expression("MIT", {"allow": allow})

    def test_license_in_two_lists_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", {"allow": ["MIT"], "deny": ["MIT"]})


class TestEvaluateGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "Apache-2.0 OR GPL-3.0-only"},
        ]
        decisions = evaluate_gate(components, POLICY)
        self.assertEqual([decision.status for decision in decisions], [ALLOWED, ALLOWED])
        self.assertTrue(all(decision.status == ALLOWED for decision in decisions))

    def test_per_component_decisions_in_inventory_order(self) -> None:
        components = [
            {"name": "zeta", "license": "GPL-3.0-only"},
            {"name": "alpha", "license": "LGPL-2.1-only"},
            {"name": "mid", "license": "MIT"},
        ]
        decisions = evaluate_gate(components, POLICY)
        self.assertEqual(
            decisions,
            [
                ComponentDecision("zeta", "GPL-3.0-only", DENIED, "denied license(s): GPL-3.0-only"),
                ComponentDecision("alpha", "LGPL-2.1-only", REVIEW, "needs copyleft review"),
                ComponentDecision("mid", "MIT", ALLOWED, "satisfiable with allowed licenses"),
            ],
        )

    def test_allowlist_denylist_and_copyleft_outcomes(self) -> None:
        components = [
            {"name": "allowed-pkg", "license": "Apache-2.0"},
            {"name": "denied-pkg", "license": "GPL-3.0-only"},
            {"name": "review-pkg", "license": "LGPL-2.1-only"},
        ]
        decisions = evaluate_gate(components, POLICY)
        self.assertEqual([d.status for d in decisions], [ALLOWED, DENIED, REVIEW])
        self.assertEqual([d.name for d in decisions], ["allowed-pkg", "denied-pkg", "review-pkg"])

    def test_denied_message_names_denied_licenses(self) -> None:
        decisions = evaluate_gate([{"name": "pkg", "license": "MIT AND GPL-3.0-only"}], POLICY)
        self.assertEqual(decisions[0].status, DENIED)
        self.assertEqual(decisions[0].message, "denied license(s): GPL-3.0-only")

    def test_unlisted_license_gets_unsatisfied_message(self) -> None:
        decisions = evaluate_gate([{"name": "pkg", "license": "WTFPL"}], POLICY)
        self.assertEqual(decisions[0].status, DENIED)
        self.assertEqual(decisions[0].message, "no allowed license satisfies the expression")

    def test_expression_is_stripped_in_decision(self) -> None:
        decisions = evaluate_gate([{"name": " pkg ", "license": "  MIT  "}], POLICY)
        self.assertEqual(decisions[0].name, "pkg")
        self.assertEqual(decisions[0].license, "MIT")

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluate_gate([], POLICY), [])

    def test_tuple_inventory_is_accepted(self) -> None:
        decisions = evaluate_gate(({"name": "pkg", "license": "MIT"},), POLICY)
        self.assertEqual(decisions[0].status, ALLOWED)

    def test_decision_to_dict(self) -> None:
        decision = ComponentDecision("pkg", "MIT", ALLOWED, "satisfiable with allowed licenses")
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "pkg",
                "license": "MIT",
                "status": ALLOWED,
                "message": "satisfiable with allowed licenses",
            },
        )

    def test_inventory_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_gate({"name": "pkg", "license": "MIT"}, POLICY)

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_gate(["MIT"], POLICY)

    def test_component_name_must_be_non_empty(self) -> None:
        for name in ("", "   ", None, 4):
            with self.subTest(name=name):
                with self.assertRaises(PolicyError):
                    evaluate_gate([{"name": name, "license": "MIT"}], POLICY)

    def test_component_license_must_be_string(self) -> None:
        for license_value in (None, ["MIT"], 1):
            with self.subTest(license=license_value):
                with self.assertRaises(PolicyError):
                    evaluate_gate([{"name": "pkg", "license": license_value}], POLICY)

    def test_malformed_component_expression_fails_gate(self) -> None:
        components = [{"name": "ok", "license": "MIT"}, {"name": "bad", "license": "MIT OR"}]
        with self.assertRaises(SpdxSyntaxError):
            evaluate_gate(components, POLICY)


if __name__ == "__main__":
    unittest.main()
