import unittest

from repo_ready.license_gate_d25o4_073 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    Term,
    gate_inventory,
    gate_passes,
    parse_expression,
    satisfies,
)


def _component(name, license_expr):
    return {"name": name, "license": license_expr}


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), Term("MIT"))

    def test_license_id_with_plus_and_dots(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), Term("GPL-2.0+"))

    def test_with_exception_binds_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            Term("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(Term("MIT"), And(Term("Apache-2.0"), Term("BSD-3-Clause"))),
        )

    def test_and_chain_is_left_associative(self) -> None:
        node = parse_expression("A AND B AND C")
        self.assertEqual(node, And(And(Term("A"), Term("B")), Term("C")))

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(Or(Term("MIT"), Term("Apache-2.0")), Term("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((A))")
        self.assertEqual(node, Term("A"))

    def test_with_inside_and_or(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(Term("GPL-2.0-only", "Classpath-exception-2.0"), Term("MIT")),
        )

    def test_whitespace_is_flexible(self) -> None:
        self.assertEqual(parse_expression("  (MIT\tOR\nBSD-3-Clause)  "), Or(Term("MIT"), Term("BSD-3-Clause")))

    def test_term_key(self) -> None:
        self.assertEqual(Term("MIT").key, "MIT")
        self.assertEqual(Term("GPL-2.0-only", "Classpath-exception-2.0").key, "GPL-2.0-only WITH Classpath-exception-2.0")


class TestSyntaxErrors(unittest.TestCase):
    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_empty_and_blank(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR BSD-3-Clause", "MIT and BSD-3-Clause", "MIT NOT BSD"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_needs_exception_id(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT", "GPL-2.0-only WITH (MIT)"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT BSD-3-Clause")

    def test_invalid_characters(self) -> None:
        for text in ("MIT;", "MIT,BSD", "MIT@", "-MIT"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_or_and_precedence_evaluation(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertTrue(satisfies(node, lambda term: term.license_id == "MIT"))
        self.assertFalse(satisfies(node, lambda term: term.license_id == "Apache-2.0"))
        self.assertTrue(
            satisfies(node, lambda term: term.license_id in ("Apache-2.0", "BSD-3-Clause"))
        )

    def test_parentheses_change_result(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertFalse(satisfies(node, lambda term: term.license_id == "MIT"))
        self.assertTrue(satisfies(node, lambda term: term.license_id in ("MIT", "BSD-3-Clause")))


class TestPolicyClassify(unittest.TestCase):
    def test_no_allowlist_allows_everything_not_listed(self) -> None:
        policy = LicensePolicy()
        self.assertEqual(policy.classify(Term("MIT")), ALLOW)

    def test_allowlist_restricts(self) -> None:
        policy = LicensePolicy.build(allowlist=["MIT", "BSD-3-Clause"])
        self.assertEqual(policy.classify(Term("MIT")), ALLOW)
        self.assertEqual(policy.classify(Term("Apache-2.0")), DENY)

    def test_empty_allowlist_denies_everything(self) -> None:
        policy = LicensePolicy.build(allowlist=[])
        self.assertEqual(policy.classify(Term("MIT")), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.build(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(policy.classify(Term("MIT")), DENY)

    def test_copyleft_needs_review(self) -> None:
        policy = LicensePolicy.build(copyleft=["GPL-3.0-only"])
        self.assertEqual(policy.classify(Term("GPL-3.0-only")), REVIEW)

    def test_exact_term_entry_matches_only_that_exception(self) -> None:
        policy = LicensePolicy.build(
            allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"]
        )
        self.assertEqual(policy.classify(Term("GPL-2.0-only", "Classpath-exception-2.0")), ALLOW)
        self.assertEqual(policy.classify(Term("GPL-2.0-only")), DENY)

    def test_license_id_entry_matches_with_exception(self) -> None:
        policy = LicensePolicy.build(denylist=["GPL-2.0-only"])
        self.assertEqual(policy.classify(Term("GPL-2.0-only", "Classpath-exception-2.0")), DENY)

    def test_build_rejects_bad_entries(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy.build(allowlist="MIT")
        with self.assertRaises(ValueError):
            LicensePolicy.build(allowlist=[""])
        with self.assertRaises(ValueError):
            LicensePolicy.build(denylist=["MIT OR BSD-3-Clause"])
        with self.assertRaises(ValueError):
            LicensePolicy.build(copyleft=[3])
        with self.assertRaises(SpdxSyntaxError):
            LicensePolicy.build(denylist=["MIT AND"])


class TestInventoryGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy.build(
            allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
            denylist=["AGPL-3.0-only"],
            copyleft=["GPL-2.0-only", "LGPL-3.0-only"],
        )

    def test_allowed_component(self) -> None:
        decisions = gate_inventory([_component("left-pad", "MIT")], self.policy)
        self.assertEqual(len(decisions), 1)
        self.assertEqual(decisions[0].name, "left-pad")
        self.assertEqual(decisions[0].expression, "MIT")
        self.assertEqual(decisions[0].decision, ALLOW)
        self.assertEqual(decisions[0].reasons, ())

    def test_denied_component(self) -> None:
        decisions = gate_inventory([_component("dbx", "AGPL-3.0-only")], self.policy)
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(
            decisions[0].reasons,
            ("AGPL-3.0-only is denylisted or not on the allowlist",),
        )

    def test_unlisted_license_is_denied(self) -> None:
        decisions = gate_inventory([_component("x", "EPL-2.0")], self.policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_copyleft_needs_review(self) -> None:
        decisions = gate_inventory([_component("y", "GPL-2.0-only")], self.policy)
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reasons, ("GPL-2.0-only is copyleft and needs review",))

    def test_or_takes_best_status(self) -> None:
        decisions = gate_inventory([_component("z", "GPL-2.0-only OR MIT")], self.policy)
        self.assertEqual(decisions[0].decision, ALLOW)
        self.assertEqual(decisions[0].reasons, ())

    def test_and_takes_worst_status(self) -> None:
        decisions = gate_inventory([_component("z", "MIT AND GPL-2.0-only")], self.policy)
        self.assertEqual(decisions[0].decision, REVIEW)
        self.assertEqual(decisions[0].reasons, ("GPL-2.0-only is copyleft and needs review",))

    def test_and_with_denied_term_is_denied(self) -> None:
        decisions = gate_inventory([_component("z", "MIT AND AGPL-3.0-only")], self.policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_or_of_denied_terms_is_denied_with_both_reasons(self) -> None:
        decisions = gate_inventory([_component("z", "EPL-2.0 OR AGPL-3.0-only")], self.policy)
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(
            decisions[0].reasons,
            (
                "EPL-2.0 is denylisted or not on the allowlist",
                "AGPL-3.0-only is denylisted or not on the allowlist",
            ),
        )

    def test_parentheses_in_policy_evaluation(self) -> None:
        decisions = gate_inventory([_component("p", "(EPL-2.0 OR MIT) AND Apache-2.0")], self.policy)
        self.assertEqual(decisions[0].decision, ALLOW)
        decisions = gate_inventory([_component("p", "(EPL-2.0 OR LGPL-3.0-only) AND MIT")], self.policy)
        self.assertEqual(decisions[0].decision, REVIEW)

    def test_with_exception_policy(self) -> None:
        # The bare id is copyleft, and copyleft review takes precedence over the allowlist.
        decisions = gate_inventory(
            [_component("c", "GPL-2.0-only WITH Classpath-exception-2.0")], self.policy
        )
        self.assertEqual(decisions[0].decision, REVIEW)
        # A bare license id on the allowlist also covers its exception-qualified forms.
        decisions = gate_inventory(
            [_component("d", "Apache-2.0 WITH LLVM-exception")], self.policy
        )
        self.assertEqual(decisions[0].decision, ALLOW)
        # An exception-qualified allowlist entry does not cover the bare id.
        policy = LicensePolicy.build(allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"])
        decisions = gate_inventory([_component("e", "GPL-2.0-only")], policy)
        self.assertEqual(decisions[0].decision, DENY)

    def test_malformed_expression_is_denied_not_raised(self) -> None:
        decisions = gate_inventory([_component("bad", "MIT XOR BSD")], self.policy)
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].expression, "MIT XOR BSD")
        self.assertTrue(decisions[0].reasons[0].startswith("malformed expression:"))

    def test_malformed_component_is_denied(self) -> None:
        cases = [
            ("not a mapping", "component must"),
            ({"name": "", "license": "MIT"}, "name must"),
            ({"name": "x"}, "license must"),
            ({"name": "x", "license": None}, "license must"),
        ]
        for record, expected in cases:
            with self.subTest(record=record):
                decision = gate_inventory([record], self.policy)[0]
                self.assertEqual(decision.decision, DENY)
                self.assertIn(expected, decision.reasons[0])

    def test_decisions_keep_input_order(self) -> None:
        inventory = [
            _component("a", "MIT"),
            _component("b", "AGPL-3.0-only"),
            _component("c", "GPL-2.0-only"),
        ]
        decisions = gate_inventory(inventory, self.policy)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, REVIEW])

    def test_gate_passes_only_when_all_allowed(self) -> None:
        self.assertTrue(gate_passes(gate_inventory([_component("a", "MIT")], self.policy)))
        self.assertFalse(
            gate_passes(
                gate_inventory([_component("a", "MIT"), _component("b", "GPL-2.0-only")], self.policy)
            )
        )
        self.assertFalse(gate_passes(gate_inventory([_component("b", "AGPL-3.0-only")], self.policy)))

    def test_empty_inventory_passes(self) -> None:
        decisions = gate_inventory([], self.policy)
        self.assertEqual(decisions, [])
        self.assertTrue(gate_passes(decisions))

    def test_to_dict(self) -> None:
        decision = gate_inventory([_component("b", "GPL-2.0-only")], self.policy)[0]
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "b",
                "expression": "GPL-2.0-only",
                "decision": REVIEW,
                "reasons": ["GPL-2.0-only is copyleft and needs review"],
            },
        )

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            gate_inventory({"name": "x"}, self.policy)
        with self.assertRaises(TypeError):
            gate_inventory([], "policy")


if __name__ == "__main__":
    unittest.main()
