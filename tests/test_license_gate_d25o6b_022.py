import unittest

from repo_ready.license_gate_d25o6b_022 import (
    ALLOWED,
    DENIED,
    REVIEW,
    And,
    ComponentDecision,
    License,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    With,
    evaluate_component,
    evaluate_inventory,
    license_ids,
    parse_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR (B AND C)
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        # (A OR B) AND C
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT))")
        self.assertEqual(tree, License("MIT"))
        tree = parse_expression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            tree,
            And((License("MIT"), Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))))),
        )

    def test_chained_operators_are_flattened(self) -> None:
        self.assertEqual(
            parse_expression("A AND B AND C"),
            And((License("A"), License("B"), License("C"))),
        )
        self.assertEqual(
            parse_expression("A OR B OR C"),
            Or((License("A"), License("B"), License("C"))),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        # (GPL-2.0-only WITH Classpath-exception-2.0) AND MIT
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT"),
            And((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_with_inside_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("(GPL-2.0-only WITH Classpath-exception-2.0) OR MIT"),
            Or((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_identifiers_are_accepted(self) -> None:
        self.assertEqual(parse_expression("LicenseRef-Acme-1.0"), License("LicenseRef-Acme-1.0"))

    def test_license_ids_collects_all_ids(self) -> None:
        tree = parse_expression("(GPL-2.0-only WITH Classpath-exception-2.0) OR MIT AND ISC")
        self.assertEqual(license_ids(tree), frozenset({"GPL-2.0-only", "MIT", "ISC"}))


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: object) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(text)

    def test_empty_and_blank(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_non_string(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                self.assertSyntaxError(value)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR ISC)", "()"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR ISC", "AND"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_unknown_operator_fails_closed(self) -> None:
        for text in ("MIT NOT ISC", "NOT MIT", "MIT XOR ISC", "MIT and ISC", "mit or isc"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_with_without_exception(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_with_on_compound_expression_is_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_illegal_characters(self) -> None:
        for text in ("MIT;ISC", "MIT,ISC", "MIT & ISC", "MIT/ISC"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_error_type_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestPolicyDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.open_policy = LicensePolicy()
        self.allow = LicensePolicy(allowlist=frozenset({"MIT", "Apache-2.0", "ISC"}))
        self.deny = LicensePolicy(denylist=frozenset({"GPL-3.0-only"}))

    def test_permissive_license_is_allowed(self) -> None:
        decision = evaluate_component("left-pad", "MIT", self.open_policy)
        self.assertEqual(decision.verdict, ALLOWED)
        self.assertEqual(decision.licenses, ("MIT",))
        self.assertEqual(decision.reason, "all licenses permitted")

    def test_copyleft_needs_review(self) -> None:
        decision = evaluate_component("lib", "LGPL-2.1-or-later", self.open_policy)
        self.assertEqual(decision.verdict, REVIEW)
        self.assertIn("LGPL-2.1-or-later", decision.reason)

    def test_denylisted_license_is_denied(self) -> None:
        decision = evaluate_component("tool", "GPL-3.0-only", self.deny)
        self.assertEqual(decision.verdict, DENIED)

    def test_or_with_a_clean_branch_survives_denylist(self) -> None:
        # Not denied, because the MIT branch satisfies the denylist; still
        # flagged for review because the expression names a copyleft id.
        decision = evaluate_component("tool", "GPL-3.0-only OR MIT", self.deny)
        self.assertEqual(decision.verdict, REVIEW)

    def test_and_with_denylisted_branch_is_denied(self) -> None:
        decision = evaluate_component("tool", "GPL-3.0-only AND MIT", self.deny)
        self.assertEqual(decision.verdict, DENIED)

    def test_allowlist_pass(self) -> None:
        decision = evaluate_component("core", "MIT AND ISC", self.allow)
        self.assertEqual(decision.verdict, ALLOWED)

    def test_allowlist_miss_is_denied(self) -> None:
        decision = evaluate_component("core", "BSD-3-Clause", self.allow)
        self.assertEqual(decision.verdict, DENIED)
        self.assertIn("allowlist", decision.reason)

    def test_allowlist_or_needs_one_allowed_branch(self) -> None:
        self.assertEqual(evaluate_component("c", "BSD-3-Clause OR MIT", self.allow).verdict, ALLOWED)
        self.assertEqual(evaluate_component("c", "BSD-3-Clause AND MIT", self.allow).verdict, DENIED)

    def test_nested_precedence_under_allowlist(self) -> None:
        # MIT OR (BSD AND ISC): satisfied by MIT alone.
        self.assertEqual(
            evaluate_component("c", "MIT OR BSD-3-Clause AND ISC", self.allow).verdict, ALLOWED
        )
        # (MIT OR BSD) AND GPL-3.0-only: GPL is denied, so denied.
        self.assertEqual(
            evaluate_component("c", "(MIT OR BSD-3-Clause) AND GPL-3.0-only", self.deny).verdict,
            DENIED,
        )

    def test_denylist_beats_review(self) -> None:
        policy = LicensePolicy(denylist=frozenset({"AGPL-3.0-only"}))
        self.assertEqual(evaluate_component("svc", "AGPL-3.0-only", policy).verdict, DENIED)

    def test_with_exception_is_judged_by_license_id(self) -> None:
        decision = evaluate_component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0", self.open_policy)
        self.assertEqual(decision.verdict, REVIEW)
        self.assertEqual(decision.licenses, ("GPL-2.0-only",))

    def test_malformed_expression_is_denied_not_raised(self) -> None:
        decision = evaluate_component("broken", "MIT AND", self.open_policy)
        self.assertEqual(decision.verdict, DENIED)
        self.assertEqual(decision.licenses, ())
        self.assertTrue(decision.reason.startswith("invalid expression: "))

    def test_missing_expression_is_denied(self) -> None:
        decision = evaluate_component("none", None, self.open_policy)
        self.assertEqual(decision.verdict, DENIED)
        self.assertEqual(decision.expression, "None")

    def test_invalid_name_raises(self) -> None:
        for name in ("", "   ", None, 4):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    evaluate_component(name, "MIT", self.open_policy)

    def test_invalid_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_component("x", "MIT", {"allowlist": None})

    def test_policy_fields_must_be_frozensets(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist=["MIT"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LicensePolicy(denylist={"GPL-3.0-only"})  # type: ignore[arg-type]

    def test_decision_to_dict(self) -> None:
        decision = evaluate_component("left-pad", "MIT", self.open_policy)
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "left-pad",
                "expression": "MIT",
                "verdict": ALLOWED,
                "reason": "all licenses permitted",
                "licenses": ["MIT"],
            },
        )
        self.assertIsInstance(decision, ComponentDecision)


class TestInventory(unittest.TestCase):
    def test_inventory_keeps_order_and_verdicts(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"MIT", "GPL-3.0-only", "LGPL-2.1-or-later"}),
            denylist=frozenset({"GPL-3.0-only"}),
        )
        components = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "LGPL-2.1-or-later"},
            {"name": "c", "license": "GPL-3.0-only"},
            {"name": "d", "license": "BSD-3-Clause"},
            {"name": "e", "license": "MIT OR"},
        ]
        decisions = evaluate_inventory(components, policy)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c", "d", "e"])
        self.assertEqual([d.verdict for d in decisions], [ALLOWED, REVIEW, DENIED, DENIED, DENIED])

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluate_inventory([], LicensePolicy()), [])

    def test_tuple_inventory(self) -> None:
        decisions = evaluate_inventory(({"name": "a", "license": "MIT"},), LicensePolicy())
        self.assertEqual(decisions[0].verdict, ALLOWED)

    def test_malformed_inventory_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a"}, LicensePolicy())
        with self.assertRaises(TypeError):
            evaluate_inventory(["a"], LicensePolicy())
        with self.assertRaises(ValueError):
            evaluate_inventory([{"license": "MIT"}], LicensePolicy())


if __name__ == "__main__":
    unittest.main()
