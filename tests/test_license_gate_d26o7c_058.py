import unittest

from repo_ready.license_gate_d26o7c_058 import (
    ALLOWED,
    DENIED,
    REVIEW,
    BinaryOp,
    ComponentDecision,
    LicensePolicy,
    LicenseRef,
    SpdxSyntaxError,
    evaluate_components,
    evaluate_expression,
    license_ids,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only", "LLVM-exception"}),
    denylist=frozenset({"SSPL-1.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            BinaryOp(
                "OR",
                LicenseRef("MIT"),
                BinaryOp("AND", LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            BinaryOp(
                "AND",
                BinaryOp("OR", LicenseRef("MIT"), LicenseRef("Apache-2.0")),
                LicenseRef("BSD-3-Clause"),
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("MIT AND ((Apache-2.0 OR BSD-3-Clause) AND GPL-2.0-only)")
        self.assertEqual(license_ids(node), ["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only"])
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.right.operator, "AND")
        self.assertEqual(node.right.left.operator, "OR")

    def test_and_is_left_associative(self) -> None:
        node = parse_expression("MIT AND Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            BinaryOp(
                "AND",
                BinaryOp("AND", LicenseRef("MIT"), LicenseRef("Apache-2.0")),
                LicenseRef("BSD-3-Clause"),
            ),
        )

    def test_with_exception_binds_to_its_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH LLVM-exception OR MIT")
        self.assertEqual(
            node,
            BinaryOp(
                "OR",
                LicenseRef("GPL-2.0-only", "LLVM-exception"),
                LicenseRef("MIT"),
            ),
        )

    def test_with_inside_parentheses_and_and(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH LLVM-exception) AND MIT")
        self.assertEqual(
            node,
            BinaryOp("AND", LicenseRef("GPL-2.0-only", "LLVM-exception"), LicenseRef("MIT")),
        )

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), LicenseRef("MIT"))

    def test_license_ref_identifier_with_colon(self) -> None:
        self.assertEqual(parse_expression("LicenseRef-Acme:internal"), LicenseRef("LicenseRef-Acme:internal"))


class TestParseSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_are_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(value)

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_two_licenses_without_operator(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT Apache-2.0")

    def test_lowercase_operator_is_unknown(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT and Apache-2.0")

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR BSD-3-Clause", "MIT NOT BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_unexpected_character_is_rejected(self) -> None:
        for text in ("MIT & Apache-2.0", "MIT;", "MIT,BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_needs_exception_id(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH (LLVM-exception)", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_with_on_compound_expression_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR BSD-3-Clause) WITH LLVM-exception")

    def test_double_with_is_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0-only WITH LLVM-exception WITH MIT")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_allowed_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY), ALLOWED)

    def test_and_needs_both_sides(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY), DENIED)

    def test_or_needs_one_side(self) -> None:
        self.assertEqual(evaluate_expression("SSPL-1.0 OR MIT", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("SSPL-1.0 OR Unknown-1.0", POLICY), DENIED)

    def test_precedence_matters_for_outcome(self) -> None:
        # Parsed as MIT OR (SSPL-1.0 AND Apache-2.0): MIT alone satisfies it.
        self.assertEqual(evaluate_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY), ALLOWED)
        # Parsed as (MIT OR SSPL-1.0) AND Unknown-1.0: Unknown-1.0 is never permitted.
        self.assertEqual(evaluate_expression("(MIT OR SSPL-1.0) AND Unknown-1.0", POLICY), DENIED)

    def test_nested_and_or(self) -> None:
        self.assertEqual(
            evaluate_expression("(SSPL-1.0 OR Unknown-1.0) AND MIT", POLICY), DENIED
        )
        self.assertEqual(
            evaluate_expression("(SSPL-1.0 OR BSD-3-Clause) AND (MIT OR Unknown-1.0)", POLICY), ALLOWED
        )

    def test_with_exception_is_judged_by_base_license(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH LLVM-exception", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("SSPL-1.0 WITH LLVM-exception", POLICY), DENIED)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY), REVIEW)
        self.assertEqual(evaluate_expression("MIT OR GPL-2.0-only", POLICY), ALLOWED)
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY), REVIEW)

    def test_copyleft_with_exception_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH LLVM-exception", POLICY), REVIEW)

    def test_syntax_error_propagates(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", POLICY)

    def test_policy_type_is_checked(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", {"MIT"})  # type: ignore[arg-type]


class TestLicensePolicy(unittest.TestCase):
    def test_defaults_are_empty(self) -> None:
        policy = LicensePolicy()
        self.assertEqual(evaluate_expression("MIT", policy), DENIED)

    def test_lists_are_stripped_and_frozen(self) -> None:
        policy = LicensePolicy(allowlist=[" MIT "], denylist=("SSPL-1.0",))
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))
        self.assertEqual(policy.denylist, frozenset({"SSPL-1.0"}))

    def test_overlap_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist={"MIT"}, denylist={"MIT"})

    def test_string_is_not_an_id_collection(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")

    def test_blank_entries_are_rejected(self) -> None:
        for bad in ({""}, {"   "}, {3}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    LicensePolicy(allowlist=bad)

    def test_non_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(denylist=None)


class TestEvaluateComponents(unittest.TestCase):
    def test_per_component_decisions_in_input_order(self) -> None:
        components = [
            {"name": "web", "license": "MIT"},
            {"name": "db", "license": "SSPL-1.0"},
            {"name": "cli", "license": "GPL-2.0-only"},
        ]
        decisions = evaluate_components(components, POLICY)
        self.assertEqual([d.name for d in decisions], ["web", "db", "cli"])
        self.assertEqual([d.status for d in decisions], [ALLOWED, DENIED, REVIEW])
        self.assertEqual(
            decisions[0],
            ComponentDecision(
                name="web",
                expression="MIT",
                status=ALLOWED,
                licenses=("MIT",),
                message="satisfiable with allowlisted licenses",
            ),
        )

    def test_licenses_listed_in_order_with_duplicates(self) -> None:
        decisions = evaluate_components([{"name": "x", "license": "MIT OR MIT AND BSD-3-Clause"}], POLICY)
        self.assertEqual(decisions[0].licenses, ("MIT", "MIT", "BSD-3-Clause"))

    def test_names_and_expressions_are_stripped(self) -> None:
        decisions = evaluate_components([{"name": "  web ", "license": " MIT "}], POLICY)
        self.assertEqual((decisions[0].name, decisions[0].expression), ("web", "MIT"))

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluate_components([], POLICY), [])
        self.assertEqual(evaluate_components((), POLICY), [])

    def test_decision_messages_match_status(self) -> None:
        decisions = evaluate_components(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "GPL-2.0-only"},
                {"name": "c", "license": "SSPL-1.0"},
            ],
            POLICY,
        )
        self.assertEqual(
            [d.message for d in decisions],
            [
                "satisfiable with allowlisted licenses",
                "requires copyleft review",
                "no permitted way to satisfy the expression",
            ],
        )

    def test_to_dict(self) -> None:
        decision = evaluate_components([{"name": "web", "license": "MIT"}], POLICY)[0]
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "web",
                "expression": "MIT",
                "status": ALLOWED,
                "licenses": ["MIT"],
                "message": "satisfiable with allowlisted licenses",
            },
        )

    def test_denylisted_component_is_denied(self) -> None:
        decision = evaluate_components([{"name": "db", "license": "SSPL-1.0"}], POLICY)[0]
        self.assertEqual(decision.status, DENIED)
        self.assertEqual(decision.licenses, ("SSPL-1.0",))

    def test_license_missing_from_allowlist_is_denied(self) -> None:
        # Not on the allowlist and not a copyleft license: denied, not reviewed.
        decision = evaluate_components([{"name": "x", "license": "Unlisted-1.0"}], POLICY)[0]
        self.assertEqual(decision.status, DENIED)

    def test_malformed_component_is_rejected(self) -> None:
        bad_components = [
            ["MIT"],
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "web"},
            {"name": "web", "license": "  "},
        ]
        for component in bad_components:
            with self.subTest(component=component):
                with self.assertRaises(SpdxSyntaxError):
                    evaluate_components([component], POLICY)

    def test_bad_expression_fails_closed_with_position(self) -> None:
        with self.assertRaises(SpdxSyntaxError) as ctx:
            evaluate_components([{"name": "ok", "license": "MIT"}, {"name": "bad", "license": "MIT XOR X"}], POLICY)
        self.assertIn("components[1]", str(ctx.exception))

    def test_non_sequence_inputs_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_components({"name": "web", "license": "MIT"}, POLICY)
        with self.assertRaises(TypeError):
            evaluate_components([], {"MIT"})


if __name__ == "__main__":
    unittest.main()
