import unittest

from repo_ready.license_gate_d26o8a_098 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    ComponentDecision,
    LicenseNode,
    OrNode,
    PolicyError,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_gate,
    parse_expression,
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseNode("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        node = parse_expression("A OR B AND C")
        self.assertEqual(
            node,
            OrNode((LicenseNode("A"), AndNode((LicenseNode("B"), LicenseNode("C"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        # (A OR B) AND C
        node = parse_expression("(A OR B) AND C")
        self.assertEqual(
            node,
            AndNode((OrNode((LicenseNode("A"), LicenseNode("B"))), LicenseNode("C"))),
        )

    def test_nested_and_inside_or_inside_and(self) -> None:
        # X AND (A OR B AND C) AND Y
        node = parse_expression("X AND (A OR B AND C) AND Y")
        inner = OrNode((LicenseNode("A"), AndNode((LicenseNode("B"), LicenseNode("C")))))
        self.assertEqual(node, AndNode((LicenseNode("X"), inner, LicenseNode("Y"))))

    def test_chains_flatten_to_one_node(self) -> None:
        self.assertEqual(
            parse_expression("A OR B OR C"),
            OrNode((LicenseNode("A"), LicenseNode("B"), LicenseNode("C"))),
        )

    def test_extra_whitespace_and_parentheses_are_ignored(self) -> None:
        self.assertEqual(parse_expression("  ( MIT )  "), LicenseNode("MIT"))
        self.assertEqual(parse_expression("(MIT)OR(GPL-2.0-only)"),
                         OrNode((LicenseNode("MIT"), LicenseNode("GPL-2.0-only"))))


class TestParseWith(unittest.TestCase):
    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_expression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            node,
            AndNode((LicenseNode("Apache-2.0", "LLVM-exception"), LicenseNode("MIT"))),
        )

    def test_with_inside_parentheses(self) -> None:
        node = parse_expression("MIT OR (GPL-2.0-only WITH Bison-exception-2.2)")
        self.assertEqual(
            node,
            OrNode((LicenseNode("MIT"), LicenseNode("GPL-2.0-only", "Bison-exception-2.2"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(SpdxSyntaxError, msg=repr(text)):
            parse_expression(text)

    def test_empty_and_blank(self) -> None:
        for text in ("", "   ", "\t\n"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_non_string_input(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_dangling_operator(self) -> None:
        for text in ("MIT AND", "MIT OR", "AND MIT", "OR MIT"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_unknown_operator_is_rejected(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT | MIT"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR GPL-2.0-only)", "(MIT))"):
            with self.subTest(text=text):
                self.assertSyntaxError(text)

    def test_empty_parentheses(self) -> None:
        self.assertSyntaxError("()")
        self.assertSyntaxError("MIT AND ()")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND MIT")

    def test_with_on_compound_expression_is_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0) WITH LLVM-exception")
        self.assertSyntaxError("MIT WITH LLVM-exception WITH Other")

    def test_invalid_identifier_characters(self) -> None:
        self.assertSyntaxError("MIT$ OR Apache-2.0")
        self.assertSyntaxError("MIT OR bad/license")

    def test_error_message_names_the_expression(self) -> None:
        with self.assertRaises(SpdxSyntaxError) as context:
            parse_expression("MIT XOR Apache-2.0")
        self.assertIn("'MIT XOR Apache-2.0'", str(context.exception))


class TestEvaluateExpression(unittest.TestCase):
    def test_no_policy_allows(self) -> None:
        self.assertEqual(evaluate_expression("MIT"), (ALLOW, ()))

    def test_allowlist_pass_and_fail(self) -> None:
        self.assertEqual(evaluate_expression("MIT", allow=["MIT"]), (ALLOW, ()))
        self.assertEqual(
            evaluate_expression("GPL-3.0-only", allow=["MIT"]),
            (DENY, ("not allowlisted",)),
        )

    def test_allowlist_or_needs_one_allowed_operand(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0-only OR MIT", allow=["MIT"]), (ALLOW, ()))

    def test_allowlist_and_needs_every_operand(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND GPL-3.0-only", allow=["MIT"]),
            (DENY, ("not allowlisted",)),
        )

    def test_nested_precedence_under_allowlist(self) -> None:
        # MIT OR (GPL-3.0-only AND Apache-2.0): MIT satisfies it alone.
        expr = "MIT OR GPL-3.0-only AND Apache-2.0"
        self.assertEqual(evaluate_expression(expr, allow=["MIT"]), (ALLOW, ()))
        # (MIT OR GPL-3.0-only) AND Apache-2.0 needs Apache-2.0 too.
        expr = "(MIT OR GPL-3.0-only) AND Apache-2.0"
        self.assertEqual(
            evaluate_expression(expr, allow=["MIT"]),
            (DENY, ("not allowlisted",)),
        )

    def test_with_exception_is_judged_by_license_id(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", allow=["GPL-2.0-only"]),
            (ALLOW, ()),
        )

    def test_denylist_and_denies_when_any_operand_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only", deny=["AGPL-3.0-only"]),
            (DENY, ("denylisted",)),
        )

    def test_denylist_or_denies_only_when_all_operands_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only", deny=["AGPL-3.0-only"]),
            (ALLOW, ()),
        )
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only", deny=["AGPL-3.0-only", "MIT"]),
            (DENY, ("denylisted",)),
        )

    def test_denylist_applies_to_with_license_id(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Bison-exception-2.2", deny=["GPL-2.0-only"]),
            (DENY, ("denylisted",)),
        )

    def test_copyleft_review_without_denial(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR GPL-2.0-only", copyleft=["GPL-2.0-only"]),
            (REVIEW, ("copyleft review required",)),
        )

    def test_deny_wins_over_review(self) -> None:
        decision, reasons = evaluate_expression(
            "GPL-3.0-only", deny=["GPL-3.0-only"], copyleft=["GPL-3.0-only"]
        )
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("denylisted",))

    def test_allowlist_failure_wins_over_review(self) -> None:
        decision, reasons = evaluate_expression(
            "GPL-3.0-only", allow=["MIT"], copyleft=["GPL-3.0-only"]
        )
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("not allowlisted",))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT XOR Apache-2.0", allow=["MIT"])

    def test_blank_policy_entry_raises(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", allow=[" "])
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", deny=[3])  # type: ignore[list-item]

    def test_string_policy_is_rejected(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_expression("MIT", allow="MIT")


class TestEvaluateGate(unittest.TestCase):
    def test_returns_one_decision_per_component_in_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "GPL-3.0-only"},
            {"name": "gamma", "license": "MIT OR GPL-3.0-only"},
        ]
        results = evaluate_gate(components, allow=["MIT"])
        self.assertEqual(
            results,
            [
                ComponentDecision("alpha", "MIT", ALLOW, ()),
                ComponentDecision("beta", "GPL-3.0-only", DENY, ("not allowlisted",)),
                ComponentDecision("gamma", "MIT OR GPL-3.0-only", ALLOW, ()),
            ],
        )

    def test_mixed_pass_and_fail_policy(self) -> None:
        components = [
            {"name": "ok", "license": "Apache-2.0"},
            {"name": "bad", "license": "AGPL-3.0-only"},
            {"name": "review", "license": "LGPL-2.1-only"},
        ]
        results = evaluate_gate(
            components,
            allow=["Apache-2.0", "AGPL-3.0-only", "LGPL-2.1-only"],
            deny=["AGPL-3.0-only"],
            copyleft=["LGPL-2.1-only"],
        )
        self.assertEqual([result.decision for result in results], [ALLOW, DENY, REVIEW])
        self.assertEqual(results[1].reasons, ("denylisted",))

    def test_decision_to_dict(self) -> None:
        results = evaluate_gate([{"name": "x", "license": "MIT"}])
        self.assertEqual(
            results[0].to_dict(),
            {"name": "x", "expression": "MIT", "decision": ALLOW, "reasons": []},
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_gate([]), [])

    def test_generator_policy_is_consumed_once(self) -> None:
        components = [{"name": "a", "license": "MIT"}, {"name": "b", "license": "GPL-3.0-only"}]
        results = evaluate_gate(components, allow=(lic for lic in ["MIT"]))
        self.assertEqual([result.decision for result in results], [ALLOW, DENY])

    def test_syntax_error_in_component_fails_closed(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_gate([{"name": "a", "license": "MIT AND"}])

    def test_malformed_component_records_raise(self) -> None:
        bad_records = [
            "MIT",
            {"license": "MIT"},
            {"name": "", "license": "MIT"},
            {"name": "a"},
            {"name": "a", "license": "  "},
            {"name": 3, "license": "MIT"},
        ]
        for record in bad_records:
            with self.subTest(record=record):
                with self.assertRaises(PolicyError):
                    evaluate_gate([record])

    def test_non_iterable_components_raise(self) -> None:
        with self.assertRaises(PolicyError):
            evaluate_gate({"name": "a", "license": "MIT"})  # type: ignore[arg-type]
        with self.assertRaises(PolicyError):
            evaluate_gate("MIT")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
