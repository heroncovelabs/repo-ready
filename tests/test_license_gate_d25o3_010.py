import unittest

from repo_ready.license_gate_d25o3_010 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    Or,
    SpdxSyntaxError,
    build_policy,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)


def _policy(**kwargs):
    return build_policy(**kwargs)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT", None))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("MIT AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            node,
            And(
                License("MIT"),
                Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
            ),
        )

    def test_and_and_or_are_left_associative(self) -> None:
        self.assertEqual(
            parse_expression("A AND B AND C"),
            And(And(License("A"), License("B")), License("C")),
        )
        self.assertEqual(
            parse_expression("A OR B OR C"),
            Or(Or(License("A"), License("B")), License("C")),
        )


class TestParseWith(unittest.TestCase):
    def test_with_attaches_exception_to_license(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_with_binds_before_and(self) -> None:
        node = parse_expression("Apache-2.0 WITH LLVM-exception AND MIT")
        self.assertEqual(
            node,
            And(License("Apache-2.0", "LLVM-exception"), License("MIT")),
        )

    def test_with_inside_parentheses(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH Classpath-exception-2.0) OR MIT")
        self.assertEqual(
            node,
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_bad_inputs_raise_dedicated_error(self) -> None:
        bad = [
            None,
            42,
            "",
            "   ",
            "()",
            "MIT AND",
            "OR MIT",
            "MIT OR",
            "(MIT",
            "MIT)",
            "((MIT)",
            "MIT OR OR Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT & Apache-2.0",
            "MIT WITH",
            "MIT WITH AND Foo",
            "WITH MIT",
            "MIT ANDD Apache-2.0",
            "MIT and Apache-2.0",
            "MIT ANd Apache-2.0",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))

    def test_lowercase_operator_is_reported_as_unknown_operator(self) -> None:
        with self.assertRaisesRegex(SpdxSyntaxError, "unknown operator 'ANd'"):
            parse_expression("MIT ANd Apache-2.0")


class TestPolicyDecisions(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = _policy(
            allow=["MIT", "Apache-2.0", "BSD-3-Clause"],
            deny=["AGPL-3.0-only"],
        )

    def test_allowed_license_passes(self) -> None:
        decision = evaluate_component("left-pad", "MIT", self.policy)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))
        self.assertEqual(decision.reason, "all licenses permitted")

    def test_license_outside_allowlist_fails(self) -> None:
        decision = evaluate_component("gpl-lib", "GPL-3.0-only", self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.licenses, ("GPL-3.0-only",))
        self.assertEqual(decision.reason, "no option is fully allowed by policy")

    def test_or_picks_admissible_choice(self) -> None:
        decision = evaluate_component("dual", "MIT OR GPL-3.0-only", self.policy)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))

    def test_and_requires_every_license_admissible(self) -> None:
        decision = evaluate_component("mixed", "GPL-3.0-only AND MIT", self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.licenses, ("GPL-3.0-only", "MIT"))

    def test_denied_license_in_every_option_fails(self) -> None:
        policy = _policy(deny=["AGPL-3.0-only"])
        decision = evaluate_component("net", "AGPL-3.0-only OR AGPL-3.0-only", policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "every option contains a denied license")

    def test_denied_alternative_is_skipped_when_other_option_passes(self) -> None:
        policy = _policy(deny=["AGPL-3.0-only"])
        decision = evaluate_component("net", "AGPL-3.0-only OR MIT", policy)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))

    def test_exception_is_judged_on_license_id(self) -> None:
        decision = evaluate_component("llvm", "Apache-2.0 WITH LLVM-exception", self.policy)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("Apache-2.0",))

    def test_malformed_expression_is_denied_not_raised(self) -> None:
        decision = evaluate_component("broken", "MIT AND", self.policy)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.licenses, ())
        self.assertTrue(decision.reason.startswith("malformed expression"))


class TestReviewPolicy(unittest.TestCase):
    def test_copyleft_requires_review_by_default(self) -> None:
        decision = evaluate_component("gpl", "GPL-3.0-only", _policy())
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reason, "copyleft license requires review: GPL-3.0-only")

    def test_and_with_copyleft_requires_review(self) -> None:
        decision = evaluate_component("mixed", "MIT AND GPL-2.0-only", _policy())
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.licenses, ("GPL-2.0-only", "MIT"))

    def test_or_prefers_option_without_review(self) -> None:
        decision = evaluate_component("dual", "GPL-3.0-only OR MIT", _policy())
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("MIT",))

    def test_permissive_license_is_allowed_without_allowlist(self) -> None:
        decision = evaluate_component("ok", "ISC", _policy())
        self.assertEqual(decision.decision, ALLOW)

    def test_custom_review_list(self) -> None:
        policy = _policy(review=["MPL-2.0"])
        self.assertEqual(evaluate_component("m", "MPL-2.0", policy).decision, REVIEW)
        self.assertEqual(evaluate_component("g", "GPL-3.0-only", policy).decision, ALLOW)


class TestInventory(unittest.TestCase):
    def test_results_keep_input_order(self) -> None:
        policy = _policy(allow=["MIT"])
        components = [
            {"name": "a", "license": "MIT"},
            {"name": "b", "license": "GPL-3.0-only"},
            {"name": "c", "license": "MIT OR GPL-3.0-only"},
        ]
        decisions = evaluate_inventory(components, policy)
        self.assertEqual([d.name for d in decisions], ["a", "b", "c"])
        self.assertEqual([d.decision for d in decisions], [ALLOW, DENY, ALLOW])

    def test_empty_inventory_gives_empty_result(self) -> None:
        self.assertEqual(evaluate_inventory([], _policy()), [])

    def test_decision_to_dict(self) -> None:
        decision = evaluate_component("left-pad", "MIT", _policy())
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "left-pad",
                "expression": "MIT",
                "decision": ALLOW,
                "licenses": ("MIT",),
                "reason": "all licenses permitted",
            },
        )

    def test_bad_inventory_raises(self) -> None:
        policy = _policy()
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a"}, policy)
        with self.assertRaises(TypeError):
            evaluate_inventory(["a"], policy)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": " ", "license": "MIT"}], policy)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": "a", "license": None}], policy)


class TestPolicyValidation(unittest.TestCase):
    def test_overlapping_allow_and_deny_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_policy(allow=["MIT"], deny=["MIT"])

    def test_blank_entry_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_policy(allow=["MIT", ""])

    def test_string_instead_of_list_raises(self) -> None:
        with self.assertRaises(TypeError):
            build_policy(allow="MIT")

    def test_blank_component_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_component("  ", "MIT", _policy())


if __name__ == "__main__":
    unittest.main()
