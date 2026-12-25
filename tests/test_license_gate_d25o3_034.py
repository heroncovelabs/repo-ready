import unittest

from repo_ready.license_gate_d25o3_034 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    WithException,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"GPL-3.0-only"}),
    copyleft=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


def _component(expression, name="pkg"):
    return {"name": name, "license": expression}


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT AND Apache-2.0 OR GPL-2.0-only")
        self.assertEqual(
            node,
            Or((And((License("MIT"), License("Apache-2.0"))), License("GPL-2.0-only"))),
        )

    def test_or_on_right_of_and(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT))")
        self.assertEqual(node, License("MIT"))
        node = parse_expression("MIT AND (BSD-3-Clause OR (Apache-2.0 AND ISC))")
        self.assertEqual(
            node,
            And(
                (
                    License("MIT"),
                    Or((License("BSD-3-Clause"), And((License("Apache-2.0"), License("ISC"))))),
                )
            ),
        )

    def test_chained_and_is_flat(self) -> None:
        node = parse_expression("MIT AND ISC AND BSD-3-Clause")
        self.assertEqual(
            node, And((License("MIT"), License("ISC"), License("BSD-3-Clause")))
        )


class TestWithException(unittest.TestCase):
    def test_with_clause(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, WithException("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and_and_or(self) -> None:
        node = parse_expression("MIT OR GPL-2.0-only WITH Classpath-exception-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(
                (
                    License("MIT"),
                    And(
                        (
                            WithException("GPL-2.0-only", "Classpath-exception-2.0"),
                            License("BSD-3-Clause"),
                        )
                    ),
                )
            ),
        )

    def test_with_exception_in_parentheses(self) -> None:
        node = parse_expression("(Apache-2.0 WITH LLVM-exception) OR MIT")
        self.assertEqual(
            node, Or((WithException("Apache-2.0", "LLVM-exception"), License("MIT")))
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_bad_inputs_raise(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "AND MIT",
            "MIT OR",
            "MIT OR OR GPL-2.0-only",
            "(MIT",
            "MIT)",
            "()",
            "(MIT OR GPL-2.0-only",
            "MIT and GPL-2.0-only",
            "MIT XOR GPL-2.0-only",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH LLVM-exception WITH Other",
            "(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0",
            "MIT WITH Bad!exception",
            "bad id!",
        ]
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_and_needs_every_operand(self) -> None:
        node = parse_expression("MIT AND ISC")
        self.assertTrue(evaluate_expression(node, lambda lid: lid in {"MIT", "ISC"}))
        self.assertFalse(evaluate_expression(node, lambda lid: lid == "MIT"))

    def test_or_needs_one_operand(self) -> None:
        node = parse_expression("MIT OR ISC")
        self.assertTrue(evaluate_expression(node, lambda lid: lid == "ISC"))
        self.assertFalse(evaluate_expression(node, lambda lid: False))

    def test_with_clause_is_passed_as_pair(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        seen = []
        evaluate_expression(node, lambda lid: seen.append(lid) or True)
        self.assertEqual(seen, ["GPL-2.0-only WITH Classpath-exception-2.0"])


class TestEvaluateComponent(unittest.TestCase):
    def test_allowed_single_license(self) -> None:
        decision = evaluate_component(_component("MIT", "left-pad"), POLICY)
        self.assertEqual(decision.name, "left-pad")
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.reason, "allowed")
        self.assertEqual(decision.licenses, ("MIT",))

    def test_or_with_allowed_branch_passes_despite_denied_branch(self) -> None:
        decision = evaluate_component(_component("MIT OR GPL-3.0-only"), POLICY)
        self.assertEqual(decision.decision, ALLOW)
        self.assertEqual(decision.licenses, ("GPL-3.0-only", "MIT"))

    def test_and_with_denied_branch_is_denied(self) -> None:
        decision = evaluate_component(_component("MIT AND GPL-3.0-only"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "denied")
        self.assertIn("GPL-3.0-only", decision.message)

    def test_copyleft_alone_needs_review(self) -> None:
        decision = evaluate_component(_component("GPL-2.0-only"), POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reason, "copyleft_review")

    def test_copyleft_in_satisfied_or_needs_review(self) -> None:
        decision = evaluate_component(_component("MIT OR LGPL-2.1-only"), POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.licenses, ("LGPL-2.1-only", "MIT"))

    def test_and_with_copyleft_needs_review(self) -> None:
        decision = evaluate_component(_component("MIT AND GPL-2.0-only"), POLICY)
        self.assertEqual(decision.decision, REVIEW)
        self.assertEqual(decision.reason, "copyleft_review")

    def test_and_with_denied_and_copyleft_is_denied(self) -> None:
        decision = evaluate_component(_component("GPL-2.0-only AND GPL-3.0-only"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "denied")

    def test_unlisted_license_is_denied(self) -> None:
        decision = evaluate_component(_component("Unknown-1.0"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "not_allowed")

    def test_with_clause_allowed_only_when_listed(self) -> None:
        plain = evaluate_component(_component("Apache-2.0 WITH LLVM-exception"), POLICY)
        self.assertEqual(plain.decision, DENY)
        policy = LicensePolicy(allowlist=frozenset({"Apache-2.0 WITH LLVM-exception"}))
        listed = evaluate_component(_component("Apache-2.0 WITH LLVM-exception"), policy)
        self.assertEqual(listed.decision, ALLOW)
        self.assertEqual(listed.licenses, ("Apache-2.0",))

    def test_missing_or_blank_license_is_denied(self) -> None:
        for expression in (None, "", "   ", 7):
            with self.subTest(expression=expression):
                decision = evaluate_component(_component(expression), POLICY)
                self.assertEqual(decision.decision, DENY)
                self.assertEqual(decision.reason, "missing_license")

    def test_missing_license_key_is_denied(self) -> None:
        decision = evaluate_component({"name": "pkg"}, POLICY)
        self.assertEqual(decision.reason, "missing_license")

    def test_malformed_expression_fails_closed(self) -> None:
        decision = evaluate_component(_component("MIT AND"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reason, "invalid_expression")
        self.assertEqual(decision.licenses, ())

    def test_component_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_component("MIT", POLICY)  # type: ignore[arg-type]

    def test_blank_name_raises(self) -> None:
        for name in (None, "", "  "):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    evaluate_component({"name": name, "license": "MIT"}, POLICY)

    def test_to_dict(self) -> None:
        decision = evaluate_component(_component("MIT"), POLICY)
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "pkg",
                "expression": "MIT",
                "decision": ALLOW,
                "reason": "allowed",
                "licenses": ["MIT"],
                "message": "",
            },
        )


class TestEvaluateInventory(unittest.TestCase):
    def test_order_is_preserved_and_mixed_results(self) -> None:
        inventory = [
            _component("MIT", "a"),
            _component("GPL-3.0-only", "b"),
            _component("GPL-2.0-only", "c"),
            _component("", "d"),
        ]
        decisions = evaluate_inventory(inventory, POLICY)
        self.assertEqual([item.name for item in decisions], ["a", "b", "c", "d"])
        self.assertEqual(
            [item.decision for item in decisions], [ALLOW, DENY, REVIEW, DENY]
        )

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY), [])

    def test_tuple_inventory(self) -> None:
        decisions = evaluate_inventory((_component("MIT"),), POLICY)
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_bad_arguments_raise(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a"}, POLICY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_inventory([], {"allowlist": ["MIT"]})  # type: ignore[arg-type]


class TestLicensePolicyValidation(unittest.TestCase):
    def test_entries_are_stripped(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({" MIT "}))
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))

    def test_blank_or_non_string_entry_raises(self) -> None:
        for bad in ([""], ["  "], [3]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    LicensePolicy(allowlist=frozenset(bad))

    def test_non_collection_raises(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(denylist="GPL-3.0-only")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
