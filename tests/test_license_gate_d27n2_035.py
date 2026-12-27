import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_gate_d27n2_035 import (
    And,
    Decision,
    License,
    LicenseGatePolicy,
    Or,
    SpdxSyntaxError,
    With,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_or_later_marker(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", True))

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0 WITH Classpath-exception-2.0"),
            With(License("GPL-2.0"), "Classpath-exception-2.0"),
        )

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(
                (
                    License("MIT"),
                    And((License("Apache-2.0"), License("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    License("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT))"),
            License("MIT"),
        )
        self.assertEqual(
            parse_expression("MIT AND (ISC OR (GPL-3.0 AND BSD-2-Clause))"),
            And(
                (
                    License("MIT"),
                    Or(
                        (
                            License("ISC"),
                            And((License("GPL-3.0"), License("BSD-2-Clause"))),
                        )
                    ),
                )
            ),
        )

    def test_operators_are_case_sensitive_keywords(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("MIT or Apache-2.0")

    def test_ast_is_frozen(self) -> None:
        node = parse_expression("MIT")
        with self.assertRaises(FrozenInstanceError):
            node.id = "X"  # type: ignore[misc]

    def test_syntax_errors(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT",
            "MIT)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT WITH GPL-2.0+",
            "MIT & Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT Apache-2.0",
            "GPL-2.0 WITH Classpath-exception-2.0 WITH GCC-exception-3.1",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(SpdxSyntaxError):
                parse_expression(text)

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        for text in ("MIT XOR Apache-2.0", "(MIT NOT Apache-2.0)", "MIT AND (BSD-3-Clause ANDX ISC)"):
            with self.subTest(text=text), self.assertRaisesRegex(SpdxSyntaxError, "unknown operator"):
                parse_expression(text)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))

    def test_non_string_expression_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluateExpression(unittest.TestCase):
    def test_permissive_license_allowed_by_default(self) -> None:
        self.assertEqual(evaluate_expression("MIT")[0], Decision.ALLOW)

    def test_copyleft_routes_to_review(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0")[0], Decision.REVIEW)

    def test_copyleft_allowed_when_review_disabled(self) -> None:
        policy = LicenseGatePolicy(copyleft_review=False)
        self.assertEqual(evaluate_expression("GPL-3.0", policy)[0], Decision.ALLOW)

    def test_or_picks_least_restrictive_operand(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0 OR MIT")[0], Decision.ALLOW)

    def test_and_takes_most_restrictive_operand(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0")[0], Decision.REVIEW)

    def test_nested_precedence_and_over_or(self) -> None:
        # MIT OR (GPL AND Apache) -> MIT wins -> allow
        self.assertEqual(
            evaluate_expression("MIT OR GPL-3.0 AND Apache-2.0")[0], Decision.ALLOW
        )
        # (MIT OR GPL) AND GPL -> review
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-3.0) AND GPL-3.0")[0], Decision.REVIEW
        )

    def test_denylist_denies(self) -> None:
        policy = LicenseGatePolicy(denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], Decision.DENY)
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0", policy)[0], Decision.ALLOW)
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", policy)[0], Decision.DENY)

    def test_allowlist_denies_unlisted(self) -> None:
        policy = LicenseGatePolicy(allowlist=frozenset({"MIT", "Apache-2.0"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], Decision.ALLOW)
        decision, reason = evaluate_expression("BSD-3-Clause", policy)
        self.assertEqual(decision, Decision.DENY)
        self.assertIn("not in the allowlist", reason)

    def test_case_insensitive_policy_ids(self) -> None:
        policy = LicenseGatePolicy(denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_expression("MIT", policy)[0], Decision.DENY)

    def test_with_exception_denylist(self) -> None:
        policy = LicenseGatePolicy(denylist=frozenset({"gcc-exception-3.1"}))
        decision, reason = evaluate_expression("GPL-3.0 WITH GCC-exception-3.1", policy)
        self.assertEqual(decision, Decision.DENY)
        self.assertIn("exception", reason)

    def test_with_exception_on_copyleft_still_review(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0 WITH Classpath-exception-2.0")[0],
            Decision.REVIEW,
        )

    def test_with_exception_on_permissive_allowed(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception")[0], Decision.ALLOW)

    def test_malformed_expression_fails_closed_with_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND")

    def test_policy_type_validation(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", policy={"denylist": []})  # type: ignore[arg-type]

    def test_policy_rejects_bad_collections(self) -> None:
        with self.assertRaises(TypeError):
            LicenseGatePolicy(denylist="MIT")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LicenseGatePolicy(allowlist=frozenset({"  "}))
        with self.assertRaises(TypeError):
            LicenseGatePolicy(copyleft_review=1)  # type: ignore[arg-type]


class TestEvaluateInventory(unittest.TestCase):
    def test_all_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ]
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.totals, {"allow": 2, "review": 0, "deny": 0})

    def test_mixed_decisions_are_sorted_and_counted(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "zeta", "license": "GPL-3.0"},
                {"name": "alpha", "license": "MIT"},
                {"name": "beta", "license": "Proprietary"},
            ],
            LicenseGatePolicy(denylist=frozenset({"proprietary"})),
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.decisions], ["alpha", "beta", "zeta"])
        self.assertEqual(
            [d.decision for d in report.decisions],
            [Decision.ALLOW, Decision.DENY, Decision.REVIEW],
        )
        self.assertEqual(report.totals, {"allow": 1, "review": 1, "deny": 1})

    def test_malformed_component_is_denied_not_raised(self) -> None:
        report = evaluate_inventory([{"name": "bad", "license": "MIT AND"}])
        self.assertEqual(report.decisions[0].decision, Decision.DENY)
        self.assertIn("malformed", report.decisions[0].reason)
        self.assertFalse(report.passed)

    def test_malformed_component_does_not_stop_later_components(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT OR"},
                {"name": "b", "license": "MIT"},
            ]
        )
        self.assertEqual(
            [d.decision for d in report.decisions],
            [Decision.DENY, Decision.ALLOW],
        )
        self.assertEqual(report.totals, {"allow": 1, "review": 0, "deny": 1})

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([])
        self.assertEqual(report.decisions, ())
        self.assertTrue(report.passed)
        self.assertEqual(report.totals, {"allow": 0, "review": 0, "deny": 0})

    def test_to_dict_shape(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": "MIT"}])
        self.assertEqual(
            report.to_dict(),
            {
                "passed": True,
                "totals": {"allow": 1, "review": 0, "deny": 0},
                "components": [
                    {
                        "name": "x",
                        "license": "MIT",
                        "decision": "allow",
                        "reason": "MIT is permitted",
                    }
                ],
            },
        )

    def test_component_validation(self) -> None:
        bad_inputs = [
            ["not-a-mapping"],
            [{"license": "MIT"}],
            [{"name": " ", "license": "MIT"}],
            [{"name": "x"}],
            [{"name": "x", "license": ""}],
            [{"name": "x", "license": 3}],
        ]
        for components in bad_inputs:
            with self.subTest(components=components):
                with self.assertRaises((TypeError, ValueError)):
                    evaluate_inventory(components)

    def test_inventory_policy_type_check(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory([], policy="strict")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
