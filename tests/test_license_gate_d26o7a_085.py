import unittest

from repo_ready.license_gate_d26o7a_085 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0", "GPL-3.0-only"],
)


class ParseTests(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or((License("MIT"), And((License("Apache-2.0"), License("GPL-3.0-only"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-3.0-only"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("GPL-3.0-only"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("BSD-3-Clause"), License("ISC"))))),
                    License("Apache-2.0"),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0")

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class SyntaxErrorTests(unittest.TestCase):
    def assertRejected(self, text: object) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)  # type: ignore[arg-type]

    def test_empty_and_blank(self) -> None:
        self.assertRejected("")
        self.assertRejected("   ")

    def test_non_string(self) -> None:
        self.assertRejected(None)

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0")
        self.assertRejected("MIT OR Apache-2.0)")
        self.assertRejected("()")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND")
        self.assertRejected("OR MIT")
        self.assertRejected("MIT AND OR Apache-2.0")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0")
        self.assertRejected("MIT and Apache-2.0")
        self.assertRejected("MIT & Apache-2.0")
        self.assertRejected("MIT, Apache-2.0")

    def test_with_requires_simple_license_and_exception(self) -> None:
        self.assertRejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0")
        self.assertRejected("GPL-2.0-only WITH")
        self.assertRejected("GPL-2.0-only WITH (Classpath-exception-2.0)")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateTests(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_unknown_license_fails_closed(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertEqual(verdict.reasons, ("WTFPL: not in any policy list",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_or_picks_least_restrictive(self) -> None:
        verdict = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(verdict.reasons, ("MIT: allowlisted",))

    def test_and_imposes_most_restrictive(self) -> None:
        verdict = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(verdict.reasons, ("MPL-2.0: copyleft review",))

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR AGPL-3.0-only AND Apache-2.0", POLICY).decision,
            ALLOW,
        )
        self.assertEqual(
            evaluate_expression("(MIT OR AGPL-3.0-only) AND GPL-3.0-only", POLICY).decision,
            REVIEW,
        )
        self.assertEqual(
            evaluate_expression("(MIT OR Apache-2.0) AND (AGPL-3.0-only OR GPL-2.0-only)", POLICY).decision,
            DENY,
        )

    def test_with_exception_uses_full_term_first(self) -> None:
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertEqual(
            verdict.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",)
        )

    def test_with_exception_falls_back_to_base_license(self) -> None:
        verdict = evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(verdict.decision, REVIEW)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH LLVM-exception", POLICY).decision, DENY
        )

    def test_accepts_parsed_expression(self) -> None:
        node = parse_expression("MIT AND Apache-2.0")
        self.assertEqual(evaluate_expression(node, POLICY).decision, ALLOW)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class InventoryTests(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_copyleft_needs_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.components[1].reasons, ("LGPL-2.1-only: copyleft review",))

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "LGPL-2.1-only"},
                {"name": "b", "version": "2.0", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decision = report.components[1]
        self.assertEqual((decision.name, decision.version), ("b", "2.0"))
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("AGPL-3.0-only: denylisted",))

    def test_malformed_and_missing_licenses_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
                {"name": "blank", "license": "  "},
                {"name": "wrong-type", "license": ["MIT"]},
            ],
            POLICY,
        )
        self.assertEqual(report.status, DENY)
        self.assertEqual([c.decision for c in report.components], [DENY] * 4)
        self.assertTrue(report.components[0].reasons[0].startswith("malformed expression:"))
        self.assertEqual(report.components[1].reasons, ("no license declared",))
        self.assertIsNone(report.components[1].expression)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.components, ())


if __name__ == "__main__":
    unittest.main()
