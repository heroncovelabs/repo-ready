import unittest

from repo_ready.license_gate_d25o6a_058 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"],
)


class ParseTests(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            node,
            Compound(
                "OR",
                (License("MIT"), Compound("AND", (License("Apache-2.0"), License("GPL-3.0-only")))),
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only))")
        self.assertEqual(node.operator, "AND")
        self.assertEqual([operand.operator for operand in node.operands], ["OR", "OR"])
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-3.0-only)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node.operands[0], License("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))


class SyntaxErrorTests(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH foo WITH bar",
            "GPL-2.0+ WITH Exception+",
            "MIT AND AND Apache-2.0",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT and Apache-2.0", "MIT || BSD"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateTests(unittest.TestCase):
    def decision(self, text: str) -> str:
        return evaluate_expression(text, POLICY).decision

    def test_single_license_decisions(self) -> None:
        self.assertEqual(self.decision("MIT"), ALLOW)
        self.assertEqual(self.decision("GPL-3.0-only"), REVIEW)
        self.assertEqual(self.decision("AGPL-3.0-only"), DENY)

    def test_unknown_license_is_denied(self) -> None:
        self.assertEqual(self.decision("Some-Custom-License"), DENY)

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(self.decision("mit"), ALLOW)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decision("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(self.decision("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        # MIT OR (Apache-2.0 AND AGPL-3.0-only) -> MIT is enough.
        self.assertEqual(self.decision("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        # (MIT OR Apache-2.0) AND AGPL-3.0-only -> AGPL is imposed.
        self.assertEqual(self.decision("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(
            self.decision("(AGPL-3.0-only OR (GPL-3.0-only AND (MIT OR SSPL-1.0))) AND Apache-2.0"),
            REVIEW,
        )

    def test_with_exception_matches_full_term_first(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.decision("GPL-3.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(self.decision("AGPL-3.0-only WITH Some-exception"), DENY)

    def test_deny_overrides_allow(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_verdict_names_determining_licenses(self) -> None:
        verdict = evaluate_expression("MIT AND AGPL-3.0-only AND SSPL-1.0", POLICY)
        self.assertEqual(verdict.licenses, ("AGPL-3.0-only", "SSPL-1.0"))


class InventoryTests(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "allowed: BSD-3-Clause")

    def test_review_component_blocks_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.decisions[1].reason, "copyleft review required: LGPL-2.1-only")

    def test_denied_and_invalid_components_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "GPL-3.0-only"},
                {"name": "b", "version": "2", "license": "MIT AND AGPL-3.0-only"},
                {"name": "c", "version": "3", "license": "MIT XOR Apache-2.0"},
                {"name": "d", "version": "4"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["a"].decision, REVIEW)
        self.assertEqual(decisions["b"].decision, DENY)
        self.assertEqual(decisions["b"].reason, "denied: AGPL-3.0-only")
        self.assertEqual(decisions["c"].decision, DENY)
        self.assertTrue(decisions["c"].reason.startswith("invalid expression:"))
        self.assertEqual(decisions["d"].decision, DENY)
        self.assertEqual(decisions["d"].reason, "missing license expression")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
