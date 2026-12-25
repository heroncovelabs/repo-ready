import unittest

from repo_ready.license_gate_d25o1_002 import (
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    Verdict,
    WithException,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


def verdict(text: str) -> Verdict:
    return evaluate_expression(parse_expression(text), POLICY)[0]


class TestParsing(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT  "), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-2.0-only)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("GPL-2.0-only"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR GPL-2.0-only)")

    def test_with_exception_binds_tightest(self) -> None:
        node = parse_expression("MIT OR GPL-2.0-only WITH Classpath-exception-2.0 AND Apache-2.0")
        self.assertEqual(
            node,
            Or(
                (
                    License("MIT"),
                    And(
                        (
                            WithException(License("GPL-2.0-only"), "Classpath-exception-2.0"),
                            License("Apache-2.0"),
                        )
                    ),
                )
            ),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH AND",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_or_lowercase_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT or Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_license_verdicts(self) -> None:
        self.assertIs(verdict("MIT"), Verdict.ALLOW)
        self.assertIs(verdict("mit"), Verdict.ALLOW)
        self.assertIs(verdict("GPL-2.0-only"), Verdict.REVIEW)
        self.assertIs(verdict("AGPL-3.0-only"), Verdict.DENY)
        self.assertIs(verdict("Unknown-1.0"), Verdict.DENY)

    def test_or_picks_most_permissive_and_picks_most_restrictive(self) -> None:
        self.assertIs(verdict("AGPL-3.0-only OR MIT"), Verdict.ALLOW)
        self.assertIs(verdict("AGPL-3.0-only AND MIT"), Verdict.DENY)
        self.assertIs(verdict("GPL-2.0-only AND MIT"), Verdict.REVIEW)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertIs(verdict("MIT OR AGPL-3.0-only AND Apache-2.0"), Verdict.ALLOW)
        self.assertIs(verdict("(MIT OR AGPL-3.0-only) AND SSPL-1.0"), Verdict.DENY)
        self.assertIs(
            verdict("(SSPL-1.0 OR (GPL-3.0-or-later AND MIT)) AND Apache-2.0"), Verdict.REVIEW
        )

    def test_with_exception_entry_overrides_base_license(self) -> None:
        self.assertIs(verdict("GPL-2.0-only WITH Classpath-exception-2.0"), Verdict.ALLOW)
        self.assertIs(verdict("GPL-2.0-only WITH LLVM-exception"), Verdict.REVIEW)
        self.assertIs(verdict("AGPL-3.0-only WITH LLVM-exception"), Verdict.DENY)


class TestInventoryGate(unittest.TestCase):
    def test_policy_passes_when_all_components_allowed(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause"),
                Component("dual", "1.0", "MIT OR AGPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())
        self.assertEqual(report.needs_review, ())
        self.assertEqual([d.verdict for d in report.decisions], [Verdict.ALLOW] * 3)

    def test_policy_fails_with_per_component_decisions(self) -> None:
        components = [
            Component("ok", "1.0", "MIT"),
            Component("copyleft", "2.0", "LGPL-2.1-only"),
            Component("banned", "3.0", "SSPL-1.0 AND MIT"),
            Component("mystery", "4.0", "Proprietary-1.0"),
            Component("broken", "5.0", "MIT AND (Apache-2.0"),
        ]
        report = evaluate_inventory(components, POLICY)
        self.assertFalse(report.passed)
        decisions = {d.component.name: d for d in report.decisions}
        self.assertIs(decisions["ok"].verdict, Verdict.ALLOW)
        self.assertIs(decisions["copyleft"].verdict, Verdict.REVIEW)
        self.assertIn("requires review", decisions["copyleft"].reason)
        self.assertIs(decisions["banned"].verdict, Verdict.DENY)
        self.assertIn("SSPL-1.0 is denylisted", decisions["banned"].reason)
        self.assertIs(decisions["mystery"].verdict, Verdict.DENY)
        self.assertIn("not in any policy list", decisions["mystery"].reason)
        self.assertIs(decisions["broken"].verdict, Verdict.DENY)
        self.assertIn("invalid license expression", decisions["broken"].reason)
        self.assertEqual(
            [d.component.name for d in report.denied], ["banned", "mystery", "broken"]
        )
        self.assertEqual([d.component.name for d in report.needs_review], ["copyleft"])

    def test_review_alone_blocks_gate(self) -> None:
        report = evaluate_inventory([Component("gpl", "1.0", "GPL-3.0-or-later")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())


if __name__ == "__main__":
    unittest.main()
