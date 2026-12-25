import unittest

from repo_ready.license_gate_d25o1_078 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_components,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"],
)


class TestParsing(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(node, Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))))

    def test_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(node, And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))))

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (ISC OR Zlib)) OR GPL-3.0-or-later)")
        expected = Or(
            (
                And((License("MIT"), Or((License("ISC"), License("Zlib"))))),
                License("GPL-3.0-or-later"),
            )
        )
        self.assertEqual(node, expected)
        self.assertEqual(str(node), "(MIT AND (ISC OR Zlib)) OR GPL-3.0-or-later")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))

    def test_license_ref_and_or_later(self) -> None:
        node = parse_expression("LicenseRef-Internal AND GPL-2.0+")
        self.assertEqual(node, And((License("LicenseRef-Internal"), License("GPL-2.0+"))))

    def test_syntax_errors(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
            "MIT, Apache-2.0",
            "MIT & Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "(MIT NOT ISC)", "MIT OR ISC BUT Zlib"]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(text)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND Apache-2.0", ["MIT"]))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", ["MIT"]))

    def test_with_exception(self) -> None:
        term = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(term, [term]))
        self.assertTrue(satisfies(term, ["gpl-2.0-only"]))
        self.assertFalse(satisfies(term, ["MIT"]))


class TestPolicyGate(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return POLICY.decide(parse_expression(expression))[0]

    def test_leaf_decisions(self) -> None:
        self.assertEqual(self.decide("mit"), "allow")
        self.assertEqual(self.decide("AGPL-3.0-only"), "deny")
        self.assertEqual(self.decide("MPL-2.0"), "review")
        self.assertEqual(self.decide("WTFPL"), "deny")

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only"), "review")
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(self.decide("LGPL-2.1-only WITH Classpath-exception-2.0"), "review")
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_and_or_combination(self) -> None:
        self.assertEqual(self.decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(self.decide("MIT AND SSPL-1.0"), "deny")
        self.assertEqual(self.decide("SSPL-1.0 OR MIT"), "allow")
        self.assertEqual(self.decide("SSPL-1.0 OR MIT AND MPL-2.0"), "review")
        self.assertEqual(self.decide("(SSPL-1.0 OR MIT) AND (MPL-2.0 OR Apache-2.0)"), "allow")

    def test_inventory_passes(self) -> None:
        report = evaluate_components(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "license": "SSPL-1.0 OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], ["allow", "allow"])
        self.assertEqual(report.summary(), "PASS: 2 allow, 0 review, 0 deny")

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "version": "2.0", "license": "MPL-2.0"},
                {"name": "banned", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "unlicensed"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(decisions["ok"].version, "1.0")
        self.assertEqual(decisions["copyleft"].decision, "review")
        self.assertIn("copyleft review", decisions["copyleft"].reason)
        self.assertEqual(decisions["banned"].decision, "deny")
        self.assertIn("denylist", decisions["banned"].reason)
        self.assertEqual(decisions["broken"].decision, "deny")
        self.assertIn("unknown operator", decisions["broken"].reason)
        self.assertEqual(decisions["unlicensed"].decision, "deny")
        self.assertEqual(report.counts(), {"allow": 1, "review": 1, "deny": 3})
        self.assertEqual(report.summary(), "FAIL: 1 allow, 1 review, 3 deny")

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_components([{"name": "lib", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
