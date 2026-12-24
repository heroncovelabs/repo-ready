import unittest

from repo_ready.license_gate_m23_a04 import (
    And,
    License,
    LicenseExpressionError,
    Or,
    evaluate_inventory,
    evaluate_policy,
    parse_expression,
)


class ParseTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("A OR B AND C"),
            Or(License("A"), And(License("B"), License("C"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("(A OR B) AND (C OR (D AND E))"),
            And(Or(License("A"), License("B")), Or(License("C"), And(License("D"), License("E")))),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            License("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_evaluate(self) -> None:
        tree = parse_expression("(MIT OR GPL-3.0-only) AND Apache-2.0")
        self.assertTrue(evaluate_policy(tree, lambda l: l.id in {"MIT", "Apache-2.0"}))
        self.assertFalse(evaluate_policy(tree, lambda l: l.id == "MIT"))

    def test_syntax_errors(self) -> None:
        for bad in ["", "  ", "MIT AND", "(MIT", "MIT)", "MIT XOR Apache-2.0", "MIT and Apache-2.0",
                    "AND MIT", "MIT WITH", "MIT WITH AND", "()", "MIT OR OR GPL", "MIT $", "(MIT) WITH x"]:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class GateTests(unittest.TestCase):
    def run_gate(self, expr, **kw):
        res = evaluate_inventory([{"name": "p", "version": "1", "license": expr}], **kw)
        return res, res.decisions[0].decision

    def test_allowed(self) -> None:
        res, d = self.run_gate("MIT OR GPL-3.0-only", allowlist=["MIT"], copyleft=["GPL-3.0-only"])
        self.assertEqual(d, "allowed")
        self.assertTrue(res.passed)

    def test_denied(self) -> None:
        res, d = self.run_gate("MIT AND AGPL-3.0-only", allowlist=["MIT", "AGPL-3.0-only"], denylist=["AGPL-3.0-only"])
        self.assertEqual(d, "denied")
        self.assertFalse(res.passed)

    def test_or_avoids_denied(self) -> None:
        _, d = self.run_gate("MIT OR AGPL-3.0-only", allowlist=["MIT"], denylist=["AGPL-3.0-only"])
        self.assertEqual(d, "allowed")

    def test_review(self) -> None:
        res, d = self.run_gate("GPL-3.0-only", allowlist=["MIT"], copyleft=["GPL-3.0-only"])
        self.assertEqual(d, "review")
        self.assertFalse(res.passed)

    def test_not_allowed(self) -> None:
        _, d = self.run_gate("BSD-3-Clause", allowlist=["MIT"])
        self.assertEqual(d, "not_allowed")

    def test_with_exception_allowlisted(self) -> None:
        _, d = self.run_gate(
            "GPL-2.0-only WITH Classpath-exception-2.0",
            allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"],
            copyleft=["GPL-2.0-only"],
        )
        self.assertEqual(d, "allowed")
        _, d = self.run_gate("GPL-2.0-only WITH Classpath-exception-2.0", copyleft=["GPL-2.0-only"])
        self.assertEqual(d, "review")

    def test_invalid_fails_closed(self) -> None:
        res, d = self.run_gate("MIT XOR GPL", allowlist=["MIT"])
        self.assertEqual(d, "invalid")
        self.assertFalse(res.passed)
        _, d = self.run_gate(None, allowlist=["MIT"])
        self.assertEqual(d, "invalid")

    def test_policy_string_or_compound_rejected(self) -> None:
        for kw in ({"denylist": "AGPL-3.0-only"}, {"allowlist": ["MIT OR Apache-2.0"]}, {"copyleft": [5]}):
            with self.subTest(kw=kw):
                with self.assertRaises(LicenseExpressionError):
                    evaluate_inventory([], **kw)

    def test_bad_policy_entry(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_inventory([], allowlist=[""])


if __name__ == "__main__":
    unittest.main()
