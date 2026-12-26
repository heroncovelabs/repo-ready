import json
import unittest

from repo_ready.license_gate_d25o6b_134 import (
    MAX_NESTING,
    CompoundExpression,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "Apache-2.0 WITH LLVM-exception"],
    denylist=["AGPL-3.0-only", "GPL-3.0-only"],
    copyleft_review=["MPL-2.0", "GPL-2.0-only WITH Classpath-exception-2.0", "GPL-2.0-or-later"],
)


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        a, b, c = License("A"), License("B"), License("C")
        self.assertEqual(
            parse_expression("A OR B AND C"),
            CompoundExpression("OR", (a, CompoundExpression("AND", (b, c)))),
        )
        self.assertEqual(
            parse_expression("A AND B OR C"),
            CompoundExpression("OR", (CompoundExpression("AND", (a, b)), c)),
        )

    def test_parentheses_override_precedence(self) -> None:
        a, b, c = License("A"), License("B"), License("C")
        self.assertEqual(
            parse_expression("(A OR B) AND C"),
            CompoundExpression("AND", (CompoundExpression("OR", (a, b)), c)),
        )
        self.assertEqual(parse_expression("((A))"), a)

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            CompoundExpression(
                "OR", (License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))
            ),
        )

    def test_lowercase_operators_and_references(self) -> None:
        self.assertEqual(
            parse_expression("MIT or DocumentRef-x:LicenseRef-y"),
            CompoundExpression("OR", (License("MIT"), License("DocumentRef-x:LicenseRef-y"))),
        )

    def test_rendering_round_trips(self) -> None:
        parsed = parse_expression("(A OR B WITH e) AND (C OR D AND E+)")
        self.assertEqual(parse_expression(str(parsed)), parsed)

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "AND",
            "MIT AND",
            "OR MIT",
            "MIT AND OR ISC",
            "()",
            "(MIT",
            "MIT)",
            "(MIT OR ISC",
            "MIT (ISC)",
            "MIT WITH",
            "MIT WITH (x)",
            "MIT WITH a WITH b",
            "(MIT) WITH x",
            "MIT WITH x+",
            "MIT, ISC",
            "MIT/ISC",
            "LicenseRef-",
            "NONE",
            "NOASSERTION",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "&&", "|", "+", "And", "ISC"):
            with self.subTest(operator=operator):
                for text in (f"MIT {operator} BSD-3-Clause", f"(MIT {operator} BSD-3-Clause)"):
                    with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                        parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 1, ["MIT"]):
            with self.subTest(value=value), self.assertRaises(LicenseExpressionError):
                parse_expression(value)

    def test_nesting_limit(self) -> None:
        accepted = "(" * MAX_NESTING + "MIT" + ")" * MAX_NESTING
        self.assertEqual(parse_expression(accepted), License("MIT"))
        with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
            parse_expression("(" * 100_000 + "MIT" + ")" * 100_000)


class TestEvaluateExpression(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        cases = (
            ("A OR B AND C", {"A"}, True),
            ("(A OR B) AND C", {"A"}, False),
            ("(A OR B) AND C", {"B", "C"}, True),
            ("A AND B OR C", {"C"}, True),
            ("A AND (B OR C)", {"C"}, False),
            ("A AND (B OR (C AND D))", {"A", "C", "D"}, True),
            ("A AND (B OR (C AND D))", {"A", "C"}, False),
        )
        for text, allowed, expected in cases:
            with self.subTest(text=text, allowed=allowed):
                self.assertIs(evaluate_expression(text, allowed), expected)

    def test_with_exception_must_be_allowed_explicitly(self) -> None:
        text = "Apache-2.0 WITH LLVM-exception"
        self.assertTrue(evaluate_expression(text, [text]))
        self.assertFalse(evaluate_expression(text, ["Apache-2.0"]))
        self.assertFalse(evaluate_expression("Apache-2.0", [text]))

    def test_identifier_equivalence(self) -> None:
        self.assertTrue(evaluate_expression("mit", ["MIT"]))
        self.assertTrue(evaluate_expression("Apache-2.0+", ["Apache-2.0"]))
        self.assertTrue(evaluate_expression("GPL-2.0+", ["GPL-2.0-or-later"]))
        self.assertTrue(evaluate_expression("LGPL-2.1", ["LGPL-2.1-only"]))
        self.assertFalse(evaluate_expression("GPL-2.0+", ["GPL-2.0-only"]))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", ["MIT"])


class TestLicensePolicy(unittest.TestCase):
    def test_decisions(self) -> None:
        cases = {
            "MIT": "allow",
            "MPL-2.0": "review",
            "GPL-3.0": "deny",
            "Made-Up-1.0": "deny",
            "MIT OR GPL-3.0-only": "allow",
            "MIT AND GPL-3.0-only": "deny",
            "MIT AND MPL-2.0": "review",
            "MPL-2.0 OR GPL-3.0-only": "review",
            "MPL-2.0 AND GPL-3.0-only": "deny",
            "Apache-2.0 WITH LLVM-exception": "allow",
            "MIT WITH Unlisted-exception": "deny",
            "GPL-2.0 WITH Classpath-exception-2.0": "review",
            "GPL-2.0-only": "deny",
            "GPL-3.0-only WITH GCC-exception-3.1": "deny",
            "GPL-2.0+ WITH Classpath-exception-2.0": "review",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(POLICY.evaluate(text)[0], expected)

    def test_exception_entry_overrides_bare_license(self) -> None:
        policy = LicensePolicy(allowlist=["GPL-3.0-only WITH e"], denylist=["GPL-3.0-only"])
        self.assertEqual(policy.evaluate("GPL-3.0-only WITH e")[0], "allow")
        self.assertEqual(policy.evaluate("GPL-3.0-only")[0], "deny")

    def test_strictest_list_wins(self) -> None:
        policy = LicensePolicy(["A", "B"], ["A"], ["A", "B"])
        self.assertEqual(policy.evaluate("A")[0], "deny")
        self.assertEqual(policy.evaluate("B")[0], "review")

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(LicensePolicy().evaluate("MIT"), ("deny", "MIT is not on the allowlist"))

    def test_reason_names_deciding_licenses(self) -> None:
        self.assertEqual(
            POLICY.evaluate("MIT AND GPL-3.0-only AND Made-Up-1.0"),
            ("deny", "GPL-3.0-only is denylisted; Made-Up-1.0 is not on the allowlist"),
        )
        self.assertEqual(POLICY.evaluate("GPL-3.0-only OR MIT"), ("allow", "MIT is allowlisted"))

    def test_invalid_policy(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(denylist=["GPL 3"])
        with self.assertRaisesRegex(ValueError, "single license"):
            LicensePolicy(copyleft_review=["MIT OR ISC"])


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "license": "GPL-3.0-only OR Apache-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, "allow")

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "MPL-2.0"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "review")

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "z", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "a", "license": "MIT"},
                {"name": "m", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(payload["decision"], "deny")
        self.assertEqual(payload["counts"], {"allow": 1, "review": 1, "deny": 1})
        self.assertEqual(
            payload["components"][0],
            {
                "name": "z",
                "version": "2",
                "license": "AGPL-3.0-only",
                "decision": "deny",
                "reason": "AGPL-3.0-only is denylisted",
            },
        )
        self.assertEqual([c.name for c in report.components], ["z", "a", "m"])
        self.assertEqual(report.components[2].reason, "MPL-2.0 requires copyleft review")

    def test_missing_or_malformed_license_is_denied(self) -> None:
        for value in (None, " ", "MIT OR", "MIT XOR ISC", "NOASSERTION", ["MIT"]):
            with self.subTest(value=value):
                report = evaluate_inventory(
                    [{"name": "bad", "license": value}, {"name": "ok", "license": "MIT"}], POLICY
                )
                self.assertEqual([c.decision for c in report.components], ["deny", "allow"])
                self.assertFalse(report.passed)
        self.assertEqual(
            evaluate_inventory([{"name": "bad"}], POLICY).components[0].reason,
            "no license declared",
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_inventory(self) -> None:
        for components in ("MIT", {"a": "MIT"}, None, ["a"], [{"name": "a", "version": 1}]):
            with self.subTest(components=components), self.assertRaises(TypeError):
                evaluate_inventory(components, POLICY)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"license": "MIT"}], POLICY)


if __name__ == "__main__":
    unittest.main()
