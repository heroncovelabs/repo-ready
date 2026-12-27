import unittest

from repo_ready.license_gate_d27o9a_058 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    With,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-only"}),
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(
            parse_expression("LicenseRef-acme-internal"), License("LicenseRef-acme-internal")
        )

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only"),
            Or(License("MIT"), And(License("Apache-2.0"), License("GPL-3.0-only"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR GPL-3.0-only"),
            Or(And(License("MIT"), License("Apache-2.0")), License("GPL-3.0-only")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (GPL-3.0-only)))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("GPL-3.0-only")),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0 OR BSD-3-Clause"),
            Or(
                And(License("MIT"), With(License("GPL-2.0-only"), "Classpath-exception-2.0")),
                License("BSD-3-Clause"),
            ),
        )

    def test_syntax_errors(self) -> None:
        for expression in (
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
            "GPL-2.0-only WITH Exception+",
            "-MIT",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT, BSD-3-Clause"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_precedence(self) -> None:
        allowed = {"MIT"}
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", allowed))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", allowed))
        self.assertTrue(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", {"apache-2.0", "gpl-3.0-only"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"MIT"}))


class TestEvaluateInventory(unittest.TestCase):
    def _decisions(self, components: list[dict[str, str]]) -> dict[str, str]:
        report = evaluate_inventory(components, POLICY)
        return {d.name: d.decision for d in report.decisions}

    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
                {"name": "classpath", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "allow")
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "allow"])
        self.assertEqual(report.decisions[1].reason, "MIT is on the allowlist")

    def test_policy_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "mit"},
                {"name": "agpl", "license": "MIT AND AGPL-3.0-only"},
                {"name": "unlisted", "license": "Zlib"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual(
            {d.name: d.decision for d in report.decisions},
            {"ok": "allow", "agpl": "deny", "unlisted": "deny"},
        )
        self.assertEqual(report.decisions[1].reason, "AGPL-3.0-only is on the denylist")
        self.assertEqual(report.decisions[2].reason, "Zlib is not on the allowlist")

    def test_copyleft_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "gpl", "license": "GPL-3.0-only"},
                {"name": "mixed", "license": "(LGPL-2.1-only OR SSPL-1.0) AND MIT"},
                {"name": "other-exception", "license": "GPL-2.0-only WITH Autoconf-exception-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["review", "review", "review"])
        self.assertEqual(report.decisions[0].reason, "GPL-3.0-only requires copyleft review")

    def test_nested_precedence_decisions(self) -> None:
        self.assertEqual(
            self._decisions(
                [
                    {"name": "a", "license": "MIT OR AGPL-3.0-only AND GPL-3.0-only"},
                    {"name": "b", "license": "(MIT OR AGPL-3.0-only) AND GPL-3.0-only"},
                    {"name": "c", "license": "((SSPL-1.0 OR (BSD-3-Clause AND Apache-2.0)))"},
                ]
            ),
            {"a": "allow", "b": "review", "c": "allow"},
        )

    def test_malformed_and_missing_expressions_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT XOR Apache-2.0"},
                {"name": "unbalanced", "license": "(MIT"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "deny")
        for decision in report.decisions:
            with self.subTest(name=decision.name):
                self.assertEqual(decision.decision, "deny")
                self.assertTrue(decision.reason.startswith("invalid license expression:"))

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decisions, ())


if __name__ == "__main__":
    unittest.main()
