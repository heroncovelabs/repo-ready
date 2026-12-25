import unittest

from repo_ready.license_gate_d25o1_114 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    License,
    LicenseExpressionError,
    LicensePolicy,
    OrExpression,
    alternatives,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpression(
                (
                    License("MIT"),
                    AndExpression((License("Apache-2.0"), License("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC))"),
            AndExpression(
                (
                    OrExpression((License("MIT"), License("Apache-2.0"))),
                    OrExpression((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            OrExpression(
                (
                    License("GPL-2.0-or-later", "Classpath-exception-2.0"),
                    License("MIT"),
                )
            ),
        )

    def test_alternatives_expand_to_dnf(self) -> None:
        options = alternatives(parse_expression("(MIT OR ISC) AND Apache-2.0"))
        self.assertEqual(
            options,
            [
                (License("MIT"), License("Apache-2.0")),
                (License("ISC"), License("Apache-2.0")),
            ],
        )

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT XOR Apache-2.0",
            "MIT & Apache-2.0",
            "MIT and Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def test_nested_and_or(self) -> None:
        expression = "MIT AND (Apache-2.0 OR GPL-3.0-only)"
        self.assertTrue(evaluate(expression, {"MIT", "Apache-2.0"}))
        self.assertFalse(evaluate(expression, {"Apache-2.0", "GPL-3.0-only"}))
        self.assertTrue(evaluate("GPL-3.0-only OR MIT AND ISC", {"MIT", "ISC"}))
        self.assertFalse(evaluate("(GPL-3.0-only OR MIT) AND ISC", {"MIT"}))

    def test_with_exception_requires_exact_term(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertFalse(evaluate(expression, {"GPL-2.0-only"}))
        self.assertTrue(
            evaluate(expression, {"gpl-2.0-only with classpath-exception-2.0"})
        )

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT OR OR ISC", {"MIT"})


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "license": "AGPL-3.0-only OR Apache-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_inventory_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "bad", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        bad = report.decisions[1]
        self.assertEqual(bad.decision, DENY)
        self.assertEqual(bad.reasons, ("AGPL-3.0-only is on the denylist",))

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "lib", "license": "LGPL-2.1-only AND MIT"}], POLICY
        )
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)
        self.assertEqual(
            report.decisions[0].reasons, ("LGPL-2.1-only requires copyleft review",)
        )

    def test_with_exception_entry_overrides_bare_denial(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "cp", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "gpl", "license": "GPL-2.0-only"},
                {"name": "other", "license": "GPL-2.0-only WITH GCC-exception-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(
            [d.decision for d in report.decisions], [ALLOW, DENY, DENY]
        )

    def test_unknown_license_is_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": "WTFPL"}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertEqual(
            report.decisions[0].reasons, ("WTFPL is not on the allowlist",)
        )

    def test_malformed_or_missing_license_fails_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT OR (Apache-2.0"},
                {"name": "missing"},
                {"name": "typed", "license": ["MIT"]},
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], [DENY] * 3)
        self.assertTrue(
            report.decisions[0].reasons[0].startswith("malformed expression:")
        )
        self.assertEqual(report.decisions[1].reasons, ("no license declared",))
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
