import unittest

from repo_ready.license_gate_d24a6_152 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"GPL-2.0-only", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            Conjunction((Disjunction((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)))"),
            Conjunction((License("MIT"), Disjunction((License("ISC"), License("Zlib"))))),
        )

    def test_with_exception_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Classpath-exception-2.0 OR LicenseRef-Custom"),
            Disjunction((License("GPL-2.0+", "Classpath-exception-2.0"), License("LicenseRef-Custom"))),
        )

    def test_syntax_errors(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", accepted))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", accepted))

    def test_with_exception(self) -> None:
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"gpl-2.0-only"}))
        self.assertTrue(
            evaluate_expression(
                "GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only WITH Classpath-exception-2.0"}
            )
        )
        self.assertFalse(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", {"MIT"}))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class TestInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "license": "GPL-2.0-only OR Apache-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.status, ALLOW)
        self.assertEqual(result.decisions[1].reasons, ("Apache-2.0: allowlisted",))

    def test_per_component_decisions(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT AND BSD-3-Clause"},
                {"name": "lgpl", "license": "MIT AND LGPL-2.1-only"},
                {"name": "gpl", "license": "GPL-2.0-only"},
                {"name": "classpath", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "unknown", "license": "WTFPL"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        decisions = {d.name: d.decision for d in result.decisions}
        self.assertEqual(
            decisions,
            {
                "ok": ALLOW,
                "lgpl": REVIEW,
                "gpl": DENY,
                "classpath": ALLOW,
                "unknown": DENY,
                "broken": DENY,
                "missing": DENY,
            },
        )
        by_name = {d.name: d for d in result.decisions}
        self.assertEqual(by_name["lgpl"].reasons, ("LGPL-2.1-only: copyleft review required",))
        self.assertEqual(by_name["unknown"].reasons, ("WTFPL: not in allowlist",))
        self.assertIn("malformed expression", by_name["broken"].reasons[0])
        self.assertFalse(result.passed)
        self.assertEqual(result.status, DENY)

    def test_review_only_does_not_pass(self) -> None:
        result = evaluate_inventory([{"name": "m", "license": "MPL-2.0 OR AGPL-3.0-only"}], POLICY)
        self.assertEqual(result.status, REVIEW)
        self.assertFalse(result.passed)

    def test_denylist_overrides_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"mit"}))
        result = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(result.decisions[0].decision, DENY)


if __name__ == "__main__":
    unittest.main()
