import unittest

from repo_ready.license_gate_d24e1_028 import (
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-3.0-only", "LGPL-2.1-or-later"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), Conjunction((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(tree.operands[0].key, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            Conjunction((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )

    def test_syntax_errors(self) -> None:
        bad = [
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
            "MIT WITH",
            "(MIT) WITH Foo-exception",
            "MIT WITH AND",
            "MIT, Apache-2.0",
            "MIT / Apache-2.0",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operator_message(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")


class TestSatisfies(unittest.TestCase):
    def test_precedence_in_evaluation(self) -> None:
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND BSD-3-Clause", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND BSD-3-Clause", {"MIT"}))
        self.assertTrue(satisfies("(MIT OR Apache-2.0) AND BSD-3-Clause", {"apache-2.0", "BSD-3-Clause"}))

    def test_with_exception_matches_identifier_or_full_key(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertFalse(satisfies(expression, {"MIT"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "GPL-3.0-only OR MIT"},
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "allow"])
        self.assertEqual(report.outcome, "pass")
        self.assertTrue(report.passed)

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "readline", "license": "MIT AND (GPL-3.0-only OR LGPL-2.1-or-later)"}], POLICY
        )
        decision = report.decisions[0]
        self.assertEqual(decision.decision, "review")
        self.assertEqual(decision.reasons, ("GPL-3.0-only requires copyleft review",))
        self.assertEqual(report.outcome, "review")
        self.assertFalse(report.passed)

    def test_denylist_and_unlisted_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "server", "license": "MIT AND AGPL-3.0-only"},
                {"name": "mystery", "license": "WTFPL"},
                {"name": "plain-gpl2", "license": "GPL-2.0-only"},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["server"].decision, "deny")
        self.assertEqual(decisions["server"].reasons, ("AGPL-3.0-only is on the denylist",))
        self.assertEqual(decisions["mystery"].decision, "deny")
        self.assertEqual(decisions["mystery"].reasons, ("WTFPL is not on any policy list",))
        self.assertEqual(decisions["plain-gpl2"].decision, "deny")
        self.assertEqual(decisions["ok"].decision, "allow")
        self.assertEqual(report.outcome, "fail")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].decision, "deny")

    def test_malformed_or_missing_expression_fails_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        for decision in report.decisions:
            self.assertEqual(decision.decision, "deny")
            self.assertTrue(decision.reasons[0].startswith("malformed license expression:"))
        self.assertEqual(report.outcome, "fail")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
