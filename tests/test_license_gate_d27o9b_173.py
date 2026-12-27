import unittest

from repo_ready.license_gate_d27o9b_173 import (
    FAIL,
    PASS,
    REVIEW,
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
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
    allowed_exceptions=frozenset({"Classpath-exception-2.0"}),
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction((License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(
            str(License("GPL-2.0-only", "Classpath-exception-2.0")),
            "GPL-2.0-only WITH Classpath-exception-2.0",
        )

    def test_license_ref_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("DocumentRef-x:LicenseRef-custom AND GPL-2.0+"),
            Conjunction((License("DocumentRef-x:LicenseRef-custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "ends unexpectedly")
        self.assertRejected("OR MIT", "expected a license identifier")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing '\\)'")
        self.assertRejected("MIT)", "unbalanced")
        self.assertRejected("()", "expected a license identifier")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("MIT Apache-2.0", "unknown operator")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_malformed_with(self) -> None:
        self.assertRejected("GPL-2.0-only WITH", "exception identifier")
        self.assertRejected("GPL-2.0-only WITH OR MIT", "exception identifier")
        self.assertRejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "follow a license")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_precedence(self) -> None:
        # Parsed as MIT OR (Apache-2.0 AND GPL-3.0-only).
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", ["MIT"]))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", ["MIT"]))

    def test_with_exception_requires_accepted_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertFalse(satisfies(expression, ["GPL-2.0-only"]))
        self.assertTrue(satisfies(expression, ["gpl-2.0-only"], ["classpath-exception-2.0"]))

    def test_accepts_parsed_node(self) -> None:
        self.assertTrue(satisfies(parse_expression("MIT AND Apache-2.0"), ["MIT", "Apache-2.0"]))


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory({"requests": "Apache-2.0", "click": "BSD-3-Clause OR MIT"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.decisions], ["click", "requests"])
        self.assertEqual({d.verdict for d in report.decisions}, {PASS})
        self.assertEqual(report.decisions[0].reasons, ("BSD-3-Clause is allowlisted",))

    def test_or_picks_most_favourable_option(self) -> None:
        report = evaluate_inventory({"dual": "AGPL-3.0-only OR MIT"}, POLICY)
        self.assertEqual(report.decisions[0].verdict, PASS)
        self.assertEqual(report.decisions[0].reasons, ("MIT is allowlisted",))

    def test_and_picks_least_favourable_term(self) -> None:
        report = evaluate_inventory({"bundle": "MIT AND (SSPL-1.0 OR AGPL-3.0-only)"}, POLICY)
        decision = report.decisions[0]
        self.assertFalse(report.passed)
        self.assertEqual(decision.verdict, FAIL)
        self.assertEqual(decision.reasons, ("SSPL-1.0 is denylisted",))

    def test_copyleft_review_does_not_fail_gate(self) -> None:
        report = evaluate_inventory({"readline": "GPL-2.0-only AND MIT", "ok": "MIT"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.by_verdict(REVIEW)], ["readline"])
        self.assertEqual(report.by_verdict(REVIEW)[0].reasons, ("GPL-2.0-only requires copyleft review",))

    def test_with_exceptions(self) -> None:
        report = evaluate_inventory(
            {
                "jdk": "GPL-2.0-only WITH Classpath-exception-2.0",
                "llvm": "Apache-2.0 WITH LLVM-exception",
            },
            POLICY,
        )
        verdicts = {d.name: (d.verdict, d.reasons) for d in report.decisions}
        self.assertEqual(
            verdicts["jdk"], (REVIEW, ("GPL-2.0-only WITH Classpath-exception-2.0 requires copyleft review",))
        )
        self.assertEqual(verdicts["llvm"], (FAIL, ("exception LLVM-exception is not allowed",)))

    def test_unlisted_license_fails_closed(self) -> None:
        decision = evaluate_inventory({"mystery": "LicenseRef-Proprietary"}, POLICY).decisions[0]
        self.assertEqual(decision.verdict, FAIL)
        self.assertEqual(decision.reasons, ("LicenseRef-Proprietary is not allowlisted",))

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_inventory({"x": "MIT"}, policy).decisions[0].verdict, FAIL)

    def test_malformed_expression_fails_component(self) -> None:
        report = evaluate_inventory({"broken": "MIT XOR Apache-2.0", "fine": "MIT"}, POLICY)
        broken = report.decisions[0]
        self.assertFalse(report.passed)
        self.assertEqual(broken.verdict, FAIL)
        self.assertIn("invalid license expression", broken.reasons[0])
        self.assertEqual(report.decisions[1].verdict, PASS)


if __name__ == "__main__":
    unittest.main()
