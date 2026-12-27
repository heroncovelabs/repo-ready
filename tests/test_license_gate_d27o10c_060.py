import unittest

from repo_ready.license_gate_d27o10c_060 import (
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
    deny=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only"}),
)


def decide(text: str) -> str:
    return evaluate_expression(parse_expression(text), POLICY)[0]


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
        parsed = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            parsed,
            Disjunction((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(parsed), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            Conjunction((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assertRejected("")
        self.assertRejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0")
        self.assertRejected("MIT OR Apache-2.0)")
        self.assertRejected("()")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND")
        self.assertRejected("OR MIT")
        self.assertRejected("MIT AND OR Apache-2.0")
        self.assertRejected("MIT WITH")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0")
        self.assertRejected("MIT and Apache-2.0")
        self.assertRejected("MIT Apache-2.0")
        self.assertRejected("MIT & Apache-2.0")
        self.assertRejected("MIT/Apache-2.0")

    def test_with_requires_single_license(self) -> None:
        self.assertRejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0")
        self.assertRejected("GPL-2.0-only WITH AND")

    def test_non_string(self) -> None:
        self.assertRejected(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("Unlisted-1.0"), DENY)

    def test_or_picks_best_and_takes_worst(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only AND (MIT OR Apache-2.0)"), DENY)
        self.assertEqual(decide("(AGPL-3.0-only OR GPL-2.0-only) AND (MIT OR (BSD-3-Clause))"), REVIEW)

    def test_with_exception_allowlisted_pairing(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_with_exception_falls_back_to_base(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_denied_exception_pairing(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT WITH Bad-exception"}))
        decision, reason = evaluate_expression(parse_expression("MIT WITH Bad-exception"), policy)
        self.assertEqual(decision, DENY)
        self.assertIn("denylisted", reason)


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "left-pad", "version": "1.0.0", "license": "MIT"},
                {"name": "jdk-lib", "version": "2.1", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "Apache-2.0"},
                {"name": "copyleft", "version": "2", "license": "LGPL-2.1-only"},
                {"name": "bad", "version": "3", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["copyleft"].decision, REVIEW)
        self.assertIn("needs review", by_name["copyleft"].reason)
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertEqual(by_name["bad"].reason, "AGPL-3.0-only: denylisted")

    def test_review_blocks_pass(self) -> None:
        report = evaluate_inventory([{"name": "gpl", "version": "1", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_malformed_or_missing_license_fails_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "broken", "version": "1", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, DENY)
        for item in report.decisions:
            self.assertEqual(item.decision, DENY)
            self.assertIn("invalid license expression", item.reason)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
