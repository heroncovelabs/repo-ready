import unittest

from repo_ready.license_gate_d25o6a_034 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


def decide(expression: str) -> tuple:
    report = evaluate_inventory([{"name": "pkg", "license": expression}], POLICY)
    item = report.decisions[0]
    return item.decision, item.reasons


class ParseTests(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme-1"),
            And(License("GPL-2.0+"), License("LicenseRef-acme-1")),
        )


class SyntaxErrorTests(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, message):
            parse_expression(expression)

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")

    def test_invalid_character(self) -> None:
        self.assertRejected("MIT / Apache-2.0", "unexpected character '/'")
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "ended")
        self.assertRejected("OR MIT", "expected an identifier, found 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "ended")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected '\\)'")
        self.assertRejected("()", "found '\\)'")

    def test_with_misuse(self) -> None:
        self.assertRejected("(MIT OR ISC) WITH Classpath-exception-2.0", "single license")
        self.assertRejected("MIT WITH", "ended")
        self.assertRejected("MIT WITH AND", "found 'AND'")

    def test_non_string(self) -> None:
        self.assertRejected(None, "string")  # type: ignore[arg-type]


class SatisfiesTests(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        accepted = {"mit"}
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND AGPL-3.0-only", accepted))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", accepted))

    def test_with_exception_matches_full_term_or_bare_id(self) -> None:
        term = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(term, {term}))
        self.assertTrue(satisfies(term, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(term, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class PolicyTests(unittest.TestCase):
    def test_allowlisted_passes(self) -> None:
        self.assertEqual(decide("mit"), (ALLOW, ("mit: on allowlist",)))

    def test_or_picks_least_severe(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR Apache-2.0"), (ALLOW, ("Apache-2.0: on allowlist",)))

    def test_and_takes_most_severe(self) -> None:
        self.assertEqual(
            decide("MIT AND (GPL-3.0-or-later OR AGPL-3.0-only)"),
            (REVIEW, ("GPL-3.0-or-later: copyleft requires review",)),
        )

    def test_denylist_and_unknown_fail(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only"), (DENY, ("AGPL-3.0-only: on denylist",)))
        self.assertEqual(decide("SSPL-1.0 AND MIT"), (DENY, ("SSPL-1.0: not on allowlist",)))

    def test_with_exception_term_overrides_base_id(self) -> None:
        self.assertEqual(
            decide("GPL-2.0-only WITH Classpath-exception-2.0"),
            (ALLOW, ("GPL-2.0-only WITH Classpath-exception-2.0: on allowlist",)),
        )
        self.assertEqual(
            decide("GPL-2.0-only WITH GCC-exception-2.0"),
            (REVIEW, ("GPL-2.0-only WITH GCC-exception-2.0: copyleft requires review",)),
        )

    def test_malformed_and_missing_fail_closed(self) -> None:
        decision, reasons = decide("MIT XOR Apache-2.0")
        self.assertEqual(decision, DENY)
        self.assertIn("malformed license expression: unknown operator 'XOR'", reasons[0])
        report = evaluate_inventory([{"name": "bare"}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_inventory_gate_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.status, ALLOW)
        self.assertTrue(report.passed)

    def test_inventory_gate_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "LGPL-2.1-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual([item.name for item in report.decisions], ["a", "b", "c"])
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, REVIEW, DENY])
        self.assertEqual(report.status, DENY)
        self.assertFalse(report.passed)

    def test_review_only_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "b", "license": "GPL-2.0-only"}], POLICY)
        self.assertEqual(report.status, REVIEW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
