import unittest

from repo_ready.license_gate_d26o7b_158 import (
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
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class TestParsePrecedence(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or((And((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And((Or((License("MIT"), License("Apache-2.0"))), Or((License("BSD-3-Clause"), License("ISC"))))),
        )

    def test_precedence_changes_evaluation(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND Apache-2.0", accepted))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", accepted))

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )
        self.assertEqual(str(License("GPL-2.0-only", "Classpath-exception-2.0")), "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: object, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(text)  # type: ignore[arg-type]
        self.assertIn(message, str(ctx.exception))

    def test_empty(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")

    def test_dangling_and_doubled_operators(self) -> None:
        self.assertRejected("MIT AND", "end of expression")
        self.assertRejected("OR MIT", "expected license id")
        self.assertRejected("MIT AND OR Apache-2.0", "expected license id")
        self.assertRejected("MIT WITH", "exception id")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "unbalanced '('")
        self.assertRejected("MIT OR Apache-2.0)", "unbalanced ')'")
        self.assertRejected("()", "expected license id")

    def test_with_requires_single_license(self) -> None:
        self.assertRejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0", "WITH must follow")

    def test_invalid_characters(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")
        self.assertRejected("MIT OR -foo", "invalid license id")

    def test_non_string(self) -> None:
        self.assertRejected(None, "must be a string")


class TestPolicyDecisions(unittest.TestCase):
    def test_term_lists(self) -> None:
        self.assertEqual(POLICY.decide("mit")[0], ALLOW)
        self.assertEqual(POLICY.decide("MPL-2.0")[0], REVIEW)
        self.assertEqual(POLICY.decide("AGPL-3.0-only")[0], DENY)
        self.assertEqual(POLICY.decide("WTFPL"), (DENY, "WTFPL is not in the policy"))

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(POLICY.decide("AGPL-3.0-only OR MIT")[0], ALLOW)
        self.assertEqual(POLICY.decide("MIT AND MPL-2.0")[0], REVIEW)
        self.assertEqual(POLICY.decide("MIT AND (SSPL-1.0 OR MPL-2.0)")[0], REVIEW)
        self.assertEqual(POLICY.decide("MIT AND SSPL-1.0 OR AGPL-3.0-only")[0], DENY)

    def test_with_exception_matches_full_term_before_base_license(self) -> None:
        self.assertEqual(
            POLICY.decide("GPL-2.0-only WITH Classpath-exception-2.0"),
            (ALLOW, "GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted"),
        )
        self.assertEqual(
            POLICY.decide("GPL-2.0-only WITH GCC-exception-2.0"),
            (REVIEW, "GPL-2.0-only is copyleft and needs review"),
        )
        self.assertTrue(satisfies("GPL-2.0-only WITH GCC-exception-2.0", {"GPL-2.0-only"}))
        self.assertFalse(satisfies("GPL-2.0-only", {"GPL-2.0-only WITH Classpath-exception-2.0"}))


class TestInventoryGate(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "AGPL-3.0-only OR MIT"},
                {"name": "certifi", "version": "2024.2.2", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, REVIEW])
        self.assertEqual([d.name for d in report.needs_review], ["certifi"])
        self.assertEqual(report.denied, ())

    def test_failing_inventory_is_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "agpl", "version": "1", "license": "MIT AND AGPL-3.0-only"},
                {"name": "broken", "version": "1", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "1"},
                {"name": "unknown", "version": "1", "license": "Unlicense"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["agpl", "broken", "missing", "unknown"])
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["agpl"].reason, "AGPL-3.0-only is denylisted")
        self.assertIn("malformed license expression: unknown operator 'XOR'", by_name["broken"].reason)
        self.assertEqual(by_name["missing"].reason, "no license expression declared")
        self.assertEqual(by_name["unknown"].reason, "Unlicense is not in the policy")


if __name__ == "__main__":
    unittest.main()
