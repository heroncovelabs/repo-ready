import unittest

from repo_ready.license_gate_d25o3_110 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
    review_exceptions={"Classpath-exception-2.0"},
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression(" MIT "), License("MIT"))

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", or_later=True))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Or((License("MIT"), And((License("Apache-2.0"), License("GPL-2.0-only"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("GPL-2.0-only"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")
        self.assertEqual(
            node,
            Or(
                (
                    And((License("MIT"), Or((License("BSD-3-Clause"), License("ISC"))))),
                    License("Apache-2.0"),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0"),
            And((License("MIT"), License("GPL-2.0-only", exception="Classpath-exception-2.0"))),
        )

    def test_license_ref_ids(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme OR DocumentRef-spdx:LicenseRef-x"),
            Or((License("LicenseRef-acme"), License("DocumentRef-spdx:LicenseRef-x"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT WITH Classpath-exception-2.0+",
            "MIT Apache-2.0",
            "MIT, Apache-2.0",
            "MIT/Apache-2.0",
            "foo:bar",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT || BSD-3-Clause"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_names_unknown_operator(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def decision(self, text: str) -> str:
        return evaluate_expression(text, POLICY)[0]

    def test_single_terms(self) -> None:
        self.assertEqual(self.decision("MIT"), ALLOW)
        self.assertEqual(self.decision("mit"), ALLOW)
        self.assertEqual(self.decision("GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decision("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decision("Unlisted-1.0"), DENY)

    def test_or_picks_most_favourable(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decision("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)

    def test_and_picks_least_favourable(self) -> None:
        self.assertEqual(self.decision("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decision("MIT AND SSPL-1.0"), DENY)

    def test_nested_precedence(self) -> None:
        # AND binds first: MIT OR (Apache-2.0 AND SSPL-1.0) -> MIT is available.
        self.assertEqual(self.decision("MIT OR Apache-2.0 AND SSPL-1.0"), ALLOW)
        # Grouping forces SSPL-1.0 into every choice.
        self.assertEqual(self.decision("(MIT OR Apache-2.0) AND SSPL-1.0"), DENY)
        self.assertEqual(
            self.decision("(SSPL-1.0 OR (MIT AND (GPL-2.0-only OR BSD-3-Clause))) AND Apache-2.0"),
            ALLOW,
        )

    def test_with_exception_clears_review(self) -> None:
        decision, reason = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision, ALLOW)
        self.assertIn("Classpath-exception-2.0", reason)

    def test_unaccepted_exception_still_needs_review(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)

    def test_exception_does_not_lift_deny(self) -> None:
        self.assertEqual(self.decision("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow={"MIT"}, deny={"mit"})
        self.assertEqual(evaluate_expression("MIT", policy)[0], DENY)

    def test_or_later_matches_base_id(self) -> None:
        self.assertEqual(self.decision("GPL-2.0-only+"), REVIEW)

    def test_reason_names_deciding_term(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND SSPL-1.0", POLICY)[1], "SSPL-1.0 is denylisted")


class TestEvaluateInventory(unittest.TestCase):
    def test_policy_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "jdk-lib", "version": "1.0", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "dual", "version": "3.1", "license": "MIT OR AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(report.denied, ())
        self.assertEqual(report.needs_review, ())

    def test_policy_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "copyleft", "version": "2", "license": "LGPL-2.1-only"},
                {"name": "banned", "version": "3", "license": "SSPL-1.0"},
                {"name": "broken", "version": "4", "license": "MIT XOR GPL-2.0-only"},
                {"name": "missing", "version": "5"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertEqual(by_name["copyleft"].decision, REVIEW)
        self.assertEqual(by_name["copyleft"].reason, "LGPL-2.1-only requires copyleft review")
        self.assertEqual(by_name["banned"].decision, DENY)
        self.assertEqual(by_name["broken"].decision, DENY)
        self.assertIn("invalid license expression", by_name["broken"].reason)
        self.assertEqual(by_name["missing"].decision, DENY)
        self.assertEqual(by_name["missing"].expression, "")
        self.assertEqual([d.name for d in report.denied], ["banned", "broken", "missing"])
        self.assertEqual([d.name for d in report.needs_review], ["copyleft"])

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([{"name": "x", "version": "1", "license": "GPL-2.0-only"}], POLICY)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
