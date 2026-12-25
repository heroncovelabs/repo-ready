import unittest

from repo_ready.license_gate_d24e1_191 import (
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

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Or(License("MIT"), And(License("Apache-2.0"), License("GPL-2.0-only"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND GPL-2.0-only"),
            And(Or(License("MIT"), License("Apache-2.0")), License("GPL-2.0-only")),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT AND (BSD-3-Clause OR ISC)) OR Apache-2.0)")
        self.assertEqual(
            node,
            Or(And(License("MIT"), Or(License("BSD-3-Clause"), License("ISC"))), License("Apache-2.0")),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_plus_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("LGPL-2.1+ AND LicenseRef-Custom"),
            And(License("LGPL-2.1+"), License("LicenseRef-Custom")),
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
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT & Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH Foo WITH Bar",
            "MIT Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestSatisfies(unittest.TestCase):
    def test_precedence_changes_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-2.0-only", accepted))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-2.0-only", accepted))

    def test_with_exception_matches_full_term_or_identifier(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"gpl-2.0-only with classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"Classpath-exception-2.0"}))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            satisfies("MIT OR", {"MIT"})


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "version": "2.0", "license": "Apache-2.0 AND (BSD-3-Clause OR GPL-2.0-only)"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "permissive", "license": "MIT OR AGPL-3.0-only"},
                {"name": "copyleft", "license": "MIT AND MPL-2.0"},
                {"name": "denied", "license": "MIT AND AGPL-3.0-only"},
                {"name": "unlisted", "license": "WTFPL"},
                {"name": "missing"},
                {"name": "broken", "license": "MIT XOR ISC"},
            ],
            POLICY,
        )
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["permissive"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, REVIEW)
        self.assertEqual(decisions["copyleft"].reasons, ("MPL-2.0 requires copyleft review",))
        self.assertEqual(decisions["denied"].decision, DENY)
        self.assertEqual(decisions["denied"].reasons, ("AGPL-3.0-only is on the denylist",))
        self.assertEqual(decisions["unlisted"].decision, DENY)
        self.assertEqual(decisions["unlisted"].reasons, ("WTFPL is not on the allowlist",))
        self.assertEqual(decisions["missing"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_with_exception_policy_entry_overrides_base_license(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "jdk-lib", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "plain", "license": "GPL-2.0-only"},
                {"name": "other-exception", "license": "GPL-2.0-only WITH GCC-exception-3.1"},
            ],
            POLICY,
        )
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, DENY, DENY])

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allow=["MIT"], deny=["mit"])
        report = evaluate_inventory([{"name": "x", "license": "MIT"}], policy)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)


if __name__ == "__main__":
    unittest.main()
