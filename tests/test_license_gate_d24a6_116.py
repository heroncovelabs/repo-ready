import unittest

from repo_ready.license_gate_d24a6_116 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    Component,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"GPL-3.0-only", "AGPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"}),
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            tree,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-3.0-only"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))")
        self.assertIsInstance(tree, AndExpression)
        self.assertEqual(str(tree), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0)")

    def test_with_exception_and_or_later(self) -> None:
        tree = parse_expression("GPL-2.0+ WITH Classpath-exception-2.0")
        self.assertEqual(tree, LicenseTerm("GPL-2.0", or_later=True, exception="Classpath-exception-2.0"))

    def test_license_ref_ids(self) -> None:
        tree = parse_expression("DocumentRef-spdx:LicenseRef-custom OR LicenseRef-acme")
        self.assertEqual(str(tree), "DocumentRef-spdx:LicenseRef-custom OR LicenseRef-acme")

    def test_syntax_errors_raise_dedicated_error(self) -> None:
        malformed = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT AND OR Apache-2.0",
            "MIT WITH",
            "MIT WITH (Foo)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT WITH A WITH B",
            "MIT, Apache-2.0",
            "MIT && Apache-2.0",
        ]
        for text in malformed:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_rejected(self) -> None:
        for text in ["MIT and Apache-2.0", "MIT XOR Apache-2.0", "MIT Or Apache-2.0", "MIT / Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_or_picks_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR GPL-3.0-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MIT AND GPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)

    def test_nested_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("(GPL-3.0-only OR (MPL-2.0 AND (MIT OR AGPL-3.0-only)))", POLICY).decision,
            REVIEW,
        )

    def test_with_exception_term_overrides_bare_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, REVIEW)
        verdict = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, ALLOW)
        self.assertIn("allowlisted", verdict.reasons[0])

    def test_exception_falls_back_to_license_id(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0-only WITH GCC-exception-3.1", POLICY).decision, DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        verdict = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(verdict.decision, DENY)
        self.assertIn("not on any policy list", verdict.reasons[0])

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allow=frozenset({"MIT"}), deny=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_with_allowed_and_review_components(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.31.0", "Apache-2.0"),
                Component("certifi", "2024.2.2", "MPL-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR GPL-3.0-only"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.decisions], ["certifi", "click", "requests"])
        self.assertEqual([d.decision for d in report.decisions], [REVIEW, ALLOW, ALLOW])
        self.assertEqual([d.name for d in report.needs_review], ["certifi"])

    def test_gate_fails_on_denied_components(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("copyleft", "1.0", "MIT AND AGPL-3.0-only"),
                Component("broken", "1.0", "MIT ANDD Apache-2.0"),
                Component("missing", "1.0", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["copyleft"].decision, DENY)
        self.assertIn("AGPL-3.0-only: denylisted (AGPL-3.0-only)", decisions["copyleft"].reasons)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))
        self.assertEqual({d.name for d in report.denied}, {"copyleft", "broken", "missing"})


if __name__ == "__main__":
    unittest.main()
