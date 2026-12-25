import unittest

from repo_ready.license_gate_d24e1_152 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    deny=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"}),
)


class TestParse(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib)))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_plus_identifiers(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-acme AND GPL-2.0+"),
            And((License("LicenseRef-acme"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT AND AND Apache-2.0",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT Apache-2.0",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT & Apache-2.0", "MIT || Apache-2.0"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluate(unittest.TestCase):
    def setUp(self) -> None:
        self.accepted = {"MIT", "BSD-3-Clause"}

    def _is_acceptable(self, license_: License) -> bool:
        return str(license_) in self.accepted

    def test_precedence_changes_result(self) -> None:
        self.assertTrue(evaluate("MIT OR GPL-3.0-only AND Apache-2.0", self._is_acceptable))
        self.assertFalse(evaluate("(MIT OR GPL-3.0-only) AND Apache-2.0", self._is_acceptable))

    def test_nested_expression(self) -> None:
        self.assertTrue(evaluate("(GPL-3.0-only OR (MIT AND BSD-3-Clause)) AND MIT", self._is_acceptable))
        self.assertFalse(evaluate("(GPL-3.0-only OR (MIT AND ISC)) AND MIT", self._is_acceptable))

    def test_with_exception_is_part_of_term(self) -> None:
        self.accepted.add("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate("GPL-2.0-only WITH Classpath-exception-2.0", self._is_acceptable))
        self.assertFalse(evaluate("GPL-2.0-only", self._is_acceptable))

    def test_accepts_parsed_tree(self) -> None:
        self.assertTrue(evaluate(parse_expression("ISC OR MIT"), self._is_acceptable))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate("MIT OR", self._is_acceptable)


class TestPolicy(unittest.TestCase):
    def _decide(self, expression: str | None) -> str:
        return evaluate_component(Component("pkg", "1.0", expression), POLICY).decision

    def test_allowlisted_license_passes(self) -> None:
        self.assertEqual(self._decide("MIT"), ALLOW)
        self.assertEqual(self._decide("mit AND apache-2.0"), ALLOW)

    def test_denylisted_license_fails(self) -> None:
        self.assertEqual(self._decide("AGPL-3.0-only"), DENY)

    def test_unlisted_license_fails_closed(self) -> None:
        self.assertEqual(self._decide("WTFPL"), DENY)

    def test_copyleft_needs_review(self) -> None:
        self.assertEqual(self._decide("GPL-3.0-or-later"), REVIEW)

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self._decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self._decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(self._decide("MIT AND (SSPL-1.0 OR LGPL-2.1-only)"), REVIEW)
        self.assertEqual(self._decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        self.assertEqual(self._decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)

    def test_with_exception_entry_overrides_bare_identifier(self) -> None:
        self.assertEqual(self._decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(self._decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self._decide("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)

    def test_with_exception_does_not_lift_denial(self) -> None:
        self.assertEqual(self._decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_missing_or_malformed_license_is_denied(self) -> None:
        self.assertEqual(self._decide(None), DENY)
        self.assertEqual(self._decide(""), DENY)
        decision = evaluate_component(Component("pkg", "1.0", "MIT XOR Apache-2.0"), POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("invalid license expression", decision.reasons[0])

    def test_reasons_explain_each_term(self) -> None:
        decision = evaluate_component(Component("pkg", "1.0", "MIT AND GPL-2.0-only"), POLICY)
        self.assertEqual(
            decision.reasons,
            (
                "MIT: allowed (MIT is on the allowlist)",
                "GPL-2.0-only: needs copyleft review (GPL-2.0-only)",
            ),
        )

    def test_malformed_policy_entry_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allow=frozenset({"MIT AND"}))


class TestInventory(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("b", "2", "Apache-2.0 OR GPL-3.0-or-later")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)

    def test_inventory_fails_on_denied_component(self) -> None:
        report = evaluate_inventory(
            [
                Component("a", "1", "MIT"),
                Component("b", "2", "LGPL-2.1-only"),
                Component("c", "3", "SSPL-1.0"),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY])
        self.assertEqual([d.component.name for d in report.by_decision(DENY)], ["c"])

    def test_inventory_review_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("a", "1", "MIT"), Component("b", "2", "GPL-2.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
