import unittest

from repo_ready.license_gate_d26o7c_034 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"GPL-3.0-only", "AGPL-3.0-only", "GPL-2.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


class ParseTest(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND GPL-3.0-only")
        self.assertEqual(
            tree,
            Compound("OR", (License("MIT"), Compound("AND", (License("Apache-2.0"), License("GPL-3.0-only"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (MPL-2.0 AND LGPL-2.1-only))")
        self.assertEqual(
            str(tree),
            "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0 AND LGPL-2.1-only))",
        )
        self.assertEqual(tree.operator, "AND")

    def test_with_exception(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Compound("OR", (License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        tree = parse_expression("GPL-2.0+ AND LicenseRef-acme")
        self.assertEqual(tree, Compound("AND", (License("GPL-2.0+"), License("LicenseRef-acme"))))


class SyntaxErrorTest(unittest.TestCase):
    def assertRejected(self, text: object, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)  # type: ignore[arg-type]
        self.assertIn(fragment, str(caught.exception))

    def test_empty_expression(self) -> None:
        self.assertRejected("   ", "empty")

    def test_non_string(self) -> None:
        self.assertRejected(None, "must be a string")

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")

    def test_lowercase_operator_is_unknown(self) -> None:
        self.assertRejected("MIT or Apache-2.0", "unknown operator 'or'")

    def test_unknown_operator_inside_parentheses(self) -> None:
        self.assertRejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")

    def test_unexpected_character(self) -> None:
        self.assertRejected("MIT & Apache-2.0", "unexpected character '&'")

    def test_dangling_operator(self) -> None:
        self.assertRejected("MIT AND", "expected license identifier, got end")

    def test_leading_operator(self) -> None:
        self.assertRejected("OR MIT", "expected license identifier, got 'OR'")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "missing ')'")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assertRejected("()", "expected license identifier, got ')'")

    def test_with_requires_exception(self) -> None:
        self.assertRejected("GPL-2.0-only WITH", "expected exception identifier")
        self.assertRejected("GPL-2.0-only WITH (MIT)", "expected exception identifier")

    def test_with_cannot_chain(self) -> None:
        self.assertRejected("GPL-2.0-only WITH A WITH B", "unknown operator 'WITH'")


class EvaluateTest(unittest.TestCase):
    def test_or_picks_least_restrictive(self) -> None:
        result = evaluate_expression("GPL-3.0-only OR MIT", POLICY)
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.reasons, ("MIT is on the allowlist",))

    def test_and_imposes_most_restrictive(self) -> None:
        result = evaluate_expression("MIT AND MPL-2.0", POLICY)
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.reasons, ("MIT is on the allowlist", "MPL-2.0 requires copyleft review"))

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", POLICY).decision, DENY)

    def test_nested_mixed_expression(self) -> None:
        result = evaluate_expression("(GPL-3.0-only OR (MIT AND LGPL-2.1-only)) AND (BSD-3-Clause OR AGPL-3.0-only)", POLICY)
        self.assertEqual(result.decision, REVIEW)

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).decision,
            ALLOW,
        )

    def test_with_unlisted_exception_falls_back_to_base(self) -> None:
        result = evaluate_expression("MPL-2.0 WITH Some-exception", POLICY)
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.reasons, ("MPL-2.0 requires copyleft review",))

    def test_unlisted_license_fails_closed(self) -> None:
        result = evaluate_expression("LicenseRef-acme", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertEqual(result.reasons, ("LicenseRef-acme is not on any policy list",))

    def test_matching_is_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"MIT"}))
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND (Apache-2.0", POLICY)


class InventoryTest(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, ALLOW)
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_review_component_blocks_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "weak", "version": "2", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, REVIEW)
        self.assertEqual(report.components[1].reasons, ("LGPL-2.1-only requires copyleft review",))

    def test_per_component_decisions_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "weak", "version": "2", "license": "MPL-2.0"},
                {"name": "strong", "version": "3", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5"},
                {"name": "blank", "version": "6", "license": "  "},
                {"name": "wrongtype", "version": "7", "license": ["MIT"]},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, DENY)
        decisions = {c.name: (c.decision, c.reasons) for c in report.components}
        self.assertEqual(decisions["ok"][0], ALLOW)
        self.assertEqual(decisions["weak"][0], REVIEW)
        self.assertEqual(decisions["strong"], (DENY, ("AGPL-3.0-only is on the denylist",)))
        self.assertEqual(decisions["broken"][0], DENY)
        self.assertIn("unknown operator 'XOR'", decisions["broken"][1][0])
        self.assertEqual(decisions["missing"], (DENY, ("no license declared",)))
        self.assertEqual(decisions["blank"], (DENY, ("no license declared",)))
        self.assertEqual(decisions["wrongtype"][0], DENY)
        self.assertIn("must be a string", decisions["wrongtype"][1][0])


if __name__ == "__main__":
    unittest.main()
