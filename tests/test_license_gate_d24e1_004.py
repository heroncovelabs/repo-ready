import unittest

from repo_ready.license_gate_d24e1_004 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.build(
    allowlist=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause"),
            And((Or((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        expression = parse_expression("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR MPL-2.0)")
        self.assertEqual(
            expression,
            Or(
                (
                    And((License("MIT"), Or((License("Apache-2.0"), License("BSD-3-Clause"))))),
                    License("MPL-2.0"),
                )
            ),
        )
        self.assertEqual(str(expression), "(MIT AND (Apache-2.0 OR BSD-3-Clause)) OR MPL-2.0")

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_license_ref_and_or_later(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Internal AND GPL-2.0+"),
            And((License("LicenseRef-Internal"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(text)
        return context.exception

    def test_empty_expression(self) -> None:
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("MIT WITH")

    def test_unknown_operator(self) -> None:
        error = self.assert_rejected("MIT XOR Apache-2.0")
        self.assertIn("unknown operator 'XOR'", str(error))
        self.assertEqual(error.position, 4)
        self.assert_rejected("MIT and Apache-2.0")

    def test_unexpected_character(self) -> None:
        self.assertIn("'&'", str(self.assert_rejected("MIT & Apache-2.0")))

    def test_with_requires_simple_license(self) -> None:
        self.assert_rejected("(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0")
        self.assert_rejected("GPL-2.0-only WITH (Classpath-exception-2.0)")

    def test_error_is_a_value_error(self) -> None:
        self.assertIsInstance(self.assert_rejected("MIT OR"), ValueError)


class TestEvaluate(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(evaluate("MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate("mpl-2.0", POLICY).decision, "review")
        self.assertEqual(evaluate("AGPL-3.0-only", POLICY).decision, "deny")

    def test_unlisted_license_fails_closed(self) -> None:
        verdict = evaluate("WTFPL", POLICY)
        self.assertEqual(verdict.decision, "deny")
        self.assertEqual(verdict.reasons, ("WTFPL is not in the allowlist",))

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(evaluate("AGPL-3.0-only OR MIT", POLICY).decision, "allow")
        self.assertEqual(evaluate("MIT AND AGPL-3.0-only", POLICY).decision, "deny")
        self.assertEqual(evaluate("MIT AND MPL-2.0", POLICY).decision, "review")

    def test_nested_precedence_changes_outcome(self) -> None:
        # AND binds tighter: MIT OR (Apache-2.0 AND SSPL-1.0) -> allow via MIT.
        self.assertEqual(evaluate("MIT OR Apache-2.0 AND SSPL-1.0", POLICY).decision, "allow")
        # Grouped: (MIT OR Apache-2.0) AND SSPL-1.0 -> deny.
        self.assertEqual(evaluate("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY).decision, "deny")
        self.assertEqual(
            evaluate("(MPL-2.0 OR (SSPL-1.0 AND MIT)) AND Apache-2.0", POLICY).decision, "review"
        )

    def test_with_exception_can_be_allowlisted(self) -> None:
        verdict = evaluate("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "allow")
        self.assertEqual(
            verdict.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0 is allowlisted",)
        )

    def test_with_unlisted_exception_falls_back_to_license(self) -> None:
        verdict = evaluate("GPL-2.0-only WITH Autoconf-exception-2.0", POLICY)
        self.assertEqual(verdict.decision, "review")
        self.assertEqual(evaluate("AGPL-3.0-only WITH Some-exception", POLICY).decision, "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.build(allowlist=["MIT"], denylist=["mit"])
        self.assertEqual(evaluate("MIT", policy).decision, "deny")

    def test_and_collects_all_deciding_reasons(self) -> None:
        verdict = evaluate("SSPL-1.0 AND MIT AND WTFPL", POLICY)
        self.assertEqual(
            verdict.reasons, ("SSPL-1.0 is denylisted", "WTFPL is not in the allowlist")
        )


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow"])

    def test_policy_review(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "LGPL-2.1-or-later"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].reasons, ("LGPL-2.1-or-later requires copyleft review",))

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "bad", "version": "2.0", "license": "MIT AND SSPL-1.0"},
                {"name": "broken", "version": "3.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "4.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, "allow")
        self.assertEqual(by_name["bad"].decision, "deny")
        self.assertEqual(by_name["bad"].reasons, ("SSPL-1.0 is denylisted",))
        self.assertEqual(by_name["broken"].decision, "deny")
        self.assertIn("invalid license expression", by_name["broken"].reasons[0])
        self.assertEqual(by_name["missing"].decision, "deny")
        self.assertEqual(by_name["bad"].version, "2.0")

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
