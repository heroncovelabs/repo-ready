import unittest

from repo_ready.license_gate_d27o9b_146 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    LicensePolicy,
    LicenseRef,
    OrExpr,
    SpdxExpressionError,
    evaluate_component,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY)[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseRef("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpr((LicenseRef("MIT"), AndExpr((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (MPL-2.0)))")
        self.assertEqual(
            node,
            AndExpr(
                (
                    OrExpr((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    OrExpr((LicenseRef("BSD-3-Clause"), LicenseRef("MPL-2.0"))),
                )
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR MPL-2.0)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node, OrExpr((LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"), LicenseRef("MIT")))
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("gpl-2.0+ and MIT"), AndExpr((LicenseRef("gpl-2.0+"), LicenseRef("MIT")))
        )

    def test_syntax_errors(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR GPL-2.0-only) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
            "MIT And Apache-2.0",
            "MIT AND AND Apache-2.0",
        ]
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(SpdxExpressionError):
                    parse_expression(expression)

    def test_unknown_operator(self) -> None:
        with self.assertRaisesRegex(SpdxExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR Apache-2.0")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxExpressionError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mpl-2.0"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("Unknown-License"), DENY)

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("AGPL-3.0-only AND (MIT OR (Apache-2.0 AND MPL-2.0))"), DENY)
        self.assertEqual(decide("MPL-2.0 AND (AGPL-3.0-only OR (Apache-2.0 AND MIT))"), REVIEW)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only"), DENY)
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("LGPL-2.1-only WITH LLVM-exception"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist={"MIT"}, denylist={"mit"})
        self.assertEqual(evaluate_expression(LicenseRef("MIT"), policy)[0], DENY)

    def test_reasons_explain_decision(self) -> None:
        decision, reasons = evaluate_expression(parse_expression("MIT AND AGPL-3.0-only"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ["AGPL-3.0-only is denylisted"])


class TestGate(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_components(
            [
                {"name": "left-pad", "version": "1.3.0", "license": "MIT"},
                {"name": "jdk-lib", "version": "2.0", "license": "GPL-2.0-only WITH Classpath-exception-2.0"},
                {"name": "dual", "version": "0.1", "license": "AGPL-3.0-only OR Apache-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW, ALLOW])

    def test_policy_review_does_not_fail(self) -> None:
        report = evaluate_components([{"name": "moz", "version": "1", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertTrue(report.passed)
        self.assertEqual([d.name for d in report.needs_review], ["moz"])

    def test_policy_fail(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "agpl", "version": "2", "license": "MIT AND AGPL-3.0-only"},
                {"name": "moz", "version": "3", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["agpl"])
        self.assertEqual(report.denied[0].reasons, ("AGPL-3.0-only is denylisted",))

    def test_malformed_and_missing_licenses_fail_closed(self) -> None:
        broken = evaluate_component({"name": "x", "version": "1", "license": "MIT XOR Apache-2.0"}, POLICY)
        self.assertEqual(broken.decision, DENY)
        self.assertIn("invalid SPDX expression", broken.reasons[0])
        missing = evaluate_component({"name": "y", "version": "1"}, POLICY)
        self.assertEqual(missing.decision, DENY)
        self.assertEqual(missing.reasons, ("no license declared",))

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_components([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
