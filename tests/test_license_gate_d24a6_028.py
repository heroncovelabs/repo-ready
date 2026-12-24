import unittest

from repo_ready.license_gate_d24a6_028 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denylist={"AGPL-3.0-only"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-only"},
)


def decide(expression: str) -> str:
    return evaluate_component({"name": "pkg", "license": expression}, POLICY).decision


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Disjunction(
                (License("MIT"), Conjunction((License("Apache-2.0"), License("BSD-3-Clause"))))
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            Conjunction(
                (
                    Disjunction((License("MIT"), License("Apache-2.0"))),
                    Disjunction(
                        (License("BSD-3-Clause"), Conjunction((License("ISC"), License("Zlib"))))
                    ),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Disjunction(
                (License("GPL-2.0-or-later", "Classpath-exception-2.0"), License("MIT"))
            ),
        )

    def test_license_ref_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("LicenseRef-Custom AND GPL-2.0+"),
            Conjunction((License("LicenseRef-Custom"), License("GPL-2.0+"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for expression in (
            "",
            "   ",
            "(MIT",
            "MIT)",
            "()",
            "MIT AND",
            "OR MIT",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "WITH MIT",
            "MIT Apache-2.0",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operators_raise(self) -> None:
        for expression in ("MIT XOR Apache-2.0", "MIT / Apache-2.0", "MIT & ISC", "MIT and ISC"):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestPolicyDecisions(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("WTFPL"), DENY)

    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)

    def test_and_imposes_most_restrictive(self) -> None:
        self.assertEqual(decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_affects_decision(self) -> None:
        self.assertEqual(decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(AGPL-3.0-only OR (MIT AND LGPL-2.1-only)) AND BSD-3-Clause"), REVIEW)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH GCC-exception-3.1"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_reasons_explain_decision(self) -> None:
        result = evaluate_component(
            {"name": "lib", "version": "1.0", "license": "MIT AND GPL-2.0-only"}, POLICY
        )
        self.assertEqual(result.reasons, ("GPL-2.0-only: copyleft requires review",))
        self.assertEqual((result.name, result.version), ("lib", "1.0"))

    def test_missing_and_malformed_license_denied(self) -> None:
        missing = evaluate_component({"name": "a"}, POLICY)
        self.assertEqual((missing.decision, missing.reasons), (DENY, ("no license declared",)))
        malformed = evaluate_component({"name": "b", "license": "MIT XOR ISC"}, POLICY)
        self.assertEqual(malformed.decision, DENY)
        self.assertTrue(malformed.reasons[0].startswith("malformed expression:"))


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)

    def test_gate_needs_review(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "LGPL-2.1-only"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)

    def test_gate_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "license": "MIT"},
                {"name": "b", "license": "GPL-2.0-only"},
                {"name": "c", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
