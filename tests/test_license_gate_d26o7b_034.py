import unittest

from repo_ready.license_gate_d26o7b_034 import (
    ALLOW,
    DENY,
    REVIEW,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause"],
    deny=["Proprietary"],
    copyleft=["GPL-3.0-only", "GPL-2.0-only"],
    allowed_exceptions=["Classpath-exception-2.0"],
)


def decide(expr: str) -> str:
    return evaluate_expression(expr, POLICY)[0]


class TestPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(decide("MIT OR GPL-3.0-only AND Proprietary"), ALLOW)
        self.assertEqual(decide("Proprietary AND MIT OR Proprietary"), DENY)

    def test_nested_parentheses(self) -> None:
        self.assertEqual(decide("(MIT OR Proprietary) AND Apache-2.0"), ALLOW)
        self.assertEqual(decide("(MIT OR Proprietary) AND (GPL-3.0-only OR Proprietary)"), REVIEW)
        self.assertEqual(decide("((Proprietary))"), DENY)

    def test_or_prefers_best_and_prefers_worst(self) -> None:
        self.assertEqual(decide("GPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)


class TestWith(unittest.TestCase):
    def test_exception_allowed_for_copyleft(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)

    def test_other_exception_still_review(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Other-exception"), REVIEW)

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(decide("MIT AND GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)


class TestPolicy(unittest.TestCase):
    def test_components(self) -> None:
        report = evaluate_components(
            {
                "a": "MIT",
                "b": "GPL-3.0-only",
                "c": "Proprietary",
                "d": "Unknown-1.0",
                "e": "MIT AND",
            },
            POLICY,
        )
        got = {r.name: r.decision for r in report.results}
        self.assertEqual(got, {"a": ALLOW, "b": REVIEW, "c": DENY, "d": DENY, "e": DENY})
        self.assertFalse(report.passed)
        self.assertEqual([r.name for r in report.needs_review], ["b"])

    def test_pass(self) -> None:
        report = evaluate_components({"a": "MIT", "b": "Apache-2.0 OR GPL-3.0-only"}, POLICY)
        self.assertTrue(report.passed)

    def test_or_later_suffix(self) -> None:
        self.assertEqual(decide("GPL-3.0-only+"), REVIEW)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed(self) -> None:
        bad_inputs = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "MIT XOR Apache-2.0",
            "MIT Apache-2.0",
            "MIT WITH",
            "WITH Foo",
            "MIT AND AND Apache-2.0",
            "MIT & Apache-2.0",
            "()",
            "(MIT) WITH Foo",
            "MIT and Apache-2.0",
        ]
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(bad)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
