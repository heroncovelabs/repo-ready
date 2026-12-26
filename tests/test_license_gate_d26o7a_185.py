import json
import unittest

from repo_ready.license_gate_d26o7a_185 import (
    ALLOW,
    COPYLEFT_LICENSES,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = License("MIT")
ISC = License("ISC")
ZLIB = License("Zlib")

POLICY = LicensePolicy(
    allowlist=("MIT", "Apache-2.0", "ISC", "GPL-2.0-only WITH Classpath-exception-2.0"),
    denylist=("SSPL-1.0", "AGPL-3.0"),
    copyleft_review=("GPL-2.0-only", "MPL-2.0"),
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(parse_expression("MIT OR ISC AND Zlib"), Or((MIT, And((ISC, ZLIB)))))
        self.assertEqual(parse_expression("MIT AND ISC OR Zlib"), Or((And((MIT, ISC)), ZLIB)))

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(parse_expression("(MIT OR ISC) AND Zlib"), And((Or((MIT, ISC)), ZLIB)))

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR (Zlib))) OR ISC)"),
            Or((And((MIT, Or((ISC, ZLIB)))), ISC)),
        )

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 WITH LLVM-exception OR ISC"),
            Or((And((MIT, License("Apache-2.0", exception="LLVM-exception"))), ISC)),
        )

    def test_identifiers_and_lower_case_operators(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ with Bison-exception-2.2 or LicenseRef-a"),
            Or((License("GPL-2.0", True, "Bison-exception-2.2"), License("LicenseRef-a"))),
        )
        self.assertEqual(
            parse_expression("DocumentRef-x:LicenseRef-y"), License("DocumentRef-x:LicenseRef-y")
        )

    def test_syntax_errors(self) -> None:
        for expression in (
            "",
            "   ",
            "AND",
            "MIT AND",
            "OR MIT",
            "MIT OR OR ISC",
            "MIT ISC",
            "MIT XOR ISC",
            "NOT MIT",
            "MIT And ISC",
            "MIT & ISC",
            "MIT, ISC",
            "MIT/ISC",
            "(MIT",
            "MIT)",
            "()",
            "(MIT ISC)",
            "MIT (ISC)",
            "MIT WITH",
            "WITH LLVM-exception",
            "MIT WITH (LLVM-exception)",
            "MIT WITH LLVM-exception WITH LLVM-exception",
            "MIT WITH LLVM-exception+",
            "(MIT OR ISC) WITH LLVM-exception",
            "GPL-2.0 +",
            "MIT++",
            "GPL-2.0-only+",
            "LicenseRef-",
            "LicenseRef-a+",
            "foo:bar",
            "NONE",
            "NOASSERTION",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)
                with self.assertRaises(LicenseExpressionError):
                    evaluate_expression(expression, POLICY)

    def test_error_details(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'") as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertEqual(caught.exception.expression, "MIT XOR ISC")

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 1, ["MIT"]):
            with self.subTest(value=value), self.assertRaises(LicenseExpressionError):
                parse_expression(value)  # type: ignore[arg-type]

    def test_nesting_is_bounded(self) -> None:
        self.assertEqual(parse_expression("(" * 100 + "MIT" + ")" * 100), MIT)
        with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
            parse_expression("(" * 5000 + "MIT" + ")" * 5000)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_licenses(self) -> None:
        self.assertEqual(_decide("mit"), ALLOW)
        self.assertEqual(_decide("MPL-2.0"), REVIEW)
        self.assertEqual(_decide("SSPL-1.0"), DENY)
        self.assertEqual(_decide("Made-Up-1.0"), DENY)

    def test_and_is_strictest_or_is_most_permissive(self) -> None:
        self.assertEqual(_decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(_decide("MIT AND MPL-2.0 AND SSPL-1.0"), DENY)
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0"), REVIEW)
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0 OR MIT"), ALLOW)

    def test_precedence_changes_the_decision(self) -> None:
        self.assertEqual(_decide("MIT OR ISC AND SSPL-1.0"), ALLOW)
        self.assertEqual(_decide("(MIT OR ISC) AND SSPL-1.0"), DENY)
        self.assertEqual(_decide("(MIT AND (SSPL-1.0 OR (MPL-2.0 AND ISC)))"), REVIEW)

    def test_with_exception(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(_decide("GPL-2.0-only WITH Other-exception"), REVIEW)
        self.assertEqual(_decide("AGPL-3.0-only WITH Other-exception"), DENY)
        self.assertEqual(_decide("Made-Up-1.0 WITH Other-exception"), DENY)

    def test_unlisted_exception_on_allowed_license_needs_review(self) -> None:
        result = evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY)
        self.assertEqual(result.decision, REVIEW)
        self.assertIn("exception is not", result.reasons[0])

    def test_or_later_and_deprecated_gnu_identifiers(self) -> None:
        for expression in ("AGPL-3.0", "AGPL-3.0-only", "AGPL-3.0+", "AGPL-3.0-or-later"):
            with self.subTest(expression=expression):
                self.assertIn("denylisted", evaluate_expression(expression, POLICY).reasons[0])
        self.assertEqual(_decide("Apache-2.0+"), ALLOW)
        or_later_only = LicensePolicy(allowlist=["GPL-2.0-or-later"])
        self.assertEqual(_decide("GPL-2.0+", or_later_only), ALLOW)
        self.assertEqual(_decide("GPL-2.0", or_later_only), DENY)

    def test_reasons_name_the_deciding_licenses(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND SSPL-1.0 AND Made-Up-1.0", POLICY).reasons,
            ("SSPL-1.0: denylisted", "Made-Up-1.0: not covered by the policy"),
        )


class TestLicensePolicy(unittest.TestCase):
    def test_strictest_list_wins(self) -> None:
        policy = LicensePolicy(["MIT", "ISC"], ["MIT"], ["MIT", "ISC"])
        self.assertEqual(_decide("MIT", policy), DENY)
        self.assertEqual(_decide("ISC", policy), REVIEW)

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(_decide("MIT", LicensePolicy()), DENY)

    def test_copyleft_licenses_constant(self) -> None:
        policy = LicensePolicy(copyleft_review=COPYLEFT_LICENSES)
        self.assertEqual(_decide("LGPL-3.0-or-later", policy), REVIEW)

    def test_invalid_entries(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist=["MIT OR ISC"])
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(denylist=["GPL 3"])


class TestEvaluateInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "SSPL-1.0 OR ISC"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, ALLOW)
        self.assertTrue(evaluate_inventory({}, POLICY).passed)

    def test_review_blocks_without_denying(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "MPL-2.0"}, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, REVIEW)

    def test_per_component_decisions_fail_closed(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT", "1.0"),
                Component("copyleft", "MPL-2.0"),
                Component("denied", "SSPL-1.0"),
                Component("missing", None),
                Component("broken", "MIT XOR ISC"),
                Component("wrong-type", 7),  # type: ignore[arg-type]
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(item.component.name, item.decision) for item in report.decisions],
            [
                ("ok", ALLOW),
                ("copyleft", REVIEW),
                ("denied", DENY),
                ("missing", DENY),
                ("broken", DENY),
                ("wrong-type", DENY),
            ],
        )
        self.assertEqual(report.decisions[3].reasons, ("no license declared",))
        self.assertIn("unknown operator 'XOR'", report.decisions[4].reasons[0])

    def test_to_dict(self) -> None:
        data = evaluate_inventory([Component("a", "MIT", "1.0")], POLICY).to_dict()
        self.assertEqual(
            json.loads(json.dumps(data)),
            {
                "passed": True,
                "decision": "allow",
                "counts": {"allow": 1, "review": 0, "deny": 0},
                "components": [
                    {
                        "name": "a",
                        "version": "1.0",
                        "license": "MIT",
                        "decision": "allow",
                        "reasons": ["MIT: allowlisted"],
                    }
                ],
            },
        )

    def test_invalid_inventory(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory("MIT", POLICY)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_inventory({7: "MIT"}, POLICY)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            evaluate_inventory({" ": "MIT"}, POLICY)


if __name__ == "__main__":
    unittest.main()
