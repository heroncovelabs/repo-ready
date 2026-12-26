import json
import unittest

from repo_ready.license_gate_d26o8b_122 import (
    MAX_NESTING,
    AndExpression,
    Component,
    Decision,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            OrExpression((MIT, AndExpression((ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            OrExpression((AndExpression((MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC) AND Zlib"),
            AndExpression((OrExpression((MIT, ISC)), ZLIB)),
        )
        self.assertEqual(parse_expression("((MIT))"), MIT)

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 WITH LLVM-exception"),
            AndExpression((MIT, LicenseTerm("Apache-2.0", "LLVM-exception"))),
        )

    def test_lowercase_operators_and_references(self) -> None:
        self.assertEqual(parse_expression("MIT or ISC"), OrExpression((MIT, ISC)))
        for text in ("LicenseRef-Acme", "DocumentRef-a:LicenseRef-b", "Apache-2.0+"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), LicenseTerm(text))

    def test_str_round_trips(self) -> None:
        for text in (
            "MIT OR ISC AND Zlib",
            "(MIT OR ISC) AND Zlib",
            "MIT AND (ISC OR (Zlib OR GPL-2.0-only WITH Classpath-exception-2.0))",
        ):
            with self.subTest(text=text):
                tree = parse_expression(text)
                self.assertEqual(str(tree), text)
                self.assertEqual(parse_expression(str(tree)), tree)

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "AND",
            "MIT AND",
            "OR MIT",
            "MIT OR OR ISC",
            "MIT AND OR ISC",
            "(MIT",
            "MIT)",
            "()",
            "(MIT ISC)",
            "MIT (ISC)",
            "MIT WITH",
            "WITH LLVM-exception",
            "MIT WITH (LLVM-exception)",
            "(MIT) WITH LLVM-exception",
            "MIT WITH a WITH b",
            "MIT WITH a+",
            "MIT ISC",
            "MIT/ISC",
            "MIT, ISC",
            "GPL-2.0 +",
            "LicenseRef-Acme+",
            "LicenseRef-",
            "NONE",
            "NOASSERTION",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "NOT", "And", "oR", "&&", "|"):
            with (
                self.subTest(operator=operator),
                self.assertRaisesRegex(LicenseExpressionError, "unknown operator"),
            ):
                parse_expression(f"MIT {operator} ISC")

    def test_error_details(self) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertIsInstance(caught.exception, ValueError)
        self.assertEqual(caught.exception.position, 4)
        self.assertEqual(caught.exception.expression, "MIT XOR ISC")

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value), self.assertRaises(LicenseExpressionError):
                parse_expression(value)  # type: ignore[arg-type]

    def test_nesting_limit(self) -> None:
        self.assertEqual(parse_expression("(" * MAX_NESTING + "MIT" + ")" * MAX_NESTING), MIT)
        for depth in (MAX_NESTING + 1, 100_000):
            with self.subTest(depth=depth), self.assertRaises(LicenseExpressionError):
                parse_expression("(" * depth + "MIT" + ")" * depth)


class TestEvaluateExpression(unittest.TestCase):
    def test_nested_precedence(self) -> None:
        for text, accepted, expected in (
            ("MIT OR ISC AND Zlib", ["MIT"], True),
            ("(MIT OR ISC) AND Zlib", ["MIT"], False),
            ("(MIT OR ISC) AND Zlib", ["MIT", "Zlib"], True),
            ("MIT AND (ISC OR (Zlib AND 0BSD))", ["MIT", "Zlib"], False),
            ("MIT AND (ISC OR (Zlib AND 0BSD))", ["MIT", "Zlib", "0BSD"], True),
        ):
            with self.subTest(text=text, accepted=accepted):
                self.assertIs(evaluate_expression(text, accepted), expected)

    def test_exception_must_be_accepted_explicitly(self) -> None:
        text = "Apache-2.0 WITH LLVM-exception"
        self.assertTrue(evaluate_expression(text, [text]))
        self.assertFalse(evaluate_expression(text, ["Apache-2.0"]))
        self.assertFalse(evaluate_expression("Apache-2.0", [text]))

    def test_identifier_matching(self) -> None:
        for text, accepted in (
            ("mit", "MIT"),
            ("GPL-2.0", "GPL-2.0-only"),
            ("GPL-2.0+", "GPL-2.0-or-later"),
            ("GPL-2.0-or-later", "GPL-2.0-only"),
            ("Apache-2.0+", "Apache-2.0"),
        ):
            with self.subTest(text=text):
                self.assertTrue(evaluate_expression(text, [accepted]))
        self.assertFalse(evaluate_expression("GPL-2.0-only", ["GPL-2.0-or-later"]))


class TestPolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
            denylist=["SSPL-1.0", "GPL-2.0-only"],
        )

    def _decide(self, text: str) -> Decision:
        return self.policy.decide(text)[0]

    def test_single_licenses(self) -> None:
        for text, decision, reason in (
            ("MIT", Decision.ALLOW, "MIT is allowlisted"),
            ("SSPL-1.0", Decision.DENY, "SSPL-1.0 is denylisted"),
            ("MPL-2.0", Decision.REVIEW, "MPL-2.0 requires copyleft review"),
            ("Made-Up-1.0", Decision.DENY, "Made-Up-1.0 is not on any policy list"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.policy.decide(text), (decision, reason))

    def test_compound_licenses(self) -> None:
        self.assertIs(self._decide("SSPL-1.0 OR MIT"), Decision.ALLOW)
        self.assertIs(self._decide("SSPL-1.0 OR MPL-2.0"), Decision.REVIEW)
        self.assertIs(self._decide("MIT AND MPL-2.0"), Decision.REVIEW)
        self.assertIs(self._decide("MIT AND (MPL-2.0 AND SSPL-1.0)"), Decision.DENY)
        self.assertEqual(
            self.policy.decide("SSPL-1.0 OR Made-Up-1.0"),
            (Decision.DENY, "SSPL-1.0 is denylisted; Made-Up-1.0 is not on any policy list"),
        )

    def test_exceptions(self) -> None:
        self.assertIs(self._decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)
        self.assertIs(self._decide("GPL-2.0-only WITH Other-exception"), Decision.DENY)
        self.assertIs(self._decide("GPL-3.0-only WITH GCC-exception-3.1"), Decision.REVIEW)
        self.assertEqual(
            self.policy.decide("Apache-2.0 WITH LLVM-exception"),
            (
                Decision.REVIEW,
                "Apache-2.0 is allowlisted but exception LLVM-exception requires review",
            ),
        )

    def test_strictest_list_wins(self) -> None:
        policy = LicensePolicy(["MIT", "ISC"], ["MIT"], ["MIT", "ISC"])
        self.assertIs(policy.decide("MIT")[0], Decision.DENY)
        self.assertIs(policy.decide("ISC")[0], Decision.REVIEW)

    def test_invalid_policy(self) -> None:
        for entry in ("MIT OR ISC", "MIT XOR ISC", ""):
            with self.subTest(entry=entry), self.assertRaises(LicenseExpressionError):
                LicensePolicy(denylist=[entry])
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")


class TestInventory(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(allowlist=["MIT", "Apache-2.0"], denylist=["SSPL-1.0"])

    def test_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "GPL-3.0-only OR Apache-2.0"}, self.policy)
        self.assertTrue(report.passed)
        self.assertIs(report.decision, Decision.ALLOW)

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "GPL-3.0-only"}, self.policy)
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.REVIEW)

    def test_fail_reports_every_component(self) -> None:
        report = evaluate_inventory(
            [
                Component("db", "SSPL-1.0", "7.0"),
                Component("web", "MIT", "1.2"),
                Component("lib", "MPL-2.0"),
            ],
            self.policy,
        )
        payload = report.to_dict()
        self.assertEqual(json.loads(json.dumps(payload)), payload)
        self.assertFalse(payload["passed"])
        self.assertEqual(payload["decision"], "deny")
        self.assertEqual(payload["counts"], {"allow": 1, "review": 1, "deny": 1})
        self.assertEqual(
            [(item.component.name, item.decision.value) for item in report.decisions],
            [("db", "deny"), ("web", "allow"), ("lib", "review")],
        )
        self.assertEqual(
            report.decisions[0].to_dict(),
            {
                "name": "db",
                "version": "7.0",
                "license": "SSPL-1.0",
                "decision": "deny",
                "reason": "SSPL-1.0 is denylisted",
            },
        )

    def test_missing_or_malformed_license_is_denied(self) -> None:
        missing = evaluate_component(Component("a", None), self.policy)
        self.assertEqual((missing.decision, missing.reason), (Decision.DENY, "no license declared"))
        for text in ("", "MIT OR", "MIT XOR Apache-2.0"):
            with self.subTest(text=text):
                result = evaluate_component(Component("a", text), self.policy)
                self.assertIs(result.decision, Decision.DENY)
                self.assertTrue(result.reason.startswith("invalid license expression: "))

    def test_empty_and_invalid_inventory(self) -> None:
        self.assertTrue(evaluate_inventory([], self.policy).passed)
        with self.assertRaises(TypeError):
            evaluate_inventory(["MIT"], self.policy)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
