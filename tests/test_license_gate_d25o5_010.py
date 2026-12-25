import json
import unittest

from repo_ready.license_gate_d25o5_010 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = License("MIT")
APACHE = License("Apache-2.0")
ISC = License("ISC")
CLASSPATH = "GPL-2.0-only WITH Classpath-exception-2.0"


def _decide(expression: object, policy: LicensePolicy) -> str:
    return evaluate_component({"name": "pkg", "license": expression}, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND ISC"), Or((MIT, And((APACHE, ISC))))
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR ISC"), Or((And((MIT, APACHE)), ISC))
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR Apache-2.0) AND ISC"), And((Or((MIT, APACHE)), ISC))
        )
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR (Apache-2.0))))"), And((MIT, Or((ISC, APACHE))))
        )

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression(f"MIT AND {CLASSPATH}"),
            And((MIT, License("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_lowercase_operators_and_references(self) -> None:
        self.assertEqual(parse_expression("MIT or ISC"), Or((MIT, ISC)))
        for text in ("LicenseRef-Acme", "DocumentRef-doc:LicenseRef-Acme", "GPL-2.0+"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), License(text))

    def test_str_round_trips(self) -> None:
        for text in ("(MIT OR ISC) AND Apache-2.0", f"MIT AND ISC OR {CLASSPATH}"):
            with self.subTest(text=text):
                self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = {
            "": "empty license expression",
            "  ": "empty license expression",
            "()": "expected license identifier, found ')'",
            "AND MIT": "expected license identifier, found 'AND'",
            "MIT OR": "expected license identifier at end",
            "MIT AND OR ISC": "expected license identifier, found 'OR'",
            "(MIT": "missing ')'",
            "(MIT ISC)": "expected an operator or ')', found 'ISC'",
            "MIT)": "unbalanced ')'",
            "MIT (ISC)": "missing operator before '('",
            "GPL-2.0-only WITH": "expected exception identifier at end",
            "GPL-2.0-only WITH (X)": "expected exception identifier, found '('",
            "GPL-2.0-only WITH X+": "invalid exception identifier 'X+'",
            "(MIT) WITH X": "'WITH' must directly follow a license identifier",
            "GPL-2.0-only WITH X WITH Y": "'WITH' must directly follow a license identifier",
            "MIT, ISC": "invalid license identifier 'MIT,'",
            "M\u0130T": "invalid license identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError) as caught:
                parse_expression(text)
            self.assertIn(message, str(caught.exception))

    def test_unknown_operators_raise(self) -> None:
        for operator in ("XOR", "NOT", "&&", "|", "/", "And", "ISC"):
            with self.subTest(operator=operator), self.assertRaises(
                LicenseExpressionError
            ) as caught:
                parse_expression(f"MIT {operator} ISC")
            self.assertIn(f"unknown operator {operator!r}", str(caught.exception))
            self.assertIn("at position 4", str(caught.exception))

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_nesting_is_bounded(self) -> None:
        self.assertEqual(parse_expression("(" * 100 + "MIT" + ")" * 100), MIT)
        with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
            parse_expression("(" * 100_000 + "MIT" + ")" * 100_000)


class TestEvaluateExpression(unittest.TestCase):
    def test_nested_precedence(self) -> None:
        self.assertTrue(evaluate_expression("MIT OR ISC AND Zlib", ["MIT"]))
        self.assertFalse(evaluate_expression("(MIT OR ISC) AND Zlib", ["MIT"]))
        self.assertTrue(evaluate_expression("(MIT OR ISC) AND Zlib", ["MIT", "Zlib"]))
        self.assertTrue(
            evaluate_expression("((MIT AND X11) OR (ISC AND (Zlib OR 0BSD)))", ["ISC", "0BSD"])
        )

    def test_exception_must_be_named(self) -> None:
        self.assertTrue(evaluate_expression(CLASSPATH, [CLASSPATH]))
        self.assertFalse(evaluate_expression(CLASSPATH, ["GPL-2.0-only"]))
        self.assertFalse(evaluate_expression("GPL-2.0-only", [CLASSPATH]))

    def test_malformed_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", ["MIT"])


class TestPolicy(unittest.TestCase):
    policy = LicensePolicy(allow=["MIT", "Apache-2.0"], deny=["AGPL-3.0-only", "BUSL-1.1"])

    def test_decisions(self) -> None:
        cases = {
            "mit": ALLOW,
            "Apache-2.0+": ALLOW,
            "MPL-2.0": REVIEW,
            "GPL-2.0+": REVIEW,
            "BUSL-1.1": DENY,
            "AGPL-3.0": DENY,
            "Made-Up-1.0": DENY,
            "MIT OR AGPL-3.0-only": ALLOW,
            "MIT AND AGPL-3.0-only": DENY,
            "MIT AND MPL-2.0": REVIEW,
            "BUSL-1.1 OR MPL-2.0": REVIEW,
            "MIT AND (BUSL-1.1 OR Apache-2.0)": ALLOW,
        }
        for expression, decision in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(_decide(expression, self.policy), decision)

    def test_list_precedence(self) -> None:
        self.assertEqual(
            _decide("MPL-2.0", LicensePolicy(allow=["MPL-2.0"], deny=["MPL-2.0"])), DENY
        )
        self.assertEqual(_decide("MPL-2.0", LicensePolicy(allow=["MPL-2.0"])), REVIEW)
        self.assertEqual(
            _decide("MPL-2.0", LicensePolicy(allow=["MPL-2.0"], copyleft_review=())), ALLOW
        )

    def test_with_exceptions(self) -> None:
        specific = LicensePolicy(allow=[CLASSPATH], deny=["GPL-2.0-only"])
        self.assertEqual(_decide(CLASSPATH, specific), ALLOW)
        self.assertEqual(_decide("GPL-2.0 WITH classpath-exception-2.0", specific), ALLOW)
        self.assertEqual(_decide("GPL-2.0-only", specific), DENY)
        self.assertEqual(_decide("GPL-2.0-only WITH Other-exception", specific), DENY)
        self.assertEqual(_decide(CLASSPATH, self.policy), REVIEW)
        self.assertEqual(_decide("Apache-2.0 WITH LLVM-exception", self.policy), REVIEW)

    def test_invalid_policy(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allow=["MIT OR ISC"])
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(deny=[""])
        with self.assertRaises(TypeError):
            LicensePolicy(allow="MIT")


class TestEvaluateInventory(unittest.TestCase):
    policy = TestPolicy.policy

    def test_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "b", "version": "2.0", "license": "Apache-2.0"},
                {"name": "a", "license": "MIT"},
            ],
            self.policy,
        )
        self.assertTrue(report.passed)
        self.assertEqual([c.name for c in report.components], ["a", "b"])
        self.assertEqual(report.components[0].reasons, ("MIT is allowlisted",))
        self.assertTrue(evaluate_inventory([], self.policy).passed)

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], self.policy)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, REVIEW)

    def test_fail_reports_every_component(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "MIT AND MPL-2.0"},
                {"name": "denied", "license": "BUSL-1.1 AND Made-Up-1.0"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "missing"},
                {"name": "odd", "license": ["MIT"]},
            ],
            self.policy,
        )
        self.assertFalse(report.passed)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["decision"], DENY)
        self.assertEqual(data["counts"], {ALLOW: 1, REVIEW: 1, DENY: 4})
        self.assertEqual(
            {c["name"]: (c["decision"], c["reasons"]) for c in data["components"]},
            {
                "ok": (ALLOW, ["MIT is allowlisted"]),
                "copyleft": (REVIEW, ["MPL-2.0 requires copyleft review"]),
                "denied": (
                    DENY,
                    ["BUSL-1.1 is denylisted", "Made-Up-1.0 is not in the policy"],
                ),
                "broken": (
                    DENY,
                    [
                        "invalid license expression: unknown operator 'XOR', "
                        "expected AND, OR or WITH at position 4"
                    ],
                ),
                "missing": (DENY, ["no license declared"]),
                "odd": (
                    DENY,
                    [
                        "invalid license expression: "
                        "license expression must be a string, got list"
                    ],
                ),
            },
        )

    def test_or_reasons(self) -> None:
        chosen = evaluate_component(
            {"name": "a", "license": "BUSL-1.1 OR (MIT AND Apache-2.0)"}, self.policy
        )
        self.assertEqual(chosen.decision, ALLOW)
        self.assertEqual(chosen.reasons, ("MIT is allowlisted", "Apache-2.0 is allowlisted"))
        denied = evaluate_component(
            {"name": "a", "license": "BUSL-1.1 OR Made-Up-1.0"}, self.policy
        )
        self.assertEqual(denied.decision, DENY)
        self.assertEqual(
            denied.reasons, ("BUSL-1.1 is denylisted", "Made-Up-1.0 is not in the policy")
        )

    def test_invalid_components(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a", "license": "MIT"}, self.policy)
        with self.assertRaises(TypeError):
            evaluate_inventory(["a"], self.policy)
        with self.assertRaises(TypeError):
            evaluate_inventory([{"name": "a", "version": 1, "license": "MIT"}], self.policy)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": " ", "license": "MIT"}], self.policy)


if __name__ == "__main__":
    unittest.main()
