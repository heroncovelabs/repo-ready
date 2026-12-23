import json
import unittest

from repo_ready.license_gate_m23_a04 import (
    ALLOW,
    DENY,
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    REVIEW,
    CompoundExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["GPL-2.0-only", "MPL-2.0"],
)

A, B, C = LicenseTerm("A"), LicenseTerm("B"), LicenseTerm("C")


def _decide(expression: str) -> str:
    return evaluate_expression(expression, POLICY).decision


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("A OR B AND C"),
            CompoundExpression("OR", (A, CompoundExpression("AND", (B, C)))),
        )
        self.assertEqual(
            parse_expression("A and B or C"),
            CompoundExpression("OR", (CompoundExpression("AND", (A, B)), C)),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((A OR B))AND(C)"),
            CompoundExpression("AND", (CompoundExpression("OR", (A, B)), C)),
        )

    def test_with_plus_and_references(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            LicenseTerm("GPL-2.0", True, "Bison-exception-2.2"),
        )
        self.assertEqual(
            parse_expression("DocumentRef-d:LicenseRef-x with DocumentRef-d:AdditionRef-y"),
            LicenseTerm("DocumentRef-d:LicenseRef-x", False, "DocumentRef-d:AdditionRef-y"),
        )
        self.assertEqual(parse_expression("\tLicenseRef-x\r\n"), LicenseTerm("LicenseRef-x"))

    def test_syntax_errors(self) -> None:
        bad = (
            "", "  \n", "()", "(MIT", "MIT)", "(MIT MIT)", "MIT AND", "OR MIT",
            "MIT OR OR MIT", "MIT MIT", "MIT XOR MIT", "MIT && MIT", "MIT, MIT",
            "MIT/Apache-2.0", "MIT And MIT", "MIT Or MIT", "A With B", "MIT WITH",
            "MIT WITH (A)", "MIT WITH A WITH B", "(MIT) WITH A", "MIT WITH A+",
            "MIT WITH LicenseRef-x", "MIT +", "MIT++", "+", "AND", "with",
            "LicenseRef-x+", "LicenseRef-", "licenseref-x", "AdditionRef-x",
            "DocumentRef-d", "DocumentRef-:LicenseRef-x", "Other:LicenseRef-x",
            "DocumentRef-d:MIT", "NONE", "NOASSERTION", "MIT\u00a0OR MIT", "M\u00cfT",
        )
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT", ["MIT"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)

    def test_length_limit(self) -> None:
        longest = "a" * MAX_EXPRESSION_LENGTH
        self.assertEqual(parse_expression(longest), LicenseTerm(longest))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(longest + "a")

    def test_nesting_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "A" + ")" * depth), A)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (depth + 1) + "A" + ")" * (depth + 1))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_licenses(self) -> None:
        self.assertEqual(_decide("mit"), ALLOW)
        self.assertEqual(_decide("MPL-2.0"), REVIEW)
        self.assertEqual(_decide("AGPL-3.0-only"), DENY)
        self.assertEqual(_decide("Unlisted-1.0"), DENY)

    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(_decide("MIT OR Apache-2.0 AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(_decide("(MIT OR Apache-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(_decide("AGPL-3.0-only OR (MPL-2.0 AND (X OR MIT))"), REVIEW)

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(_decide("GPL-2.0-only WITH Other-exception"), REVIEW)
        self.assertEqual(_decide("MIT WITH Other-exception"), REVIEW)
        self.assertEqual(_decide("AGPL-3.0-only WITH Other-exception"), DENY)
        self.assertEqual(_decide("X WITH Classpath-exception-2.0"), DENY)

    def test_denied_and_reviewed_pairs(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT WITH Bad"], review=["MIT WITH Odd"])
        self.assertEqual(evaluate_expression("MIT WITH Bad", policy).decision, DENY)
        self.assertEqual(evaluate_expression("MIT WITH Odd", policy).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT", policy).decision, ALLOW)

    def test_or_later(self) -> None:
        self.assertEqual(_decide("MIT+"), ALLOW)
        self.assertEqual(_decide("AGPL-3.0-only+"), DENY)
        policy = LicensePolicy(allow=["EPL-1.0+"])
        self.assertEqual(evaluate_expression("EPL-1.0+", policy).decision, ALLOW)
        self.assertEqual(evaluate_expression("EPL-1.0", policy).decision, DENY)

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND X AND Y AND X", POLICY).reason,
            "X is not listed by the policy; Y is not listed by the policy",
        )
        self.assertEqual(
            evaluate_expression("X OR MIT OR Apache-2.0", POLICY).reason,
            "MIT is on the allowlist",
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", {"allow": ["MIT"]})
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestLicensePolicy(unittest.TestCase):
    def test_accepted_collections(self) -> None:
        for values in (["MIT"], ("MIT",), {"MIT"}, frozenset({"MIT"})):
            with self.subTest(values=values):
                self.assertEqual(LicensePolicy(deny=values).deny, frozenset({"mit"}))

    def test_wrong_types(self) -> None:
        for label in ("allow", "deny", "review"):
            for value in (None, "MIT", {"MIT": 1}, [1], [None]):
                with self.subTest(label=label, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{label: value})

    def test_bad_entries(self) -> None:
        for label in ("allow", "deny", "review"):
            with self.subTest(label=label):
                with self.assertRaises(LicenseExpressionError):
                    LicensePolicy(**{label: [""]})
                with self.assertRaises(ValueError):
                    LicensePolicy(**{label: ["MIT OR ISC"]})

    def test_empty_policy(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy()


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            ({"name": "a", "license": "MIT", "version": "1"},), POLICY
        )
        self.assertTrue(report.passed)

    def test_failing_inventory_keeps_order_and_serialises(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "z", "license": "AGPL-3.0-only"},
                {"name": "a", "license": "MIT"},
                {"name": "m", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        data = report.to_dict()
        self.assertFalse(data["passed"])
        self.assertEqual(data["counts"], {ALLOW: 1, REVIEW: 1, DENY: 1})
        self.assertEqual([item["name"] for item in data["components"]], ["z", "a", "m"])
        self.assertEqual(
            data["components"][0],
            {
                "name": "z",
                "license": "AGPL-3.0-only",
                "decision": DENY,
                "reason": "AGPL-3.0-only is on the denylist",
            },
        )
        json.dumps(data)

    def test_review_alone_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "m", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)

    def test_malformed_license_names_component(self) -> None:
        for text in ("", "MIT XOR ISC"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "^bad: "):
                    evaluate_inventory([{"name": "bad", "license": text}], POLICY)

    def test_type_errors(self) -> None:
        good = {"name": "a", "license": "MIT"}
        for components in (
            None,
            good,
            "MIT",
            ["a"],
            [{"name": 1, "license": "MIT"}],
            [{"name": "a", "license": None}],
        ):
            with self.subTest(components=components), self.assertRaises(TypeError):
                evaluate_inventory(components, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory([good], None)

    def test_value_errors(self) -> None:
        for components in (
            [],
            (),
            [{"name": "a"}],
            [{"license": "MIT"}],
            [{"name": " ", "license": "MIT"}],
            [{"name": "", "license": "MIT"}],
            [{"name": "a\n", "license": "MIT"}],
        ):
            with self.subTest(components=components), self.assertRaises(ValueError):
                evaluate_inventory(components, POLICY)


if __name__ == "__main__":
    unittest.main()
