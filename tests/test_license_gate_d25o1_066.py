import json
import unittest

from repo_ready.license_gate_d25o1_066 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    AndExpression,
    ComponentDecision,
    GateReport,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    SPDXExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")

POLICY = LicensePolicy(
    allow=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["MPL-2.0"],
)


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            OrExpression((MIT, AndExpression((ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            OrExpression((AndExpression((MIT, ISC)), ZLIB)),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT OR ISC) AND (Zlib))")
        self.assertEqual(node, AndExpression((OrExpression((MIT, ISC)), ZLIB)))
        self.assertEqual(str(node), "(MIT OR ISC) AND Zlib")
        self.assertEqual(parse_expression("(MIT)AND(ISC)"), AndExpression((MIT, ISC)))

    def test_with_plus_and_references(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            LicenseTerm("GPL-2.0", True, "Bison-exception-2.2"),
        )
        for text in (
            "LicenseRef-a.1",
            "DocumentRef-d:LicenseRef-a",
            "MIT WITH AdditionRef-x",
            "MIT WITH DocumentRef-d:AdditionRef-x",
        ):
            with self.subTest(text=text):
                self.assertEqual(str(parse_expression(text)), text)

    def test_lower_case_operators_and_whitespace(self) -> None:
        self.assertEqual(
            str(parse_expression("\tMIT and ISC\r\nor Zlib with x ")),
            "MIT AND ISC OR Zlib WITH x",
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "", "  ", "()", "(MIT", "MIT)", "MIT AND", "OR MIT", "MIT ISC",
            "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT,ISC", "MIT/ISC",
            "MIT AND AND ISC", "AND", "With", "MIT WITH", "MIT WITH (x)",
            "MIT WITH x WITH y", "(MIT) WITH x", "MIT WITH x+", "MIT++",
            "MIT +", "+", "-MIT", "LicenseRef-", "LicenseRef-a+",
            "licenseref-a", "DocumentRef-d", "AdditionRef-x",
            "MIT WITH LicenseRef-a", "NONE", "NOASSERTION", "MIT\u00a0OR ISC",
        ):
            with self.subTest(text=text), self.assertRaises(SPDXExpressionError):
                parse_expression(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaisesRegex(SPDXExpressionError, "position 4, found 'XOR'"):
            parse_expression("MIT XOR ISC")

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)

    def test_length_limit(self) -> None:
        parse_expression("a" * MAX_EXPRESSION_LENGTH)
        with self.assertRaises(SPDXExpressionError):
            parse_expression("a" * (MAX_EXPRESSION_LENGTH + 1))

    def test_nesting_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), MIT)
        with self.assertRaises(SPDXExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))


class TestNodes(unittest.TestCase):
    def test_term_validation(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("LicenseRef-a", True), ("MIT", False, "")):
            with self.subTest(args=args), self.assertRaises(SPDXExpressionError):
                LicenseTerm(*args)

    def test_operand_validation(self) -> None:
        for cls in (AndExpression, OrExpression):
            for operands in ([MIT, ISC], (MIT, "ISC")):
                with self.assertRaises(TypeError):
                    cls(operands)
            for operands in ((), (MIT,)):
                with self.assertRaises(ValueError):
                    cls(operands)


class TestPolicy(unittest.TestCase):
    def test_decisions(self) -> None:
        cases = {
            "MIT": "allow",
            "mit": "allow",
            "MPL-2.0": "review",
            "AGPL-3.0-only": "deny",
            "Unknown-1.0": "deny",
            "MIT AND MPL-2.0": "review",
            "MIT AND AGPL-3.0-only": "deny",
            "AGPL-3.0-only OR MPL-2.0": "review",
            "MIT OR AGPL-3.0-only AND ISC": "allow",
            "(MIT OR AGPL-3.0-only) AND AGPL-3.0-only": "deny",
            "(AGPL-3.0-only OR (MPL-2.0 AND ISC)) AND MIT": "review",
            "GPL-2.0-only WITH Classpath-exception-2.0": "allow",
            "GPL-2.0-only WITH Other-exception": "deny",
            "Apache-2.0 WITH LLVM-exception": "review",
            "Apache-2.0+": "review",
            "MPL-2.0+": "review",
            "AGPL-3.0-only+": "deny",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(evaluate_expression(text, POLICY), expected)

    def test_strictest_list_wins(self) -> None:
        self.assertEqual(evaluate_expression("MIT", LicensePolicy(["MIT"], ["mit"])), "deny")
        policy = LicensePolicy(allow=["MIT"], review=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy), "review")

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(evaluate_expression("MIT", LicensePolicy()), "deny")

    def test_invalid_policy(self) -> None:
        for name in ("allow", "deny", "review"):
            for value in ("MIT", b"MIT", None, 1, {"MIT": 1}, [1]):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{name: value})
            for value in ([""], ["MIT XOR ISC"]):
                with self.assertRaises(SPDXExpressionError):
                    LicensePolicy(**{name: value})
            with self.assertRaises(ValueError):
                LicensePolicy(**{name: ["MIT OR ISC"]})

    def test_invalid_evaluate_arguments(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("", POLICY)


class TestInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory({"b": "ISC", "a": "MIT OR AGPL-3.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([item.name for item in report.components], ["a", "b"])

    def test_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [("c", "AGPL-3.0-only AND MIT"), ("b", "MPL-2.0"), ("a", "MIT")], POLICY
        )
        self.assertFalse(report.passed)
        data = report.to_dict()
        self.assertEqual(data["counts"], {"allow": 1, "review": 1, "deny": 1})
        self.assertEqual(
            data["components"][2],
            {
                "name": "c",
                "license": "AGPL-3.0-only AND MIT",
                "decision": "deny",
                "reasons": ["AGPL-3.0-only: listed in denylist"],
            },
        )
        json.dumps(data)

    def test_review_alone_fails(self) -> None:
        self.assertFalse(evaluate_inventory({"a": "MPL-2.0"}, POLICY).passed)

    def test_empty_inventory_passes(self) -> None:
        for empty in ({}, []):
            self.assertTrue(evaluate_inventory(empty, POLICY).passed)

    def test_malformed_license_fails_closed(self) -> None:
        for text in ("", "MIT XOR ISC"):
            with self.assertRaisesRegex(SPDXExpressionError, "^bad: "):
                evaluate_inventory({"ok": "MIT", "bad": text}, POLICY)

    def test_wrong_types(self) -> None:
        for value in (None, 1, "MIT", b"x", ["ab"], [1], [(1, "MIT")], {"a": None}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_inventory(value, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory({}, None)

    def test_bad_values(self) -> None:
        for value in ([("a",)], [("a", "MIT", "x")], {"": "MIT"}, {" a": "MIT"}, {"a\n": "MIT"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate_inventory(value, POLICY)


class TestResultValidation(unittest.TestCase):
    def test_component_decision(self) -> None:
        for args in (
            (1, "MIT", "allow", ("r",)),
            ("a", 1, "allow", ("r",)),
            ("a", "MIT", 1, ("r",)),
            ("a", "MIT", "allow", ["r"]),
            ("a", "MIT", "allow", (1,)),
        ):
            with self.subTest(args=args), self.assertRaises(TypeError):
                ComponentDecision(*args)
        for args in (
            ("", "MIT", "allow", ("r",)),
            ("a", "", "allow", ("r",)),
            ("a", "MIT", "maybe", ("r",)),
            ("a", "MIT", "allow", ()),
            ("a", "MIT", "allow", ("",)),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ComponentDecision(*args)

    def test_gate_report(self) -> None:
        for value in ([], (1,)):
            with self.assertRaises(TypeError):
                GateReport(value)


if __name__ == "__main__":
    unittest.main()
