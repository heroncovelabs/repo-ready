import json
import unittest

from repo_ready.license_gate_d25o4_034 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    AndExpression,
    ComponentDecision,
    GateReport,
    InventoryError,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    PolicyError,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

MIT, ISC, ZLIB = LicenseTerm("MIT"), LicenseTerm("ISC"), LicenseTerm("Zlib")
POLICY = LicensePolicy(
    allow=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["GPL-3.0-only", "MPL-2.0"],
)


class TestParse(unittest.TestCase):
    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            OrExpression((MIT, AndExpression((ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("(MIT OR ISC) AND Zlib"),
            AndExpression((OrExpression((MIT, ISC)), ZLIB)),
        )
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)))"),
            AndExpression((MIT, OrExpression((ISC, ZLIB)))),
        )
        self.assertEqual(parse_expression("mit and isc and zlib").operands[2].license, "zlib")

    def test_terms(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            LicenseTerm("GPL-2.0", True, "Bison-exception-2.2"),
        )
        self.assertEqual(
            parse_expression("DocumentRef-a:LicenseRef-b WITH DocumentRef-c:AdditionRef-d"),
            LicenseTerm("DocumentRef-a:LicenseRef-b", False, "DocumentRef-c:AdditionRef-d"),
        )
        self.assertEqual(parse_expression("\t(MIT)\r\n"), MIT)

    def test_syntax_errors(self) -> None:
        bad = (
            "", "   ", "()", "(MIT", "MIT)", "MIT AND", "OR MIT", "MIT OR OR ISC",
            "MIT ISC", "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT/ISC", "MIT, ISC",
            "MIT\u00a0OR ISC", "(MIT)AND ISC", "MIT AND(ISC)", "MIT WITH", "MIT WITH (x)",
            "(MIT) WITH x", "MIT WITH a WITH b", "MIT WITH LicenseRef-x", "MIT WITH x+",
            "AdditionRef-x", "LicenseRef-", "LicenseRef-x+", "MIT++", "+", "MIT +",
            "a:b", "and", "(MIT OR ISC", "(MIT ISC)",
        )  # fmt: skip
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expression)

    def test_unknown_operator_is_named(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
            parse_expression("MIT XOR ISC")

    def test_type_errors(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)

    def test_limits(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), MIT)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))
        longest = "a" * MAX_EXPRESSION_LENGTH
        self.assertEqual(parse_expression(longest), LicenseTerm(longest))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(longest + "a")


class TestNodes(unittest.TestCase):
    def test_invalid_nodes(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("LicenseRef-x", True), ("MIT", False, "")):
            with self.subTest(args=args), self.assertRaises(LicenseExpressionError):
                LicenseTerm(*args)
        for node in (AndExpression, OrExpression):
            for operands in ([MIT, ISC], (MIT, "ISC")):
                with self.assertRaises(TypeError):
                    node(operands)
            for operands in ((), (MIT,)):
                with self.assertRaises(LicenseExpressionError):
                    node(operands)


class TestPolicy(unittest.TestCase):
    def test_invalid_lists(self) -> None:
        for field in ("allow", "deny", "review"):
            for value in ("MIT", None, {"MIT": 1}, [1]):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{field: value})
            for entry in ("", "  ", "MIT OR ISC", "MIT AND ISC", "MIT!"):
                with self.subTest(field=field, entry=entry), self.assertRaises(PolicyError):
                    LicensePolicy(**{field: [entry]})

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(evaluate_expression("MIT", LicensePolicy()), "deny")


class TestEvaluateExpression(unittest.TestCase):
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
            "(MIT OR AGPL-3.0-only) AND GPL-3.0-only": "review",
            "AGPL-3.0-only AND (MIT OR ISC)": "deny",
            "Apache-2.0+": "allow",
            "AGPL-3.0-only+": "deny",
            "GPL-2.0-only": "deny",
            "GPL-2.0-only WITH Classpath-exception-2.0": "allow",
            "gpl-2.0-only with classpath-exception-2.0": "allow",
            "MIT WITH Other-exception": "review",
            "MPL-2.0 WITH Other-exception": "review",
            "AGPL-3.0-only WITH Classpath-exception-2.0": "deny",
            "Zlib WITH Classpath-exception-2.0": "deny",
        }
        for expression, expected in cases.items():
            with self.subTest(expression=expression):
                self.assertEqual(evaluate_expression(expression, POLICY), expected)

    def test_list_priority(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT", LicensePolicy(allow=["MIT"], review=["MIT"])), "review"
        )
        self.assertEqual(
            evaluate_expression("MIT", LicensePolicy(deny=["MIT"], review=["MIT"])), "deny"
        )

    def test_plus_entry_does_not_cover_bare_license(self) -> None:
        policy = LicensePolicy(allow=["EPL-1.0+"])
        self.assertEqual(evaluate_expression("EPL-1.0+", policy), "allow")
        self.assertEqual(evaluate_expression("EPL-1.0", policy), "deny")

    def test_references_are_case_sensitive(self) -> None:
        policy = LicensePolicy(allow=["LicenseRef-Mine"])
        self.assertEqual(evaluate_expression("LicenseRef-Mine", policy), "allow")
        self.assertEqual(evaluate_expression("LicenseRef-mine", policy), "deny")
        self.assertEqual(evaluate_expression("licenseref-mine", policy), "deny")

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateComponents(unittest.TestCase):
    def test_passing_gate(self) -> None:
        report = evaluate_components({"b": "ISC", "a": "MIT OR AGPL-3.0-only"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, "allow")
        self.assertEqual([item.name for item in report.components], ["a", "b"])
        json.dumps(report.to_dict())

    def test_failing_gate(self) -> None:
        report = evaluate_components(
            [("z", "AGPL-3.0-only"), ["m", "MPL-2.0 AND MPL-2.0"], ("a", "MIT")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "deny")
        self.assertEqual(
            [item.decision for item in report.components], ["allow", "review", "deny"]
        )
        self.assertEqual(
            report.components[1].to_dict(),
            {
                "name": "m",
                "expression": "MPL-2.0 AND MPL-2.0",
                "decision": "review",
                "reasons": ["MPL-2.0: on the copyleft-review list"],
            },
        )

    def test_review_does_not_pass_and_duplicates_are_kept(self) -> None:
        report = evaluate_components((("a", "MPL-2.0"), ("a", "MIT")), POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([item.expression for item in report.components], ["MIT", "MPL-2.0"])

    def test_bad_expression_names_component(self) -> None:
        for expression in ("", "MIT XOR ISC"):
            with self.assertRaisesRegex(LicenseExpressionError, "component 'bad'"):
                evaluate_components({"ok": "MIT", "bad": expression}, POLICY)

    def test_type_errors(self) -> None:
        for value in (None, "a", {("a", "MIT")}, ["ab"], [("a", None)], [(1, "MIT")]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_components(value, POLICY)
        with self.assertRaises(TypeError):
            evaluate_components({"a": "MIT"}, None)

    def test_content_errors(self) -> None:
        for value in ({}, [], (), [("a",)], [("a", "MIT", "x")], [("", "MIT")], [(" ", "MIT")]):
            with self.subTest(value=value), self.assertRaises(InventoryError):
                evaluate_components(value, POLICY)


class TestReportRecords(unittest.TestCase):
    def test_invalid_records(self) -> None:
        good = ("a", "MIT", "allow", ("r",))
        self.assertTrue(GateReport((ComponentDecision(*good),)).passed)
        for index, value, error in (
            (0, 1, TypeError),
            (0, "", InventoryError),
            (1, " ", InventoryError),
            (2, "maybe", InventoryError),
            (3, ["r"], TypeError),
            (3, (), InventoryError),
            (3, ("",), InventoryError),
        ):
            args = list(good)
            args[index] = value
            with self.subTest(args=args), self.assertRaises(error):
                ComponentDecision(*args)
        for value in ([], ("a",)):
            with self.assertRaises(TypeError):
                GateReport(value)
        with self.assertRaises(InventoryError):
            GateReport(())


if __name__ == "__main__":
    unittest.main()
