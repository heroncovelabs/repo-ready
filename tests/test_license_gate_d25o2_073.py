import json
import unittest

from repo_ready.license_gate_d25o2_073 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    Component,
    ComponentDecision,
    Compound,
    GateReport,
    InventoryError,
    License,
    LicensePolicy,
    PolicyError,
    SPDXExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "MPL-2.0"],
)


def _decide(expression: str) -> str:
    return evaluate_expression(expression, POLICY)[0]


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND ISC"),
            Compound("OR", (License("MIT"), Compound("AND", (License("Apache-2.0"), License("ISC"))))),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_expression("((MIT OR ISC)and(Zlib or (0BSD AND MIT)))")
        self.assertEqual(str(node), "(MIT OR ISC) AND (Zlib OR 0BSD AND MIT)")
        self.assertEqual(parse_expression(str(node)), node)

    def test_simple_forms(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            License("GPL-2.0", True, "Bison-exception-2.2"),
        )
        for text in (
            "LicenseRef-a",
            "DocumentRef-d:LicenseRef-a",
            "MIT WITH AdditionRef-x",
            "MIT with DocumentRef-d:AdditionRef-x",
            "\tMIT\r\n",
        ):
            with self.subTest(text=text):
                parse_expression(text)

    def test_syntax_errors(self) -> None:
        for text in (
            "", "   ", "()", "(MIT", "MIT)", "(MIT ISC)", "MIT AND", "OR MIT", "MIT ISC",
            "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT, ISC", "MIT/ISC", "MIT_1",
            "MIT +", "MIT++", "+", "-", "MIT WITH", "MIT WITH (x)", "(MIT) WITH x",
            "MIT WITH x WITH y", "MIT WITH x+", "MIT WITH LicenseRef-a", "AdditionRef-a",
            "LicenseRef-", "LicenseRef-a+", "licenseref-a", "DocumentRef-d",
            "DocumentRef-d:MIT", "a:b", "NONE", "NOASSERTION", "MIT\x00", "MIT\u00a0",
        ):
            with self.subTest(text=text), self.assertRaises(SPDXExpressionError):
                parse_expression(text)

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
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), License("MIT"))
        with self.assertRaises(SPDXExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))
        deepest = "(a OR b AND " * depth + "c" + ")" * depth
        self.assertIsInstance(parse_expression(deepest), Compound)

    def test_node_validation(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                License(*args)
        for args in (("",), ("and",), ("LicenseRef-a", True), ("MIT", False, "")):
            with self.subTest(args=args), self.assertRaises(SPDXExpressionError):
                License(*args)
        pair = (License("a"), License("b"))
        for args in ((1, pair), ("AND", list(pair)), ("AND", ("a", "b"))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Compound(*args)
        for args in (("XOR", pair), ("AND", pair[:1]), ("OR", ())):
            with self.subTest(args=args), self.assertRaises(SPDXExpressionError):
                Compound(*args)

    def test_tree_height_limit(self) -> None:
        node = License("a")
        for _ in range(2 * MAX_NESTING_DEPTH + 2):
            node = Compound("AND", (node, License("b")))
        with self.assertRaises(SPDXExpressionError):
            Compound("AND", (node, License("b")))


class TestEvaluate(unittest.TestCase):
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
            "MIT OR AGPL-3.0-only AND Unknown": "allow",
            "(MIT OR AGPL-3.0-only) AND Unknown": "deny",
            "(MPL-2.0 OR (MIT AND Apache-2.0)) AND MIT": "allow",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_decide(text), expected)

    def test_with_exceptions_and_or_later(self) -> None:
        cases = {
            "GPL-2.0-only": "review",
            "GPL-2.0-only WITH Classpath-exception-2.0": "allow",
            "GPL-2.0-only WITH Other-exception": "review",
            "MIT WITH Some-exception": "allow",
            "MIT WITH AdditionRef-x": "review",
            "AGPL-3.0-only WITH Classpath-exception-2.0": "deny",
            "AGPL-3.0-only+": "deny",
            "MIT+": "allow",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_decide(text), expected)

    def test_references_are_case_sensitive(self) -> None:
        policy = LicensePolicy(allow=["LicenseRef-A", "MIT WITH AdditionRef-B"])
        self.assertEqual(evaluate_expression("LicenseRef-A", policy)[0], "allow")
        self.assertEqual(evaluate_expression("LicenseRef-a", policy)[0], "deny")
        self.assertEqual(evaluate_expression("MIT WITH AdditionRef-B", policy)[0], "allow")

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR Apache-2.0", POLICY),
            ("allow", ("MIT: on the allowlist",)),
        )
        self.assertEqual(
            evaluate_expression(License("X"), POLICY),
            ("deny", ("X: not listed in the policy",)),
        )
        self.assertEqual(len(evaluate_expression("X OR Y", POLICY)[1]), 2)

    def test_argument_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", {})
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("", POLICY)


class TestPolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            for value in (None, "MIT", [1]):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{field: value})

    def test_invalid_content(self) -> None:
        for kwargs in (
            {},
            {"allow": [""]},
            {"allow": ["MIT OR ISC"]},
            {"deny": ["bad license"]},
            {"allow": ["MIT"], "deny": ["mit"]},
            {"allow": ["MIT"], "copyleft_review": ["MIT"]},
            {"deny": ["MIT"], "copyleft_review": ["MIT"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(PolicyError):
                LicensePolicy(**kwargs)


class TestInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory([Component("a", "MIT", "1.0")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.verdict, "pass")

    def test_review_and_fail_in_input_order(self) -> None:
        review = evaluate_inventory((Component("m", "MPL-2.0"),), POLICY)
        self.assertEqual((review.verdict, review.passed), ("review", False))
        report = evaluate_inventory(
            [Component("z", "AGPL-3.0-only"), Component("a", "MPL-2.0")], POLICY
        )
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual((data["verdict"], data["passed"]), ("fail", False))
        self.assertEqual(
            [(c["name"], c["decision"]) for c in data["components"]],
            [("z", "deny"), ("a", "review")],
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_duplicates(self) -> None:
        with self.assertRaises(InventoryError):
            evaluate_inventory([Component("a", "MIT"), Component("a", "ISC")], POLICY)
        evaluate_inventory([Component("a", "MIT", "1"), Component("a", "MIT", "2")], POLICY)

    def test_argument_errors(self) -> None:
        for args in ((None, POLICY), ({}, POLICY), ([("a", "MIT")], POLICY), ([], None)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                evaluate_inventory(*args)

    def test_component_errors(self) -> None:
        for args in ((1, "MIT"), ("a", None), ("a", "MIT", None)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Component(*args)
        for args in (("", "MIT"), (" a", "MIT"), ("a\n", "MIT"), ("a", "MIT", " ")):
            with self.subTest(args=args), self.assertRaises(InventoryError):
                Component(*args)
        for text in ("", "MIT AND"):
            with self.subTest(text=text), self.assertRaisesRegex(SPDXExpressionError, "'pkg'"):
                Component("pkg", text)

    def test_record_validation(self) -> None:
        item = Component("a", "MIT")
        for args in ((None, "allow", ("r",)), (item, 1, ("r",)), (item, "allow", ["r"]),
                     (item, "allow", (1,))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                ComponentDecision(*args)
        for args in ((item, "maybe", ("r",)), (item, "allow", ()), (item, "allow", ("",))):
            with self.subTest(args=args), self.assertRaises(InventoryError):
                ComponentDecision(*args)
        for value in ([], (item,)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                GateReport(value)


if __name__ == "__main__":
    unittest.main()
