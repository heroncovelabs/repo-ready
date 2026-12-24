import json
import unittest

from repo_ready.license_gate_m23_a04 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    Component,
    Compound,
    License,
    LicenseExpressionError,
    Policy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = Policy(
    allow=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["MPL-2.0", "LGPL-3.0-only"],
)


def _decision(expression: str) -> str:
    return evaluate_expression(expression, POLICY).decision


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            Compound("OR", (License("MIT"), Compound("AND", (License("ISC"), License("Zlib"))))),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_expression("((MIT OR ISC) AND (Zlib OR (0BSD AND X11)))")
        self.assertEqual(str(tree), "(MIT OR ISC) AND (Zlib OR 0BSD AND X11)")
        self.assertEqual(parse_expression(str(tree)), tree)

    def test_with_plus_and_references(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            License("GPL-2.0", True, "Bison-exception-2.2"),
        )
        text = "DocumentRef-a:LicenseRef-b WITH DocumentRef-c:AdditionRef-d"
        self.assertEqual(str(parse_expression(text)), text)
        self.assertEqual(str(parse_expression("LicenseRef-x")), "LicenseRef-x")

    def test_lower_case_operators_and_line_breaks(self) -> None:
        self.assertEqual(
            str(parse_expression("\t(MIT or\nISC)\r\nand Zlib with x ")),
            "(MIT OR ISC) AND Zlib WITH x",
        )

    def test_syntax_errors(self) -> None:
        cases = (
            "",
            "  \t\n",
            "MIT AND",
            "AND MIT",
            "MIT OR OR ISC",
            "MIT ISC",
            "MIT XOR ISC",
            "MIT And ISC",
            "MIT && ISC",
            "MIT | ISC",
            "MIT, ISC",
            "MIT/ISC",
            "(MIT",
            "MIT)",
            "()",
            "(MIT ISC)",
            "(MIT)AND (ISC)",
            "(MIT) AND(ISC)",
            "MIT WITH",
            "MIT WITH (x)",
            "MIT WITH x WITH y",
            "(MIT OR ISC) WITH x",
            "MIT WITH x+",
            "MIT WITH LicenseRef-x",
            "MIT WITH AND",
            "AdditionRef-x",
            "LicenseRef-",
            "licenseref-x",
            "LicenseRef-x+",
            "DocumentRef-a",
            "DocumentRef-a:MIT",
            "MIT +",
            "MIT++",
            "+",
            "NONE",
            "NOASSERTION",
            "MIT\u00a0OR ISC",
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_error_positions(self) -> None:
        for text, position in (("MIT XOR ISC", 4), ("MIT AND", 7), ("MIT WITH x+", 9)):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError) as caught:
                parse_expression(text)
            self.assertEqual(caught.exception.position, position)

    def test_length_limit(self) -> None:
        at_limit = "a" * MAX_EXPRESSION_LENGTH
        self.assertEqual(parse_expression(at_limit), License(at_limit))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(at_limit + "a")

    def test_depth_limit(self) -> None:
        def nested(depth: int) -> str:
            return "(" * depth + "MIT" + ")" * depth

        self.assertEqual(parse_expression(nested(MAX_NESTING_DEPTH)), License("MIT"))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(nested(MAX_NESTING_DEPTH + 1))

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)


class TestConstructors(unittest.TestCase):
    def test_wrong_types(self) -> None:
        calls = (
            lambda: License(1),
            lambda: License("MIT", 1),
            lambda: License("MIT", False, 1),
            lambda: Compound(1, (License("MIT"), License("ISC"))),
            lambda: Compound("AND", [License("MIT"), License("ISC")]),
            lambda: Compound("AND", ("MIT", "ISC")),
            lambda: LicenseExpressionError(1),
            lambda: LicenseExpressionError("x", "1"),
            lambda: LicenseExpressionError("x", True),
        )
        for index, call in enumerate(calls):
            with self.subTest(index=index), self.assertRaises(TypeError):
                call()

    def test_bad_values(self) -> None:
        calls = (
            lambda: License(""),
            lambda: License("MIT ISC"),
            lambda: License("LicenseRef-x", True),
            lambda: License("MIT", False, ""),
            lambda: Compound("XOR", (License("MIT"), License("ISC"))),
            lambda: Compound("AND", (License("MIT"),)),
            lambda: Compound("AND", ()),
            lambda: LicenseExpressionError(" "),
            lambda: LicenseExpressionError("x", -1),
        )
        for index, call in enumerate(calls):
            with self.subTest(index=index), self.assertRaises(ValueError):
                call()
        self.assertEqual(LicenseExpressionError("x", 0).position, 0)


class TestPolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for value in (None, "MIT", {"MIT": 1}, [1], ["MIT", None]):
            for name in ("allow", "deny", "copyleft_review"):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    Policy(**{name: value})

    def test_bad_entries_and_empty_policy(self) -> None:
        for entry in ("", "MIT OR", "MIT XOR ISC"):
            with self.subTest(entry=entry), self.assertRaises(LicenseExpressionError):
                Policy(deny=[entry])
        with self.assertRaises(ValueError):
            Policy(allow=["MIT OR ISC"])
        with self.assertRaises(ValueError):
            Policy()

    def test_single_list_is_enough(self) -> None:
        self.assertEqual(Policy(allow=("MIT",)).allow, frozenset({"MIT"}))


class TestEvaluate(unittest.TestCase):
    def test_pass_review_fail(self) -> None:
        self.assertEqual(_decision("MIT"), "allow")
        self.assertEqual(_decision("MPL-2.0"), "review")
        self.assertEqual(_decision("AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("Unheard-Of-1.0"), "deny")

    def test_nested_precedence(self) -> None:
        self.assertEqual(_decision("MIT OR ISC AND AGPL-3.0-only"), "allow")
        self.assertEqual(_decision("(MIT OR ISC) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("AGPL-3.0-only AND MIT OR MPL-2.0"), "review")
        self.assertEqual(_decision("MIT AND (AGPL-3.0-only OR (MPL-2.0 AND ISC))"), "review")

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decision("gpl-2.0-only WITH classpath-EXCEPTION-2.0"), "allow")
        self.assertEqual(_decision("GPL-2.0-only WITH Other-exception"), "deny")
        self.assertEqual(_decision("MPL-2.0 WITH Other-exception"), "review")
        self.assertEqual(_decision("MIT WITH Other-exception"), "deny")

    def test_or_later(self) -> None:
        self.assertEqual(_decision("MIT+"), "deny")
        self.assertEqual(_decision("MPL-2.0+"), "review")
        policy = Policy(allow=["Apache-2.0+"], deny=["Apache-2.0"])
        self.assertEqual(evaluate_expression("Apache-2.0+", policy).decision, "allow")

    def test_strictest_list_wins_and_references_are_case_sensitive(self) -> None:
        policy = Policy(allow=["MIT", "LicenseRef-A"], deny=["mit"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, "deny")
        self.assertEqual(evaluate_expression("LicenseRef-A", policy).decision, "allow")
        self.assertEqual(evaluate_expression("LicenseRef-a", policy).decision, "deny")

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR ISC", POLICY).reasons, ("MIT: on the allowlist",)
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR X", POLICY).reasons,
            ("AGPL-3.0-only: on the denylist", "X: not covered by the policy"),
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR ???", POLICY)


class TestInventory(unittest.TestCase):
    def test_passing_gate(self) -> None:
        report = evaluate_inventory([Component("a", "MIT")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, "allow")

    def test_failing_gate_keeps_order(self) -> None:
        report = evaluate_inventory(
            (
                Component("z", "AGPL-3.0-only", "1.0"),
                Component("a", "MPL-2.0"),
                Component("m", "MIT"),
            ),
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([c.name for c in report.components], ["z", "a", "m"])
        self.assertEqual([c.decision for c in report.components], ["deny", "review", "allow"])
        self.assertEqual(json.loads(json.dumps(report.to_dict()))["decision"], "deny")

    def test_review_does_not_pass(self) -> None:
        self.assertFalse(evaluate_inventory([Component("a", "MPL-2.0")], POLICY).passed)

    def test_component_validation(self) -> None:
        for args in ((1, "MIT"), ("a", None), ("a", "MIT", 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Component(*args)
        for args in (("", "MIT"), (" ", "MIT"), ("a\n", "MIT"), ("a", "MIT", "")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Component(*args)
        for text in ("", "MIT XOR ISC", "NOASSERTION"):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                Component("a", text)

    def test_inventory_errors(self) -> None:
        for value in (None, "a", {}, [("a", "MIT")]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_inventory(value, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory([Component("a", "MIT")], None)
        for empty in ([], ()):
            with self.assertRaises(ValueError):
                evaluate_inventory(empty, POLICY)


if __name__ == "__main__":
    unittest.main()
