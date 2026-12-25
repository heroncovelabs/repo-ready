import json
import unittest

from repo_ready.license_gate_d24e1_140 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    ComponentDecision,
    GateReport,
    LicenseCompound,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_license_expression,
)

CLASSPATH = "Classpath-exception-2.0"
POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", f"GPL-2.0-only WITH {CLASSPATH}"],
    deny=["AGPL-3.0-only"],
    review=["GPL-2.0-only", "LGPL-3.0-only"],
)
A, B, C = LicenseTerm("A"), LicenseTerm("B"), LicenseTerm("C")


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_license_expression("A OR B AND C"),
            LicenseCompound("OR", (A, LicenseCompound("AND", (B, C)))),
        )
        self.assertEqual(
            parse_license_expression("A AND B OR C"),
            LicenseCompound("OR", (LicenseCompound("AND", (A, B)), C)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_license_expression("(A or B)and(C)"),
            LicenseCompound("AND", (LicenseCompound("OR", (A, B)), C)),
        )
        self.assertEqual(parse_license_expression(" ((A))\n"), A)

    def test_with_plus_and_references(self) -> None:
        self.assertEqual(
            parse_license_expression(f"GPL-2.0+ with {CLASSPATH} AND B"),
            LicenseCompound("AND", (LicenseTerm("GPL-2.0", True, CLASSPATH), B)),
        )
        term = parse_license_expression("DocumentRef-a:LicenseRef-b WITH AdditionRef-c")
        self.assertEqual(
            term, LicenseTerm("DocumentRef-a:LicenseRef-b", False, "AdditionRef-c")
        )
        self.assertEqual(str(term), "DocumentRef-a:LicenseRef-b WITH AdditionRef-c")

    def test_syntax_errors(self) -> None:
        bad = (
            "", "   ", "AND", "MIT AND", "OR MIT", "MIT MIT", "MIT XOR ISC", "MIT And ISC",
            "MIT & ISC", "MIT/ISC", "MIT, ISC", "(MIT", "MIT)", "()", "(MIT ISC)",
            "(MIT) WITH x", "MIT WITH", "MIT WITH (x)", "MIT WITH x+", "MIT WITH LicenseRef-x",
            "MIT WITH x WITH y", "MIT +", "MIT++", "+", "LicenseRef-", "LicenseRef-a+",
            "DocumentRef-a", "AdditionRef-a", "a:b", "NONE", "NOASSERTION", "MIT\x00",
            "MIT\u00a0OR ISC", "M\u00cdT",
        )
        for expression in bad:
            with self.subTest(expression=expression):
                with self.assertRaises(LicenseExpressionError):
                    parse_license_expression(expression)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_license_expression(value)

    def test_length_limit(self) -> None:
        longest = "a" * MAX_EXPRESSION_LENGTH
        self.assertEqual(parse_license_expression(longest), LicenseTerm(longest))
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression(longest + "a")

    def test_nesting_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_license_expression("(" * depth + "A" + ")" * depth), A)
        with self.assertRaises(LicenseExpressionError):
            parse_license_expression("(" * (depth + 1) + "A" + ")" * (depth + 1))
        siblings = " AND ".join(["(A)"] * (depth + 1))
        self.assertIsInstance(parse_license_expression(siblings), LicenseCompound)


class TestNodes(unittest.TestCase):
    def test_term_validation(self) -> None:
        for args in ((1,), ("A", 1), ("A", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("LicenseRef-a", True), ("A", False, "")):
            with self.subTest(args=args), self.assertRaises(LicenseExpressionError):
                LicenseTerm(*args)

    def test_compound_validation(self) -> None:
        for args in ((1, (A, B)), ("AND", [A, B]), ("AND", (A, "B"))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseCompound(*args)
        for args in (("XOR", (A, B)), ("AND", (A,)), ("OR", ())):
            with self.subTest(args=args), self.assertRaises(ValueError):
                LicenseCompound(*args)

    def test_result_validation(self) -> None:
        for args in ((1, "A", "allow", ("r",)), ("n", "A", "allow", ["r"])):
            with self.subTest(args=args), self.assertRaises(TypeError):
                ComponentDecision(*args)
        for args in (("n", "A", "maybe", ("r",)), ("n", "", "allow", ("r",)),
                     ("n", "A", "allow", ())):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ComponentDecision(*args)
        for value in ([], ("x",)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                GateReport(value)


class TestPolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for field in ("allow", "deny", "review"):
            for value in (None, "MIT", b"MIT", {"MIT": 1}, [1]):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{field: value})

    def test_bad_entries(self) -> None:
        for field in ("allow", "deny", "review"):
            for entry in ("", "MIT OR ISC", "MIT AND ISC", "MIT XOR"):
                with self.subTest(field=field, entry=entry):
                    with self.assertRaises(LicenseExpressionError):
                        LicensePolicy(**{field: [entry]})

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(_decision("MIT", LicensePolicy()), "deny")


class TestEvaluateExpression(unittest.TestCase):
    def test_term_decisions_are_case_insensitive(self) -> None:
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("LGPL-3.0-only"), "review")
        self.assertEqual(_decision("AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("Unknown-1.0"), "deny")

    def test_and_or_precedence(self) -> None:
        self.assertEqual(_decision("MIT OR AGPL-3.0-only AND Unknown"), "allow")
        self.assertEqual(_decision("(MIT OR AGPL-3.0-only) AND Unknown"), "deny")
        self.assertEqual(_decision("MIT AND (Unknown OR LGPL-3.0-only)"), "review")
        self.assertEqual(_decision("LGPL-3.0-only OR (MIT AND Apache-2.0)"), "allow")

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision(f"GPL-2.0-only WITH {CLASSPATH}"), "allow")
        self.assertEqual(_decision("GPL-2.0-only WITH Other-exception"), "review")
        self.assertEqual(_decision("MIT WITH Other-exception"), "deny")
        self.assertEqual(_decision("AGPL-3.0-only WITH Other-exception"), "deny")

    def test_exception_specific_deny(self) -> None:
        policy = LicensePolicy(allow=["A", "A WITH x"], deny=["A WITH x"])
        self.assertEqual(_decision("A", policy), "allow")
        self.assertEqual(_decision("A WITH x", policy), "deny")

    def test_or_later(self) -> None:
        self.assertEqual(_decision("MIT+"), "deny")
        self.assertEqual(_decision("MIT+", LicensePolicy(allow=["MIT+"])), "allow")
        policy = LicensePolicy(allow=["A+"], deny=["A"])
        self.assertEqual(_decision("A+", policy), "deny")

    def test_list_precedence(self) -> None:
        self.assertEqual(_decision("A", LicensePolicy(allow=["A"], review=["A"])), "review")
        self.assertEqual(_decision("A", LicensePolicy(["A"], ["A"], ["A"])), "deny")

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR Apache-2.0", POLICY).reasons,
            ("MIT is on the allowlist",),
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR Zed", POLICY).reasons,
            ("AGPL-3.0-only is on the denylist", "Zed is not on any policy list"),
        )
        self.assertEqual(
            evaluate_expression("MIT AND LGPL-3.0-only", POLICY).reasons,
            ("LGPL-3.0-only requires copyleft review",),
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        # An acceptable alternative never hides a syntax error.
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_gate(self) -> None:
        report = evaluate_inventory({"b": "MIT", "a": "Apache-2.0"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([item.name for item in report.components], ["a", "b"])

    def test_failing_gate(self) -> None:
        pairs = [("z", "AGPL-3.0-only"), ("m", "LGPL-3.0-only"), ("a", "MIT")]
        report = evaluate_inventory(pairs, POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "deny")
        self.assertEqual(
            [item.decision for item in report.components], ["allow", "review", "deny"]
        )
        json.dumps(report.to_dict())

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory([("a", "LGPL-3.0-only")], POLICY)
        self.assertEqual((report.decision, report.passed), ("review", False))

    def test_empty_inventory_passes(self) -> None:
        for value in ({}, []):
            self.assertTrue(evaluate_inventory(value, POLICY).passed)

    def test_wrong_types(self) -> None:
        for value in (None, 1, "ab", b"ab", ["ab"], [("a",)], [("a", "MIT", "x")],
                      [(1, "MIT")], {"a": None}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_inventory(value, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory({}, None)

    def test_bad_names(self) -> None:
        for name in ("", " ", " a", "a ", "a\nb"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                evaluate_inventory({name: "MIT"}, POLICY)

    def test_malformed_license_names_component(self) -> None:
        for expression in ("", "MIT XOR ISC"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "^bad: "):
                    evaluate_inventory({"ok": "MIT", "bad": expression}, POLICY)


if __name__ == "__main__":
    unittest.main()
