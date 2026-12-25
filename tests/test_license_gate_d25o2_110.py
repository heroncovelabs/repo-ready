import json
import unittest

from repo_ready.license_gate_d25o2_110 import (
    MAX_COMPONENTS,
    MAX_DEPTH,
    MAX_EXPRESSION_LENGTH,
    MAX_NAME_LENGTH,
    MAX_POLICY_ENTRIES,
    Component,
    ComponentDecision,
    CompoundExpression,
    GateReport,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    format_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    copyleft_review=["GPL-2.0-only", "MPL-2.0"],
)

A, B, C = LicenseTerm("A"), LicenseTerm("B"), LicenseTerm("C")


def _decision(expression: str) -> str:
    return evaluate_expression(expression, POLICY)[0]


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("A OR B AND C"),
            CompoundExpression("OR", (A, CompoundExpression("AND", (B, C)))),
        )
        self.assertEqual(
            parse_expression("A AND B OR C"),
            CompoundExpression("OR", (CompoundExpression("AND", (A, B)), C)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("( A OR B ) AND C"),
            CompoundExpression("AND", (CompoundExpression("OR", (A, B)), C)),
        )
        self.assertEqual(parse_expression("((A))"), A)

    def test_terms(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            LicenseTerm("GPL-2.0", True, "Bison-exception-2.2"),
        )
        for text in (
            "LicenseRef-x.1",
            "DocumentRef-d:LicenseRef-x",
            "MIT WITH AdditionRef-y",
            "MIT WITH DocumentRef-d:AdditionRef-y",
        ):
            with self.subTest(text=text):
                self.assertEqual(format_expression(parse_expression(text)), text)

    def test_lower_case_operators_and_whitespace(self) -> None:
        self.assertEqual(
            format_expression(parse_expression(" A\tor\nB and C with D ")),
            "A OR B AND C WITH D",
        )

    def test_format_keeps_needed_parentheses(self) -> None:
        self.assertEqual(format_expression(parse_expression("(A OR B) AND C")), "(A OR B) AND C")

    def test_malformed(self) -> None:
        for text in (
            "", "  ", "()", "(MIT", "MIT)", "MIT AND", "OR MIT", "MIT OR OR ISC",
            "MIT ISC", "MIT XOR ISC", "MIT && ISC", "MIT And ISC", "MIT, ISC",
            "MIT/ISC", "MIT WITH", "WITH X", "(MIT) WITH X", "MIT WITH X WITH Y",
            "MIT WITH (X)", "MIT WITH X+", "MIT +", "MIT++", "+", "(MIT)AND (ISC)",
            "(MIT) AND(ISC)", "NONE", "noassertion", "LicenseRef-", "LicenseRef-x+",
            "licenseref-x", "DocumentRef-d", "DocumentRef-d:MIT", "AdditionRef-x",
            "MIT WITH LicenseRef-x", "a:b", "M\u00cfT", "MIT\u00a0OR ISC", "AND",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT", ["MIT"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)
        with self.assertRaises(TypeError):
            format_expression("MIT")

    def test_length_limit(self) -> None:
        parse_expression("a" * MAX_EXPRESSION_LENGTH)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("a" * (MAX_EXPRESSION_LENGTH + 1))

    def test_depth_limit(self) -> None:
        parse_expression("(" * MAX_DEPTH + "MIT" + ")" * MAX_DEPTH)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (MAX_DEPTH + 1) + "MIT" + ")" * (MAX_DEPTH + 1))

    def test_deepest_tree_parses_and_formats(self) -> None:
        text = "A OR B AND C"
        for _ in range(MAX_DEPTH):
            text = f"A OR B AND ({text})"
        self.assertEqual(parse_expression(format_expression(parse_expression(text))).operator, "OR")


class TestNodes(unittest.TestCase):
    def test_term_validation(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("MIT", False, ""), ("LicenseRef-x", True),
                     ("a" * (MAX_EXPRESSION_LENGTH + 1),)):
            with self.subTest(args=args[0][:20]), self.assertRaises(LicenseExpressionError):
                LicenseTerm(*args)
        LicenseTerm("a" * MAX_EXPRESSION_LENGTH)

    def test_compound_validation(self) -> None:
        for args in ((1, (A, B)), ("AND", [A, B]), ("AND", (A, "B"))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                CompoundExpression(*args)
        for args in (("XOR", (A, B)), ("AND", ()), ("AND", (A,))):
            with self.subTest(args=args), self.assertRaises(LicenseExpressionError):
                CompoundExpression(*args)

    def test_tree_height_limit(self) -> None:
        node = A
        for _ in range(2 * (MAX_DEPTH + 1)):
            node = CompoundExpression("AND", (node, B))
        with self.assertRaises(LicenseExpressionError):
            CompoundExpression("AND", (node, B))


class TestEvaluateExpression(unittest.TestCase):
    def test_nested_precedence(self) -> None:
        self.assertEqual(_decision("MIT OR AGPL-3.0-only AND Unlisted"), "allow")
        self.assertEqual(_decision("(MIT OR AGPL-3.0-only) AND Unlisted"), "deny")
        self.assertEqual(_decision("MIT AND (MPL-2.0 OR AGPL-3.0-only)"), "review")
        self.assertEqual(_decision("((Unlisted OR MPL-2.0) AND MIT) OR Apache-2.0"), "allow")

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("Unlisted OR MIT OR Apache-2.0", POLICY),
            ("allow", ("MIT: allowlisted",)),
        )
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only", POLICY),
            ("deny", ("AGPL-3.0-only: denylisted",)),
        )
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR Unlisted", POLICY),
            ("deny", ("AGPL-3.0-only: denylisted", "Unlisted: not in any policy list")),
        )

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision("GPL-2.0-only"), "review")
        self.assertEqual(_decision("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decision("GPL-2.0-only WITH Other"), "review")
        self.assertEqual(_decision("MIT WITH Other"), "deny")
        self.assertEqual(_decision("AGPL-3.0-only WITH Classpath-exception-2.0"), "deny")

    def test_or_later_and_case(self) -> None:
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("MIT+"), "deny")
        self.assertEqual(_decision("MPL-2.0+"), "review")
        self.assertEqual(
            evaluate_expression("agpl-3.0-ONLY+", POLICY),
            ("deny", ("agpl-3.0-ONLY+: denylisted",)),
        )

    def test_reference_case(self) -> None:
        policy = LicensePolicy(allow=["LicenseRef-Abc"])
        self.assertEqual(evaluate_expression("LicenseRef-Abc", policy)[0], "allow")
        self.assertEqual(evaluate_expression("LicenseRef-abc", policy)[0], "deny")

    def test_deny_wins_over_allow(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy)[0], "deny")

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestPolicy(unittest.TestCase):
    def test_empty_policy_denies(self) -> None:
        self.assertEqual(evaluate_expression("MIT", LicensePolicy())[0], "deny")

    def test_entries_sorted(self) -> None:
        self.assertEqual(LicensePolicy(allow={"MIT", "ISC"}).allow, ("ISC", "MIT"))

    def test_invalid_entries(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            for value, error in (
                ("MIT", TypeError),
                (None, TypeError),
                ([1], TypeError),
                ([""], LicenseExpressionError),
                (["MIT XOR ISC"], LicenseExpressionError),
                (["MIT OR ISC"], ValueError),
            ):
                with self.subTest(name=name, value=value), self.assertRaises(error):
                    LicensePolicy(**{name: value})

    def test_entry_limit(self) -> None:
        LicensePolicy(allow=["MIT"] * MAX_POLICY_ENTRIES)
        with self.assertRaises(ValueError):
            LicensePolicy(allow=["MIT"] * (MAX_POLICY_ENTRIES + 1))


class TestInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory([Component("a", "MIT", "1.0")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "status": "pass",
                "passed": True,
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

    def test_review_and_fail_keep_order(self) -> None:
        review = [Component("z", "MPL-2.0"), Component("a", "MIT")]
        report = evaluate_inventory(review, POLICY)
        self.assertEqual((report.status, report.passed), ("review", False))
        self.assertEqual([d.name for d in report.decisions], ["z", "a"])
        report = evaluate_inventory((*review, Component("b", "AGPL-3.0-only")), POLICY)
        self.assertEqual((report.status, report.passed), ("fail", False))
        self.assertEqual([d.decision for d in report.decisions], ["review", "allow", "deny"])

    def test_component_validation(self) -> None:
        for args in ((1, "MIT"), ("a", None), ("a", "MIT", None)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Component(*args)
        long = "a" * (MAX_NAME_LENGTH + 1)
        for args in (("", "MIT"), (" a", "MIT"), ("a\n", "MIT"), ("a\x00b", "MIT"),
                     (long, "MIT"), ("a", "MIT", long), ("a", "MIT", " ")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Component(*args)
        limit = "a" * MAX_NAME_LENGTH
        Component(limit, "MIT", limit)

    def test_malformed_license_names_component(self) -> None:
        for text in ("", "MIT XOR ISC"):
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "^pkg: "):
                Component("pkg", text)

    def test_argument_errors(self) -> None:
        item = Component("a", "MIT")
        for components, policy in ((None, POLICY), (item, POLICY), (["a"], POLICY), ([item], None)):
            with self.subTest(components=components), self.assertRaises(TypeError):
                evaluate_inventory(components, policy)
        with self.assertRaises(ValueError):
            evaluate_inventory([], POLICY)

    def test_component_limit(self) -> None:
        item = Component("a", "MIT")
        self.assertTrue(evaluate_inventory([item] * MAX_COMPONENTS, POLICY).passed)
        with self.assertRaises(ValueError):
            evaluate_inventory([item] * (MAX_COMPONENTS + 1), POLICY)

    def test_result_type_validation(self) -> None:
        good = ("a", "", "MIT", "allow", ("r",))
        ComponentDecision(*good)
        for index, value, error in (
            (0, "", ValueError),
            (1, None, TypeError),
            (2, "", LicenseExpressionError),
            (3, 1, TypeError),
            (3, "maybe", ValueError),
            (4, ["r"], TypeError),
            (4, (), ValueError),
            (4, ("",), ValueError),
        ):
            args = list(good)
            args[index] = value
            with self.subTest(index=index, value=value), self.assertRaises(error):
                ComponentDecision(*args)
        with self.assertRaises(TypeError):
            GateReport([])
        with self.assertRaises(TypeError):
            GateReport(("a",))
        with self.assertRaises(ValueError):
            GateReport(())


if __name__ == "__main__":
    unittest.main()
