import json
import unittest

from repo_ready.license_gate_d26o7c_098 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    AndExpression,
    Component,
    ComponentDecision,
    ExpressionResult,
    GateReport,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    OrExpression,
    PolicyError,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=("MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"),
    deny=("AGPL-3.0-only",),
    copyleft_review=("GPL-2.0-only", "LGPL-3.0-only"),
)
A, B, C = LicenseId("A"), LicenseId("B"), LicenseId("C")


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParse(unittest.TestCase):
    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(parse_expression("A OR B AND C"), OrExpression((A, AndExpression((B, C)))))
        self.assertEqual(parse_expression("A AND B OR C"), OrExpression((AndExpression((A, B)), C)))
        self.assertEqual(
            parse_expression("(A OR B) AND C"), AndExpression((OrExpression((A, B)), C))
        )
        self.assertEqual(parse_expression("((A))"), A)

    def test_forms(self) -> None:
        cases = {
            "GPL-2.0+": LicenseId("GPL-2.0", True),
            "GPL-2.0+ WITH Bison-exception-2.2": LicenseId("GPL-2.0", True, "Bison-exception-2.2"),
            "LicenseRef-x.1": LicenseId("LicenseRef-x.1"),
            "DocumentRef-d:LicenseRef-x": LicenseId("DocumentRef-d:LicenseRef-x"),
            "MIT with AdditionRef-y": LicenseId("MIT", False, "AdditionRef-y"),
            "MIT WITH DocumentRef-d:AdditionRef-y": LicenseId(
                "MIT", False, "DocumentRef-d:AdditionRef-y"
            ),
        }
        for text, node in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), node)
        self.assertEqual(parse_expression("\tA\nor\r\nB "), OrExpression((A, B)))
        self.assertEqual(str(LicenseId("A", True, "E")), "A+ WITH E")

    def test_syntax_errors(self) -> None:
        cases = (
            "", "   ", "AND", "MIT AND", "OR MIT", "MIT OR OR ISC", "MIT ISC",
            "MIT XOR ISC", "MIT && ISC", "MIT And ISC", "MIT, ISC", "()", "(MIT",
            "MIT)", "(MIT ISC)", "(MIT)AND ISC", "MIT AND(ISC)", "MIT WITH",
            "MIT WITH (E)", "(MIT) WITH E", "MIT WITH E WITH F", "MIT WITH E+",
            "MIT WITH LicenseRef-x", "AdditionRef-x", "LicenseRef-x+", "LicenseRef-",
            "DocumentRef-d", "MIT++", "MIT +", "NONE", "NOASSERTION", "MIT\u00a0OR ISC",
            "M\u00cdT",
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT", ["MIT"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)  # type: ignore[arg-type]

    def test_length_limit(self) -> None:
        longest = "A" * MAX_EXPRESSION_LENGTH
        self.assertEqual(parse_expression(longest), LicenseId(longest))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(longest + "A")

    def test_nesting_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "A" + ")" * depth), A)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (depth + 1) + "A" + ")" * (depth + 1))

    def test_node_validation(self) -> None:
        for args in ((1,), ("A", 1), ("A", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseId(*args)  # type: ignore[arg-type]
        for args in (("",), ("A+",), ("A B",), ("LicenseRef-x", True), ("A", False, "")):
            with self.subTest(args=args), self.assertRaises(LicenseExpressionError):
                LicenseId(*args)  # type: ignore[arg-type]
        for node in (AndExpression, OrExpression):
            with self.assertRaises(TypeError):
                node([A, B])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                node((A, "B"))  # type: ignore[arg-type]
            for operands in ((), (A,)):
                with self.assertRaises(LicenseExpressionError):
                    node(operands)


class TestPolicy(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        cases = {
            "mit": "allow",
            "AGPL-3.0-only": "deny",
            "AGPL-3.0-only+": "deny",
            "AGPL-3.0-only WITH E": "deny",
            "Unknown-1.0": "deny",
            "LGPL-3.0-only": "review",
            "LGPL-3.0-only+": "review",
            "GPL-2.0-only": "review",
            "GPL-2.0-only WITH classpath-exception-2.0": "allow",
            "GPL-2.0-only WITH Other-exception": "review",
            "MIT WITH LLVM-exception": "deny",
            "MIT+": "deny",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_decision(text), expected)

    def test_list_priority_and_or_later(self) -> None:
        policy = LicensePolicy(["A+", "B", "C WITH E"], ["B"], ["C WITH E"])
        self.assertEqual(_decision("A", policy), "allow")
        self.assertEqual(_decision("A+", policy), "allow")
        self.assertEqual(_decision("B", policy), "deny")
        self.assertEqual(_decision("C WITH E", policy), "review")
        self.assertEqual(_decision("A WITH E", LicensePolicy(["A"], ["A WITH E"])), "deny")

    def test_nested_and_or(self) -> None:
        cases = {
            "MIT OR AGPL-3.0-only": "allow",
            "MIT AND AGPL-3.0-only": "deny",
            "LGPL-3.0-only OR AGPL-3.0-only": "review",
            "MIT AND LGPL-3.0-only": "review",
            "MIT OR AGPL-3.0-only AND Unknown": "allow",
            "(MIT OR AGPL-3.0-only) AND Unknown": "deny",
            "Apache-2.0 AND (AGPL-3.0-only OR (LGPL-3.0-only AND MIT))": "review",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(_decision(text), expected)

    def test_reasons_are_deciding_and_unique(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND X AND X AND AGPL-3.0-only", POLICY),
            ExpressionResult(
                "deny", ("X: not on the allowlist", "AGPL-3.0-only: on the denylist")
            ),
        )
        self.assertEqual(
            evaluate_expression("X OR MIT", POLICY).reasons, ("MIT: on the allowlist",)
        )

    def test_entries_sorted_unique_and_optional_lists_empty(self) -> None:
        policy = LicensePolicy({"MIT", "ISC", "(MIT)"})  # type: ignore[arg-type]
        self.assertEqual(policy.allow, ("ISC", "MIT"))
        self.assertEqual((policy.deny, policy.copyleft_review), ((), ()))

    def test_invalid_policy(self) -> None:
        for field in ("allow", "deny", "copyleft_review"):
            for value in ("MIT", None, [1]):
                with self.subTest(field=field, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{"allow": ["MIT"], field: value})
            for entry in ("", "MIT OR ISC", "MIT AND ISC", "bad entry"):
                with self.subTest(field=field, entry=entry), self.assertRaises(PolicyError):
                    LicensePolicy(**{"allow": ["MIT"], field: [entry]})
        with self.assertRaises(PolicyError):
            LicensePolicy([])

    def test_evaluate_argument_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)  # type: ignore[arg-type]
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT NOT ISC", POLICY)


class TestComponents(unittest.TestCase):
    def test_gate_pass(self) -> None:
        report = evaluate_components([Component("a", "MIT", "1.0")], POLICY)
        self.assertTrue(report.passed)
        self.assertEqual(
            report.to_dict(),
            {
                "passed": True,
                "decision": "allow",
                "components": [
                    {
                        "name": "a",
                        "version": "1.0",
                        "license": "MIT",
                        "decision": "allow",
                        "reasons": ["MIT: on the allowlist"],
                    }
                ],
            },
        )
        json.dumps(report.to_dict())

    def test_gate_fail_keeps_order(self) -> None:
        inventory = (
            Component("z", "AGPL-3.0-only"),
            Component("a", "MIT", "1"),
            Component("a", "LGPL-3.0-only", "2"),
        )
        report = evaluate_components(inventory, POLICY)
        self.assertEqual([d.decision for d in report.decisions], ["deny", "allow", "review"])
        self.assertEqual(report.decision, "deny")
        self.assertFalse(report.passed)

    def test_review_does_not_pass(self) -> None:
        report = evaluate_components([Component("a", "LGPL-3.0-only")], POLICY)
        self.assertEqual(report.decision, "review")
        self.assertFalse(report.passed)

    def test_invalid_component(self) -> None:
        for args in ((1, "MIT"), ("a", None), ("a", "MIT", None)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                Component(*args)  # type: ignore[arg-type]
        for args in (("", "MIT"), (" a", "MIT"), ("a\n", "MIT"), ("a", "MIT", " ")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                Component(*args)
        for text in ("", "MIT NOR ISC"):
            with self.assertRaisesRegex(LicenseExpressionError, "^pkg: "):
                Component("pkg", text)

    def test_invalid_inventory(self) -> None:
        item = Component("a", "MIT")
        for inventory in (None, "a", {item}, [("a", "MIT")]):
            with self.subTest(inventory=inventory), self.assertRaises(TypeError):
                evaluate_components(inventory, POLICY)  # type: ignore[arg-type]
        for inventory in ([], [item, item]):
            with self.subTest(inventory=inventory), self.assertRaises(ValueError):
                evaluate_components(inventory, POLICY)
        with self.assertRaises(TypeError):
            evaluate_components([item], None)  # type: ignore[arg-type]

    def test_result_type_validation(self) -> None:
        item = Component("a", "MIT")
        for args in ((1, ("r",)), ("allow", ["r"]), ("allow", (1,))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                ExpressionResult(*args)  # type: ignore[arg-type]
        for args in (("maybe", ("r",)), ("allow", ()), ("allow", (" ",))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                ExpressionResult(*args)
        with self.assertRaises(TypeError):
            ComponentDecision("a", "allow", ("r",))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ComponentDecision(item, "maybe", ("r",))
        for value in ([], (item,)):
            with self.subTest(value=value), self.assertRaises(TypeError):
                GateReport(value)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            GateReport(())


if __name__ == "__main__":
    unittest.main()
