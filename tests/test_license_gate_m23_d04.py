import json
import unittest

from repo_ready.license_gate_m23_d04 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    Component,
    ComponentDecision,
    CompoundExpression,
    ExpressionDecision,
    GateReport,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["GPL-2.0-only", "MPL-2.0"],
)


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParse(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            CompoundExpression(
                "OR",
                (
                    LicenseTerm("MIT"),
                    CompoundExpression("AND", (LicenseTerm("ISC"), LicenseTerm("Zlib"))),
                ),
            ),
        )

    def test_nested_parentheses(self) -> None:
        text = "(MIT OR (ISC AND (Zlib OR 0BSD))) AND Apache-2.0"
        self.assertEqual(str(parse_expression(text)), text)

    def test_with_plus_and_references(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ with Bison-exception-2.2"),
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
        self.assertEqual(str(parse_expression("\tMIT\nand(ISC or Zlib) ")), "MIT AND (ISC OR Zlib)")

    def test_syntax_errors(self) -> None:
        cases = (
            "", "   ", "()", "(MIT", "MIT)", "(MIT ISC)", "MIT ISC", "MIT AND", "OR MIT",
            "MIT AND OR ISC", "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT WITH",
            "MIT With x", "(MIT) WITH x", "MIT WITH (x)", "MIT WITH x WITH y",
            "MIT WITH x+", "MIT WITH LicenseRef-x", "AdditionRef-x", "LicenseRef-",
            "licenseref-x", "DocumentRef-d", "LicenseRef-a+", "MIT++", "+", "MIT +",
            "MIT/ISC", "MIT\u00a0OR ISC", "NONE", "NOASSERTION", "and",
        )  # fmt: skip
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)  # type: ignore[arg-type]

    def test_length_limit(self) -> None:
        parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH))
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH + 1))

    def test_depth_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        parse_expression("(" * depth + "MIT" + ")" * depth)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))


class TestNodes(unittest.TestCase):
    def test_term_validation(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("MIT", False, ""), ("LicenseRef-a", True)):
            with self.subTest(args=args), self.assertRaises(LicenseExpressionError):
                LicenseTerm(*args)

    def test_compound_validation(self) -> None:
        term = LicenseTerm("MIT")
        for args in ((1, (term, term)), ("AND", [term, term]), ("AND", (term, "MIT"))):
            with self.subTest(args=args), self.assertRaises(TypeError):
                CompoundExpression(*args)
        for args in (("XOR", (term, term)), ("AND", (term,)), ("OR", ())):
            with self.subTest(args=args), self.assertRaises(ValueError):
                CompoundExpression(*args)


class TestPolicy(unittest.TestCase):
    def test_sorted_without_duplicates(self) -> None:
        self.assertEqual(LicensePolicy(allow=["MIT", "ISC", "MIT"]).allow, ("ISC", "MIT"))

    def test_single_non_empty_list_is_enough(self) -> None:
        for field in ("allow", "deny", "review"):
            with self.subTest(field=field):
                LicensePolicy(**{field: {"MIT"}})

    def test_invalid_policies(self) -> None:
        for field in ("allow", "deny", "review"):
            for value, error in (
                ("MIT", TypeError),
                (None, TypeError),
                ([1], TypeError),
                ([""], LicenseExpressionError),
                (["MIT OR ISC"], ValueError),
            ):
                with self.subTest(field=field, value=value), self.assertRaises(error):
                    LicensePolicy(**{field: value})
        with self.assertRaises(ValueError):
            LicensePolicy()


class TestEvaluateExpression(unittest.TestCase):
    def test_basic_decisions(self) -> None:
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("MPL-2.0"), "review")
        self.assertEqual(_decision("AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("Unheard-Of-1.0"), "deny")

    def test_and_takes_worst_or_takes_best(self) -> None:
        self.assertEqual(_decision("MIT AND MPL-2.0"), "review")
        self.assertEqual(_decision("MIT AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("MPL-2.0 OR AGPL-3.0-only"), "review")
        self.assertEqual(_decision("AGPL-3.0-only OR MIT"), "allow")

    def test_precedence_changes_outcome(self) -> None:
        self.assertEqual(_decision("MIT OR MPL-2.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(_decision("(MIT OR MPL-2.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decision("((AGPL-3.0-only OR MPL-2.0) AND MIT) OR Zlib"), "review")

    def test_reasons_come_from_deciding_operands(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND MPL-2.0 AND MPL-2.0", POLICY),
            ExpressionDecision("review", ("MPL-2.0 requires copyleft review",)),
        )

    def test_with_exceptions(self) -> None:
        self.assertEqual(_decision("GPL-2.0-only"), "review")
        self.assertEqual(_decision("GPL-2.0-only WITH classpath-exception-2.0"), "allow")
        self.assertEqual(_decision("GPL-2.0-only WITH Other-exception"), "review")
        self.assertEqual(_decision("MIT WITH Other-exception"), "deny")
        self.assertEqual(_decision("AGPL-3.0-only WITH Other-exception"), "deny")

    def test_specific_review_and_deny_beat_allow(self) -> None:
        term = "GPL-2.0-only WITH Font-exception-2.0"
        self.assertEqual(_decision(term, LicensePolicy(allow=[term], review=[term])), "review")
        self.assertEqual(_decision(term, LicensePolicy(allow=[term], deny=[term])), "deny")
        self.assertEqual(
            _decision(term, LicensePolicy(allow=[term], deny=["GPL-2.0-only"])), "deny"
        )

    def test_or_later_matching(self) -> None:
        self.assertEqual(_decision("MIT+"), "deny")
        self.assertEqual(_decision("MPL-2.0+"), "review")
        policy = LicensePolicy(allow=["EPL-1.0"], deny=["EPL-1.0+"])
        self.assertEqual(_decision("EPL-1.0", policy), "allow")
        self.assertEqual(_decision("EPL-1.0+", policy), "deny")

    def test_license_ref_is_case_sensitive(self) -> None:
        policy = LicensePolicy(allow=["LicenseRef-Acme"])
        self.assertEqual(_decision("LicenseRef-Acme", policy), "allow")
        self.assertEqual(_decision("LicenseRef-acme", policy), "deny")

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)  # type: ignore[arg-type]
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (", POLICY)


class TestGate(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_components([Component("a", "MIT")], POLICY)
        self.assertTrue(report.passed)

    def test_fail_keeps_order_and_is_json_ready(self) -> None:
        report = evaluate_components(
            (Component("z", "AGPL-3.0-only"), Component("m", "MPL-2.0"), Component("a", "MIT")),
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            [(d.name, d.decision) for d in report.decisions],
            [("z", "deny"), ("m", "review"), ("a", "allow")],
        )
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(
            data["components"][0],
            {
                "name": "z",
                "license": "AGPL-3.0-only",
                "decision": "deny",
                "reasons": ["AGPL-3.0-only is on the denylist"],
            },
        )

    def test_review_alone_fails_gate(self) -> None:
        self.assertFalse(evaluate_components([Component("m", "MPL-2.0")], POLICY).passed)

    def test_invalid_arguments(self) -> None:
        good = [Component("a", "MIT")]
        for components, policy, error in (
            ([], POLICY, ValueError),
            ("a", POLICY, TypeError),
            ([("a", "MIT")], POLICY, TypeError),
            (good, None, TypeError),
        ):
            with self.subTest(components=components), self.assertRaises(error):
                evaluate_components(components, policy)  # type: ignore[arg-type]

    def test_invalid_components(self) -> None:
        for name, text, error in (
            (1, "MIT", TypeError),
            ("", "MIT", ValueError),
            ("  ", "MIT", ValueError),
            ("a\n", "MIT", ValueError),
            ("a", None, TypeError),
            ("a", "", LicenseExpressionError),
            ("a", "MIT XOR ISC", LicenseExpressionError),
        ):
            with self.subTest(name=name, text=text), self.assertRaises(error):
                Component(name, text)  # type: ignore[arg-type]

    def test_result_validation(self) -> None:
        for args, error in (
            ((1, ("r",)), TypeError),
            (("maybe", ("r",)), ValueError),
            (("allow", ["r"]), TypeError),
            (("allow", (1,)), TypeError),
            (("allow", ()), ValueError),
            (("allow", (" ",)), ValueError),
        ):
            with self.subTest(args=args):
                with self.assertRaises(error):
                    ExpressionDecision(*args)
                with self.assertRaises(error):
                    ComponentDecision("a", "MIT", *args)
        with self.assertRaises(ValueError):
            ComponentDecision("", "MIT", "allow", ("r",))
        with self.assertRaises(TypeError):
            GateReport([])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            GateReport(())


if __name__ == "__main__":
    unittest.main()
