import json
import unittest

from repo_ready.license_gate_d25o1_054 import (
    ALLOW,
    DENY,
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    REVIEW,
    AndExpression,
    InventoryError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    PolicyError,
    SpdxExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "ISC", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    review=["GPL-3.0-only", "MPL-2.0"],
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

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR ISC))AND(Zlib)"),
            AndExpression((OrExpression((MIT, ISC)), ZLIB)),
        )

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("Apache-2.0 WITH LLVM-exception AND MIT"),
            AndExpression((LicenseTerm("Apache-2.0", exception="LLVM-exception"), MIT)),
        )

    def test_whole_identifier_syntax(self) -> None:
        cases = {
            "GPL-2.0+": LicenseTerm("GPL-2.0", True),
            "LicenseRef-a.1": LicenseTerm("LicenseRef-a.1"),
            "DocumentRef-d:LicenseRef-a": LicenseTerm("DocumentRef-d:LicenseRef-a"),
            "MIT with AdditionRef-x": LicenseTerm("MIT", exception="AdditionRef-x"),
            "MIT WITH DocumentRef-d:AdditionRef-x": LicenseTerm(
                "MIT", exception="DocumentRef-d:AdditionRef-x"
            ),
            "\tMIT\r\nor ISC ": OrExpression((MIT, ISC)),
            "MIT and ISC": AndExpression((MIT, ISC)),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), expected)

    def test_syntax_errors(self) -> None:
        cases = (
            "", "  \n", "()", "(MIT", "MIT)", "MIT AND", "OR MIT", "MIT ISC",
            "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT/ISC", "MIT,ISC",
            "AND", "with", "NONE", "NOASSERTION", "MIT++", "MIT +", "+",
            "LicenseRef-", "LicenseRef-a+", "DocumentRef-d", "DocumentRef-d:MIT",
            "AdditionRef-x", "MIT WITH", "MIT WITH LicenseRef-a", "MIT WITH E+",
            "(MIT) WITH E", "MIT WITH (E)", "MIT WITH E WITH F", "MIT\x0bOR ISC",
            "MÍT", "(MIT ISC)",
        )
        for text in cases:
            with self.subTest(text=text), self.assertRaises(SpdxExpressionError):
                parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)

    def test_length_limit(self) -> None:
        self.assertEqual(parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH)), MIT)
        with self.assertRaises(SpdxExpressionError):
            parse_expression("MIT".ljust(MAX_EXPRESSION_LENGTH + 1))

    def test_depth_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), MIT)
        with self.assertRaises(SpdxExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))


class TestNodes(unittest.TestCase):
    def test_term_validation(self) -> None:
        for args in ((1,), ("MIT", 1), ("MIT", False, 1)):
            with self.subTest(args=args), self.assertRaises(TypeError):
                LicenseTerm(*args)
        for args in (("",), ("a b",), ("MIT", False, ""), ("LicenseRef-a", True)):
            with self.subTest(args=args), self.assertRaises(SpdxExpressionError):
                LicenseTerm(*args)

    def test_compound_validation(self) -> None:
        for node in (AndExpression, OrExpression):
            for bad in ([MIT, ISC], (MIT, "ISC")):
                with self.assertRaises(TypeError):
                    node(bad)
            for short in ((), (MIT,)):
                with self.assertRaises(SpdxExpressionError):
                    node(short)
            self.assertEqual(node((MIT, ISC)).operands, (MIT, ISC))


class TestPolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for kwargs in ({"allow": "MIT"}, {"deny": None}, {"review": {"MIT": 1}}, {"allow": [1]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                LicensePolicy(**kwargs)

    def test_bad_entries_and_empty_policy(self) -> None:
        for entries in ([""], ["MIT OR ISC"], ["MIT AND ISC"], ["MIT XOR"]):
            with self.subTest(entries=entries), self.assertRaises(PolicyError):
                LicensePolicy(allow=entries)
        with self.assertRaises(PolicyError):
            LicensePolicy()

    def test_precedence_between_lists(self) -> None:
        policy = LicensePolicy(allow=["MIT", "ISC"], deny=["mit"], review=["MIT", "ISC"])
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)
        self.assertEqual(evaluate_expression("ISC", policy).decision, REVIEW)


class TestEvaluateExpression(unittest.TestCase):
    def assert_decisions(self, cases: dict[str, str]) -> None:
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(evaluate_expression(text, POLICY).decision, expected)

    def test_operators(self) -> None:
        self.assert_decisions(
            {
                "mit": ALLOW,
                "Unknown-1.0": DENY,
                "MIT AND MPL-2.0": REVIEW,
                "MIT AND AGPL-3.0-only": DENY,
                "AGPL-3.0-only OR MPL-2.0": REVIEW,
                "MIT OR AGPL-3.0-only AND ISC": ALLOW,
                "(MIT OR AGPL-3.0-only) AND GPL-2.0-only": DENY,
                "AGPL-3.0-only AND (MIT OR ISC) OR MPL-2.0": REVIEW,
            }
        )

    def test_with_and_or_later(self) -> None:
        self.assert_decisions(
            {
                "GPL-2.0-only": DENY,
                "GPL-2.0-only WITH Classpath-exception-2.0": ALLOW,
                "GPL-2.0-only WITH Other-exception": DENY,
                "Apache-2.0 WITH LLVM-exception": REVIEW,
                "MPL-2.0 WITH LLVM-exception": REVIEW,
                "Unknown-1.0 WITH LLVM-exception": DENY,
                "Apache-2.0+": ALLOW,
                "AGPL-3.0-only+": DENY,
            }
        )
        policy = LicensePolicy(allow=["X"], deny=["X+"])
        self.assertEqual(evaluate_expression("X+", policy).decision, DENY)
        self.assertEqual(evaluate_expression("X", policy).decision, ALLOW)

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT OR ISC", POLICY).reasons,
            ("MIT: allow (listed license)",),
        )
        self.assertEqual(
            evaluate_expression("Foo OR GPL-2.0-only", POLICY).reasons,
            (
                "Foo: deny (not listed in the policy)",
                "GPL-2.0-only: deny (listed license)",
            ),
        )

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(SpdxExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestEvaluateInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory({"b": "ISC", "a": "MIT"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([c.name for c in report.components], ["a", "b"])

    def test_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [("c", "AGPL-3.0-only"), ("b", "MPL-2.0"), ("a", "MIT")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual([c.decision for c in report.components], [ALLOW, REVIEW, DENY])
        self.assertEqual(
            json.loads(json.dumps(report.to_dict()))["components"][0],
            {
                "name": "a",
                "expression": "MIT",
                "decision": "allow",
                "reasons": ["MIT: allow (listed license)"],
            },
        )

    def test_review_alone_fails_gate(self) -> None:
        self.assertFalse(evaluate_inventory((("a", "MPL-2.0"),), POLICY).passed)

    def test_malformed_expression_names_component(self) -> None:
        for text in ("", "MIT XOR ISC"):
            with self.assertRaisesRegex(SpdxExpressionError, "^bad: "):
                evaluate_inventory({"ok": "MIT", "bad": text}, POLICY)

    def test_wrong_types(self) -> None:
        for value in (None, "MIT", {("a", "MIT")}, ["ab"], [(1, "MIT")], {"a": None}):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_inventory(value, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory({"a": "MIT"}, None)

    def test_invalid_inventory(self) -> None:
        for value in ({}, [], (), [("a",)], [("a", "MIT", "x")], {"": "MIT"},
                      {"  ": "MIT"}, {"a\n": "MIT"}):
            with self.subTest(value=value), self.assertRaises(InventoryError):
                evaluate_inventory(value, POLICY)


if __name__ == "__main__":
    unittest.main()
