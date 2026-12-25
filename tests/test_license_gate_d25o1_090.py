import dataclasses
import json
import unittest

from repo_ready.license_gate_d25o1_090 import (
    MAX_EXPRESSION_LENGTH,
    MAX_NESTING_DEPTH,
    CompoundExpression,
    InventoryError,
    License,
    LicenseExpressionError,
    LicensePolicy,
    PolicyError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    review=["GPL-2.0-only", "GPL-3.0-or-later", "MPL-2.0"],
)


def _decision(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            CompoundExpression(
                "OR",
                (License("MIT"), CompoundExpression("AND", (License("ISC"), License("Zlib")))),
            ),
        )

    def test_nested_parentheses_and_with(self) -> None:
        self.assertEqual(
            parse_expression("((MIT or ISC) and GPL-2.0+ with Classpath-exception-2.0)"),
            CompoundExpression(
                "AND",
                (
                    CompoundExpression("OR", (License("MIT"), License("ISC"))),
                    License("GPL-2.0", True, "Classpath-exception-2.0"),
                ),
            ),
        )

    def test_references_and_whitespace(self) -> None:
        for text in (
            "LicenseRef-a",
            "DocumentRef-d.1:LicenseRef-a",
            "MIT WITH AdditionRef-x",
            "MIT WITH DocumentRef-d:AdditionRef-x",
            "\tMIT\r\nAND(ISC)",
        ):
            with self.subTest(text=text):
                parse_expression(text)

    def test_syntax_errors(self) -> None:
        for text in (
            "", "   ", "()", "(MIT", "MIT)", "MIT AND", "AND MIT", "MIT OR OR ISC",
            "MIT ISC", "(MIT ISC)", "MIT XOR ISC", "MIT And ISC", "MIT Or ISC",
            "MIT && ISC", "MIT/ISC", "MIT, ISC", "MIT +", "MIT++", "+", "-",
            "MIT\vAND ISC", "MIT WITH", "MIT WITH (x)", "(MIT) WITH x",
            "MIT WITH x WITH y", "MIT WITH x+", "MIT WITH LicenseRef-a",
            "AdditionRef-x", "LicenseRef-", "licenseref-a", "LicenseRef-a+",
            "DocumentRef-d", "DocumentRef-d:MIT", "a:LicenseRef-b",
            "DocumentRef-a:DocumentRef-b:LicenseRef-c", "NONE", "NOASSERTION", "with",
        ):  # fmt: skip
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT", ["MIT"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)

    def test_length_limit(self) -> None:
        longest = "MIT".ljust(MAX_EXPRESSION_LENGTH)
        self.assertEqual(parse_expression(longest), License("MIT"))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(longest + " ")

    def test_depth_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), License("MIT"))
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (depth + 1) + "MIT" + ")" * (depth + 1))


class TestEvaluateExpression(unittest.TestCase):
    def test_basic_decisions(self) -> None:
        self.assertEqual(_decision("mit"), "allow")
        self.assertEqual(_decision("MPL-2.0"), "review")
        self.assertEqual(_decision("SSPL-1.0"), "deny")
        self.assertEqual(_decision("Unheard-Of"), "deny")

    def test_precedence(self) -> None:
        self.assertEqual(_decision("MIT OR SSPL-1.0 AND MPL-2.0"), "allow")
        self.assertEqual(_decision("(MIT OR SSPL-1.0) AND MPL-2.0"), "review")
        self.assertEqual(_decision("SSPL-1.0 AND (MIT OR MPL-2.0)"), "deny")
        self.assertEqual(_decision("(SSPL-1.0 OR (MPL-2.0 AND MIT)) AND Apache-2.0"), "review")

    def test_reasons(self) -> None:
        self.assertEqual(
            evaluate_expression("SSPL-1.0 OR Foo", POLICY).to_dict(),
            {
                "decision": "deny",
                "reasons": ["SSPL-1.0: deny", "Foo: deny (not listed in policy)"],
            },
        )
        self.assertEqual(evaluate_expression("MIT OR Apache-2.0", POLICY).reasons, ("MIT: allow",))
        self.assertEqual(
            evaluate_expression("MPL-2.0 AND MIT AND MPL-2.0", POLICY).reasons,
            ("MPL-2.0: review",),
        )

    def test_most_restrictive_list_wins(self) -> None:
        self.assertEqual(_decision("MIT", LicensePolicy(allow=["MIT"], review=["MIT"])), "review")
        self.assertEqual(_decision("MIT", LicensePolicy(review=["MIT"], deny=["MIT"])), "deny")
        self.assertEqual(_decision("MIT", LicensePolicy()), "deny")

    def test_gnu_deprecated_forms(self) -> None:
        self.assertEqual(_decision("AGPL-3.0"), "deny")
        self.assertEqual(_decision("GPL-3.0+"), "review")
        self.assertEqual(_decision("GPL-2.0"), "review")
        self.assertEqual(_decision("GPL-2.0+"), "deny")

    def test_or_later(self) -> None:
        self.assertEqual(_decision("Apache-2.0+"), "allow")
        policy = LicensePolicy(allow=["Apache-2.0"], deny=["Apache-2.0+"])
        self.assertEqual(_decision("Apache-2.0+", policy), "deny")
        self.assertEqual(_decision("Apache-2.0", policy), "allow")

    def test_with_exceptions(self) -> None:
        exception = "GPL-2.0-only WITH Classpath-exception-2.0"
        policy = LicensePolicy(allow=[exception, "MIT"], deny=["GPL-2.0-only"])
        self.assertEqual(_decision(exception, policy), "allow")
        self.assertEqual(_decision("GPL-2.0 with classpath-exception-2.0", policy), "allow")
        self.assertEqual(_decision("GPL-2.0-only", policy), "deny")
        self.assertEqual(_decision("GPL-2.0-only WITH Other-exception", policy), "deny")
        self.assertEqual(_decision("MIT WITH Other-exception", policy), "allow")
        self.assertEqual(_decision("MIT WITH AdditionRef-x", policy), "review")
        self.assertEqual(_decision("MIT WITH DocumentRef-d:AdditionRef-x", policy), "review")
        denied = LicensePolicy(allow=["MIT"], deny=["MIT WITH Bad-exception"])
        self.assertEqual(_decision("MIT WITH Bad-exception", denied), "deny")

    def test_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", {"allow": ["MIT"]})
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (", POLICY)


class TestLicensePolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for name in ("allow", "deny", "review"):
            for value in (None, "MIT", b"MIT", 1, {"MIT": 1}, [1]):
                with self.subTest(name=name, value=value), self.assertRaises(TypeError):
                    LicensePolicy(**{name: value})

    def test_bad_entries(self) -> None:
        for entry in ("", " ", "MIT OR ISC", "MIT AND ISC", "MIT!"):
            with self.subTest(entry=entry), self.assertRaises(PolicyError):
                LicensePolicy(allow=[entry])


    def test_rebuild_from_stored_entries(self) -> None:
        entries = [
            "LicenseRef-A",
            "DocumentRef-D:LicenseRef-B",
            "MIT WITH AdditionRef-X",
            "MIT WITH DocumentRef-D:AdditionRef-Y",
            "GPL-2.0+ WITH Classpath-exception-2.0",
            "Apache-2.0+",
        ]
        policy = LicensePolicy(allow=entries)
        self.assertIn("DocumentRef-d:LicenseRef-b", policy.allow)
        self.assertEqual(LicensePolicy(allow=policy.allow), policy)
        replaced = dataclasses.replace(policy, deny=["SSPL-1.0"])
        self.assertEqual(replaced.allow, policy.allow)
        for entry in entries:
            with self.subTest(entry=entry):
                self.assertEqual(_decision(entry, replaced), "allow")

    def test_normalised_length_limit(self) -> None:
        # "GPL-2.0" gains the five characters of "-only" when normalised.
        head = "GPL-2.0 WITH "
        longest = head + "x" * (MAX_EXPRESSION_LENGTH - len(head) - 5)
        policy = LicensePolicy(allow=[longest])
        self.assertEqual(LicensePolicy(allow=policy.allow), policy)
        with self.assertRaises(PolicyError):
            LicensePolicy(allow=[longest + "x"])


class TestEvaluateInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory({"b": "MIT", "a": "Apache-2.0 OR SSPL-1.0"}, POLICY)
        self.assertTrue(report.passed)
        self.assertEqual([item.component for item in report.components], ["a", "b"])

    def test_fail_and_review(self) -> None:
        report = evaluate_inventory([("m", "MPL-2.0"), ("s", "SSPL-1.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "deny")
        self.assertEqual([item.decision for item in report.components], ["review", "deny"])
        review = evaluate_inventory([["m", "MPL-2.0"]], POLICY)
        self.assertFalse(review.passed)
        self.assertEqual(review.decision, "review")
        json.dumps(report.to_dict())

    def test_repeated_names_are_sorted_by_expression(self) -> None:
        report = evaluate_inventory([("a", "MPL-2.0"), ("a", "MIT")], POLICY)
        self.assertEqual([item.expression for item in report.components], ["MIT", "MPL-2.0"])

    def test_empty_inventory_passes(self) -> None:
        for empty in ({}, [], ()):
            with self.subTest(empty=empty):
                self.assertTrue(evaluate_inventory(empty, POLICY).passed)

    def test_wrong_types(self) -> None:
        for inventory in (None, 1, "a", b"a", ["ab"], [{"a", "MIT"}], [(1, "MIT")], {"a": None}):
            with self.subTest(inventory=inventory), self.assertRaises(TypeError):
                evaluate_inventory(inventory, POLICY)
        with self.assertRaises(TypeError):
            evaluate_inventory({}, None)

    def test_malformed_entries(self) -> None:
        for inventory in ([("a",)], [("a", "MIT", "x")], {"": "MIT"}, {" ": "MIT"}, {"a\n": "MIT"}):
            with self.subTest(inventory=inventory), self.assertRaises(InventoryError):
                evaluate_inventory(inventory, POLICY)

    def test_malformed_expression_rejects_inventory(self) -> None:
        for expression in ("", "MIT XOR ISC"):
            with self.subTest(expression=expression):
                with self.assertRaisesRegex(LicenseExpressionError, "^bad: "):
                    evaluate_inventory({"ok": "MIT", "bad": expression}, POLICY)


if __name__ == "__main__":
    unittest.main()
