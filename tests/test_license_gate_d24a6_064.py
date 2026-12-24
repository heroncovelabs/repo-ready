"""Tests for the SPDX license expression evaluator and policy gate."""

from __future__ import annotations

import json
import unittest

from repo_ready.license_gate_d24a6_064 import (
    InventoryError,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Operation,
    PolicyError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

CLASSPATH = "GPL-2.0-only WITH Classpath-exception-2.0"


def policy(**overrides: object) -> LicensePolicy:
    settings: dict[str, object] = {"allow": ["MIT", "Apache-2.0"], "deny": ["AGPL-3.0-only"]}
    settings.update(overrides)
    return LicensePolicy(**settings)


class ParserTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            Operation("OR", (License("MIT"), Operation("AND", (License("ISC"), License("Zlib"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        tree = parse_expression("((MIT OR ISC) AND (Zlib OR (0BSD AND X11)))")
        self.assertEqual(tree.operator, "AND")
        self.assertEqual(str(tree), "(MIT OR ISC) AND (Zlib OR (0BSD AND X11))")

    def test_with_binds_to_one_license(self) -> None:
        tree = parse_expression(f"MIT and {CLASSPATH}")
        self.assertEqual(
            tree.operands[1], License("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_license_refs_and_or_later(self) -> None:
        for text in ("LicenseRef-a.1", "DocumentRef-x:LicenseRef-y", "Apache-2.0+"):
            self.assertEqual(parse_expression(text), License(text))

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "()",
            "(MIT",
            "MIT)",
            "MIT OR",
            "AND MIT",
            "MIT ISC",
            "MIT XOR ISC",
            "MIT Or ISC",
            "MIT / ISC",
            "MIT, ISC",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH a WITH b",
            "MIT +",
            "MIT++",
            "NOASSERTION",
            "MIT OR NONE",
            "foo:bar",
            "(" * 100 + "MIT" + ")" * 100,
            "MIT OR " * 1000 + "MIT",
            None,
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)


class EvaluationTests(unittest.TestCase):
    def test_nested_and_or_precedence(self) -> None:
        cases = {
            "MIT OR AGPL-3.0-only AND Unlisted": "allow",
            "(MIT OR AGPL-3.0-only) AND Unlisted": "deny",
            "AGPL-3.0-only AND MIT OR Apache-2.0": "allow",
            "AGPL-3.0-only AND (MIT OR Apache-2.0)": "deny",
            "MPL-2.0 OR (MIT AND (Unlisted OR Apache-2.0))": "allow",
            "MIT AND (MPL-2.0 OR Unlisted)": "review",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(evaluate_expression(text, policy()), expected)

    def test_bare_allow_does_not_cover_exception(self) -> None:
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy()), "deny")

    def test_exact_exception_entry_beats_base_license(self) -> None:
        allowed = policy(allow=[CLASSPATH], deny=["GPL-2.0-only"])
        self.assertEqual(evaluate_expression(CLASSPATH, allowed), "allow")
        self.assertEqual(evaluate_expression("GPL-2.0-only", allowed), "deny")

    def test_base_deny_and_review_cover_exceptions(self) -> None:
        self.assertEqual(evaluate_expression(CLASSPATH, policy()), "review")
        self.assertEqual(evaluate_expression(CLASSPATH, policy(deny=["GPL-2.0"])), "deny")

    def test_deny_beats_review_beats_allow(self) -> None:
        both = policy(allow=["MPL-2.0"])
        self.assertEqual(evaluate_expression("MPL-2.0", both), "review")
        self.assertEqual(evaluate_expression("mpl-2.0", policy(deny=["MPL-2.0"])), "deny")
        without_review = policy(allow=["MPL-2.0"], copyleft_review=[])
        self.assertEqual(evaluate_expression("MPL-2.0", without_review), "allow")

    def test_or_later_spellings(self) -> None:
        denied = policy(deny=["GPL-3.0-or-later", "EPL-2.0"])
        self.assertEqual(evaluate_expression("GPL-3.0+", denied), "deny")
        self.assertEqual(evaluate_expression("EPL-2.0+", denied), "deny")
        self.assertEqual(evaluate_expression("Apache-2.0+", policy()), "allow")


class GateTests(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "b", "version": "1", "license": "MIT OR AGPL-3.0-only"}], policy()
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual(report.components[0].licenses, ("MIT",))

    def test_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "d", "license": "MIT XOR ISC"},
                {"name": "c"},
                {"name": "b", "license": "MPL-2.0 AND MIT"},
                {"name": "a", "license": "MIT AND AGPL-3.0-only"},
            ],
            policy(),
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        a, b, c, d = report.components
        self.assertEqual([item.decision for item in (a, b, c, d)], ["deny", "review", "deny", "deny"])
        self.assertEqual(a.reasons, ("AGPL-3.0-only is on the denylist",))
        self.assertEqual(b.licenses, ("MPL-2.0", "MIT"))
        self.assertEqual(c.error, "no license declared")
        self.assertIn("XOR", d.error)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["counts"], {"allow": 0, "review": 1, "deny": 3})

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], policy())
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_bad_inventory(self) -> None:
        for inventory in ("MIT", {"name": "a"}, [("a", "MIT")], [{"license": "MIT"}]):
            with self.subTest(inventory=inventory), self.assertRaises(InventoryError):
                evaluate_inventory(inventory, policy())

    def test_bad_policy(self) -> None:
        for data in (
            {"denylist": []},
            {"allow": "MIT"},
            {"deny": ["MIT OR ISC"]},
            {"deny": ["MIT XOR"]},
        ):
            with self.subTest(data=data), self.assertRaises(PolicyError):
                LicensePolicy.from_mapping(data)


if __name__ == "__main__":
    unittest.main()
