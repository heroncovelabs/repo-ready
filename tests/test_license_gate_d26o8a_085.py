import json
import unittest

from repo_ready.license_gate_d26o8a_085 import (
    COPYLEFT_LICENSES,
    MAX_NESTING_DEPTH,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    OperatorNode,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseNode("MIT")
ISC = LicenseNode("ISC")
ZLIB = LicenseNode("Zlib")

POLICY = LicensePolicy(
    allowlist=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "GPL-2.0-only", "SSPL-1.0"],
    copyleft_review=["MPL-2.0", "LGPL-3.0-or-later", "GPL-3.0-only"],
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        for text in ("MIT", "GPL-2.0+", "LicenseRef-Acme", "DocumentRef-x:LicenseRef-Acme"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(f" {text} "), LicenseNode(text))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            OperatorNode("OR", (MIT, OperatorNode("AND", (ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            OperatorNode("OR", (OperatorNode("AND", (MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC) AND Zlib"),
            OperatorNode("AND", (OperatorNode("OR", (MIT, ISC)), ZLIB)),
        )
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR (Zlib))))"),
            OperatorNode("AND", (MIT, OperatorNode("OR", (ISC, ZLIB)))),
        )

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 WITH LLVM-exception"),
            OperatorNode("AND", (MIT, LicenseNode("Apache-2.0", "LLVM-exception"))),
        )

    def test_lower_case_operators(self) -> None:
        self.assertEqual(
            parse_expression("MIT or ISC and Zlib"), parse_expression("MIT OR ISC AND Zlib")
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "()",
            "(MIT",
            "MIT)",
            "(MIT ISC)",
            "MIT (ISC)",
            "AND MIT",
            "MIT OR",
            "MIT AND OR ISC",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH (LLVM-exception)",
            "MIT WITH A WITH B",
            "(MIT) WITH LLVM-exception",
            "WITH LLVM-exception",
            "MIT/ISC",
            "MIT, ISC",
            "MIT++",
            "LicenseRef-",
            "GPL-2.0-only+",
            "NONE",
            "MIT OR NOASSERTION",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "NOT", "And", "&&", "|", "+"):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(f"MIT {operator} ISC")

    def test_nesting_limit(self) -> None:
        deepest = "(" * MAX_NESTING_DEPTH + "MIT" + ")" * MAX_NESTING_DEPTH
        self.assertEqual(parse_expression(deepest), MIT)
        self.assertEqual(
            parse_expression(f"{deepest} AND {deepest}"), OperatorNode("AND", (MIT, MIT))
        )
        with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
            parse_expression("(" * 5000 + "MIT" + ")" * 5000)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        for text, expected in (
            ("mit", "allow"),
            ("MPL-2.0", "review"),
            ("SSPL-1.0", "deny"),
            ("Made-Up-1.0", "deny"),
        ):
            with self.subTest(text=text):
                self.assertEqual(_decide(text), expected)

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0 OR MIT"), "allow")
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0"), "review")
        self.assertEqual(_decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(_decide("MIT AND MPL-2.0 AND SSPL-1.0"), "deny")

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(_decide("MIT OR ISC AND SSPL-1.0"), "allow")
        self.assertEqual(_decide("(MIT OR ISC) AND SSPL-1.0"), "deny")
        self.assertEqual(_decide("(MIT AND (SSPL-1.0 OR (ISC AND MPL-2.0)))"), "review")

    def test_with_exception(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), "deny")
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH GCC-exception-3.1"), "deny")
        self.assertEqual(_decide("GPL-3.0-only WITH GCC-exception-3.1"), "review")
        self.assertEqual(_decide("Zlib WITH LLVM-exception"), "deny")

    def test_unlisted_exception_on_allowed_license_needs_review(self) -> None:
        result = evaluate_expression("Apache-2.0 WITH LLVM-exception", POLICY)
        self.assertEqual(result.decision, "review")
        self.assertIn("only Apache-2.0 itself is allowlisted", result.reasons[0])

    def test_or_later_and_deprecated_gnu_ids(self) -> None:
        self.assertEqual(_decide("GPL-2.0"), "deny")
        self.assertEqual(_decide("LGPL-3.0+"), "review")
        self.assertEqual(_decide("Apache-2.0+"), "allow")
        policy = LicensePolicy(allowlist=["GPL-2.0"])
        self.assertEqual(_decide("GPL-2.0-only", policy), "allow")
        self.assertEqual(_decide("GPL-2.0-or-later", policy), "deny")

    def test_list_precedence(self) -> None:
        everywhere = LicensePolicy(["MIT"], ["MIT"], ["MIT"])
        self.assertEqual(_decide("MIT", everywhere), "deny")
        self.assertEqual(_decide("MIT", LicensePolicy(["MIT"], [], ["MIT"])), "review")

    def test_reasons_name_the_deciding_licenses(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND SSPL-1.0 AND Foo-1.0", POLICY).reasons,
            ("SSPL-1.0 is on the denylist", "Foo-1.0 is not covered by the policy"),
        )
        self.assertEqual(
            evaluate_expression("SSPL-1.0 OR MIT", POLICY).reasons, ("MIT is on the allowlist",)
        )

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (ISC", POLICY)


class TestLicensePolicy(unittest.TestCase):
    def test_copyleft_licenses_are_valid_entries(self) -> None:
        policy = LicensePolicy(copyleft_review=COPYLEFT_LICENSES)
        for license_id in COPYLEFT_LICENSES:
            with self.subTest(license_id=license_id):
                self.assertEqual(_decide(license_id, policy), "review")

    def test_invalid_entries(self) -> None:
        for entry in ("", "MIT OR ISC", "MIT ISC"):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(LicenseExpressionError, "denylist entry"):
                    LicensePolicy(denylist=[entry])
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist=[None])


class TestEvaluateInventory(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "b", "license": "MIT"}, {"name": "a", "license": "SSPL-1.0 OR ISC"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual([(c.name, c.decision) for c in report.components], [("a", "allow"), ("b", "allow")])

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "MPL-2.0"}], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, "review")

    def test_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "good", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "license": "MPL-2.0"},
                {"name": "bad", "version": "2.0", "license": "SSPL-1.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["decision"], "deny")
        self.assertEqual(data["counts"], {"allow": 1, "review": 1, "deny": 1})
        self.assertEqual(
            data["components"][0],
            {
                "name": "bad",
                "version": "2.0",
                "license": "SSPL-1.0",
                "decision": "deny",
                "reasons": ["SSPL-1.0 is on the denylist"],
            },
        )
        self.assertEqual(
            [c["decision"] for c in data["components"]], ["deny", "review", "allow"]
        )

    def test_missing_or_malformed_license_is_denied(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a"},
                {"name": "b", "license": " "},
                {"name": "c", "license": "MIT XOR ISC"},
                {"name": "d", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], ["deny", "deny", "deny", "allow"])
        self.assertEqual(report.components[0].reasons, ("no license declared",))
        self.assertEqual(
            report.components[2].reasons,
            ("malformed license expression: unknown operator 'XOR'",),
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_inventory(self) -> None:
        for components in ({}, "", None, ["MIT"], [{"name": "a", "license": ["MIT"]}]):
            with self.subTest(components=components), self.assertRaises(TypeError):
                evaluate_inventory(components, POLICY)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": " ", "license": "MIT"}], POLICY)


if __name__ == "__main__":
    unittest.main()
