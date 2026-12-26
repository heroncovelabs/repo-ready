import json
import unittest

from repo_ready.license_gate_d26o7b_073 import (
    MAX_NESTING,
    CompoundNode,
    LicenseExpressionError,
    LicenseNode,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseNode("MIT")
ISC = LicenseNode("ISC")
ZLIB = LicenseNode("Zlib")

POLICY = LicensePolicy(
    allowlist=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-2.1-or-later", "MPL-2.0", "GPL-3.0-only"],
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        for text in ("MIT", "  MIT ", "(MIT)", "((MIT))"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), MIT)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            CompoundNode("OR", (MIT, CompoundNode("AND", (ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            CompoundNode("OR", (CompoundNode("AND", (MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC) AND Zlib"),
            CompoundNode("AND", (CompoundNode("OR", (MIT, ISC)), ZLIB)),
        )
        self.assertEqual(
            parse_expression("MIT AND (ISC OR (Zlib AND MIT))"),
            CompoundNode(
                "AND", (MIT, CompoundNode("OR", (ISC, CompoundNode("AND", (ZLIB, MIT)))))
            ),
        )

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0"),
            CompoundNode("AND", (MIT, LicenseNode("GPL-2.0-only", "Classpath-exception-2.0"))),
        )

    def test_lower_case_operators_and_license_refs(self) -> None:
        self.assertEqual(parse_expression("MIT or ISC"), CompoundNode("OR", (MIT, ISC)))
        for text in ("LicenseRef-Acme", "DocumentRef-spdx:LicenseRef-Acme", "GPL-2.0+"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), LicenseNode(text))

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "()",
            "(",
            ")",
            "AND",
            "MIT AND",
            "OR MIT",
            "MIT AND OR ISC",
            "(MIT",
            "MIT)",
            "(MIT OR ISC",
            "MIT (ISC)",
            "MIT WITH",
            "MIT WITH AND",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "GPL-2.0-only WITH A WITH B",
            "GPL-2.0 +",
            "LicenseRef-",
            "MIT, ISC",
            "MIT/ISC",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "NOT", "&&", "|", "Or", "And", "With", "ISC"):
            for text in (f"MIT {operator} Zlib", f"(MIT {operator} Zlib)"):
                with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                    parse_expression(text)
        for text in ("MIT XOR ISC", "(MIT XOR ISC)"):
            with self.assertRaisesRegex(LicenseExpressionError, "unknown operator 'XOR'"):
                parse_expression(text)

    def test_non_string_is_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value), self.assertRaises(LicenseExpressionError):
                parse_expression(value)

    def test_nesting_limit(self) -> None:
        self.assertEqual(parse_expression("(" * MAX_NESTING + "MIT" + ")" * MAX_NESTING), MIT)
        for depth in (MAX_NESTING + 1, 100_000):
            with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
                parse_expression("(" * depth + "MIT" + ")" * depth)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(_decide("mit"), "allow")
        self.assertEqual(_decide("MPL-2.0"), "review")
        self.assertEqual(_decide("AGPL-3.0-only"), "deny")

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("Made-Up-1.0", POLICY)
        self.assertEqual(result.decision, "deny")
        self.assertEqual(result.reasons, ("Made-Up-1.0 is not listed in the policy",))

    def test_or_is_least_and_and_is_most_restrictive(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR MPL-2.0"), "review")
        self.assertEqual(_decide("AGPL-3.0-only OR MPL-2.0 OR MIT"), "allow")
        self.assertEqual(_decide("MIT AND MPL-2.0"), "review")
        self.assertEqual(_decide("MIT AND MPL-2.0 AND AGPL-3.0-only"), "deny")

    def test_precedence_changes_the_decision(self) -> None:
        self.assertEqual(_decide("MIT OR ISC AND AGPL-3.0-only"), "allow")
        self.assertEqual(_decide("(MIT OR ISC) AND AGPL-3.0-only"), "deny")
        self.assertEqual(_decide("MIT AND (AGPL-3.0-only OR (ISC AND MPL-2.0))"), "review")

    def test_reasons_name_the_deciding_licenses(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND AGPL-3.0-only", POLICY).reasons,
            ("AGPL-3.0-only matches denylist entry 'AGPL-3.0-only'",),
        )

    def test_exception_entry_precedes_bare_license(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), "deny")
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("GPL-2.0-only WITH Bison-exception-2.2"), "deny")

    def test_exception_without_entry_uses_bare_license(self) -> None:
        self.assertEqual(_decide("Apache-2.0 WITH LLVM-exception"), "allow")
        self.assertEqual(_decide("Made-Up-1.0 WITH LLVM-exception"), "deny")

    def test_exception_can_be_denied(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=["MIT WITH Bad-exception"])
        self.assertEqual(_decide("MIT WITH Bad-exception", policy), "deny")
        self.assertEqual(_decide("MIT", policy), "allow")

    def test_only_and_or_later_spellings(self) -> None:
        self.assertEqual(_decide("GPL-2.0"), "deny")
        self.assertEqual(_decide("GPL-3.0"), "review")
        self.assertEqual(_decide("LGPL-2.1+"), "review")
        # "or later" includes the listed version, but not the other way round.
        self.assertEqual(_decide("GPL-3.0-or-later"), "review")
        self.assertEqual(_decide("LGPL-2.1-only"), "deny")

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestLicensePolicy(unittest.TestCase):
    def test_most_restrictive_list_wins(self) -> None:
        self.assertEqual(
            _decide("MIT", LicensePolicy(["MIT"], ["MIT"], ["MIT"])), "deny"
        )
        self.assertEqual(
            _decide("MIT", LicensePolicy(allowlist=["MIT"], copyleft_review=["MIT"])), "review"
        )

    def test_empty_policy_denies_everything(self) -> None:
        self.assertEqual(_decide("MIT", LicensePolicy()), "deny")

    def test_invalid_entries(self) -> None:
        for entry in ("", "MIT OR ISC", "MIT XOR ISC", None):
            with self.subTest(entry=entry), self.assertRaises(LicenseExpressionError):
                LicensePolicy(denylist=[entry])
        for value in ("MIT", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                LicensePolicy(allowlist=value)


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory({"b": "MIT", "a": "AGPL-3.0-only OR ISC"}, POLICY)
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual([c.name for c in report.components], ["a", "b"])

    def test_review_does_not_pass(self) -> None:
        report = evaluate_inventory({"a": "MIT", "b": "MPL-2.0"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_denied_component_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": " web ", "version": "2.0", "license": "AGPL-3.0-only"},
                {"name": "core", "version": "1.0", "license": "MIT"},
                {"name": "lib", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["counts"], {"allow": 1, "review": 1, "deny": 1})
        self.assertEqual(
            [(c["name"], c["version"], c["decision"]) for c in data["components"]],
            [("core", "1.0", "allow"), ("lib", "", "review"), ("web", "2.0", "deny")],
        )
        self.assertEqual(
            data["components"][1]["reasons"],
            ["MPL-2.0 matches copyleft review list entry 'MPL-2.0'"],
        )

    def test_missing_and_malformed_licenses_are_denied(self) -> None:
        report = evaluate_inventory(
            {"blank": " ", "dangling": "MIT OR", "none": None, "ok": "MIT", "type": 3, "xor": "MIT XOR ISC"},
            POLICY,
        )
        decisions = {c.name: c for c in report.components}
        self.assertEqual(report.status, "fail")
        self.assertEqual(decisions["ok"].decision, "allow")
        for name in ("blank", "dangling", "none", "type", "xor"):
            with self.subTest(name=name):
                self.assertEqual(decisions[name].decision, "deny")
        self.assertEqual(decisions["none"].reasons, ("no license declared",))
        self.assertEqual(
            decisions["xor"].reasons, ("invalid license expression: unknown operator 'XOR'",)
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_inventory(self) -> None:
        for value in ("MIT", None, ["MIT"], [{"name": "a", "version": 1, "license": "MIT"}]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                evaluate_inventory(value, POLICY)
        for value in ({" ": "MIT"}, [{"license": "MIT"}]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                evaluate_inventory(value, POLICY)


if __name__ == "__main__":
    unittest.main()
