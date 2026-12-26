import json
import unittest

from repo_ready.license_gate_d26o7a_110 import (
    ALLOW,
    COPYLEFT_LICENSES,
    DENY,
    MAX_NESTING,
    REVIEW,
    CompoundExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")

POLICY = LicensePolicy(
    allowlist=("MIT", "Apache-2.0", "ISC", "GPL-2.0-only WITH Classpath-exception-2.0"),
    denylist=("AGPL-3.0-only", "SSPL-1.0"),
    copyleft_review=("GPL-2.0-only", "GPL-3.0-or-later", "MPL-2.0"),
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            CompoundExpression("OR", (MIT, CompoundExpression("AND", (ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            CompoundExpression("OR", (CompoundExpression("AND", (MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC) AND Zlib"),
            CompoundExpression("AND", (CompoundExpression("OR", (MIT, ISC)), ZLIB)),
        )
        self.assertEqual(parse_expression("((MIT))"), MIT)

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 WITH LLVM-exception"),
            CompoundExpression("AND", (MIT, LicenseTerm("Apache-2.0", "LLVM-exception"))),
        )

    def test_references_and_or_later(self) -> None:
        for text in ("GPL-2.0+", "LicenseRef-Acme", "DocumentRef-x:LicenseRef-Acme"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), LicenseTerm(text))

    def test_syntax_errors(self) -> None:
        for text in (
            "",
            "   ",
            "()",
            "(MIT",
            "MIT)",
            "(MIT ISC)",
            "MIT AND",
            "OR MIT",
            "MIT AND OR ISC",
            "MIT (ISC)",
            "MIT WITH",
            "MIT WITH (LLVM-exception)",
            "MIT WITH AND",
            "MIT WITH A WITH B",
            "(MIT) WITH LLVM-exception",
            "(MIT OR ISC) WITH LLVM-exception",
            "MIT/ISC",
            "MIT, ISC",
            "MIT++",
            "LicenseRef-",
            "NONE",
            "NOASSERTION",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "NOT", "and", "or", "with", "&&", "|", "+"):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                    parse_expression(f"MIT {operator} ISC")

    def test_nesting_limit(self) -> None:
        self.assertEqual(parse_expression("(" * MAX_NESTING + "MIT" + ")" * MAX_NESTING), MIT)
        for depth in (MAX_NESTING + 1, 100_000):
            with self.subTest(depth=depth), self.assertRaises(LicenseExpressionError):
                parse_expression("(" * depth + "MIT" + ")" * depth)

    def test_sibling_groups_do_not_count_as_nesting(self) -> None:
        node = parse_expression(" AND ".join(["(MIT)"] * (MAX_NESTING + 1)))
        self.assertEqual(len(node.operands), MAX_NESTING + 1)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(_decide("mit"), ALLOW)
        self.assertEqual(_decide("MPL-2.0"), REVIEW)
        self.assertEqual(_decide("SSPL-1.0"), DENY)
        self.assertEqual(_decide("Made-Up-1.0"), DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0"), REVIEW)
        self.assertEqual(_decide("SSPL-1.0 OR MPL-2.0 OR MIT"), ALLOW)
        self.assertEqual(_decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(_decide("MIT AND MPL-2.0 AND SSPL-1.0"), DENY)

    def test_nested_precedence_changes_the_decision(self) -> None:
        self.assertEqual(_decide("MIT OR ISC AND SSPL-1.0"), ALLOW)
        self.assertEqual(_decide("(MIT OR ISC) AND SSPL-1.0"), DENY)
        self.assertEqual(_decide("((MIT OR SSPL-1.0) AND (MPL-2.0 OR SSPL-1.0))"), REVIEW)

    def test_with_exception(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(_decide("GPL-2.0-only WITH Bison-exception-2.2"), REVIEW)
        self.assertEqual(_decide("Apache-2.0 WITH LLVM-exception"), ALLOW)
        self.assertEqual(_decide("SSPL-1.0 WITH LLVM-exception"), DENY)

    def test_exception_can_be_denied_specifically(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=["MIT WITH Odd-exception"])
        self.assertEqual(_decide("MIT WITH Odd-exception", policy), DENY)
        self.assertEqual(_decide("MIT", policy), ALLOW)

    def test_unknown_exception_needs_its_own_entry(self) -> None:
        self.assertEqual(_decide("MIT WITH Commons-Clause"), DENY)
        self.assertEqual(_decide("MPL-2.0 WITH Commons-Clause"), REVIEW)
        self.assertEqual(_decide("MIT WITH AdditionRef-NoResale"), DENY)
        policy = LicensePolicy(allowlist=["MIT WITH AdditionRef-NoResale"])
        self.assertEqual(_decide("MIT WITH AdditionRef-NoResale", policy), ALLOW)

    def test_or_later_and_deprecated_ids(self) -> None:
        self.assertEqual(_decide("GPL-2.0"), REVIEW)
        self.assertEqual(_decide("GPL-3.0+"), REVIEW)
        self.assertEqual(_decide("GPL-2.0-or-later"), REVIEW)
        self.assertEqual(_decide("AGPL-3.0-or-later"), DENY)
        self.assertEqual(_decide("Apache-2.0+"), ALLOW)
        # "or later" on a list does not cover the "only" license.
        self.assertEqual(_decide("GPL-3.0-only"), DENY)

    def test_strictest_list_wins(self) -> None:
        self.assertEqual(
            _decide("MIT", LicensePolicy(["MIT"], ["MIT"], ["MIT"])),
            DENY,
        )
        self.assertEqual(
            _decide("MIT", LicensePolicy(allowlist=["MIT"], copyleft_review=["MIT"])),
            REVIEW,
        )

    def test_reasons_name_the_deciding_licenses(self) -> None:
        self.assertEqual(
            evaluate_expression("MIT AND SSPL-1.0 AND Made-Up-1.0", POLICY).reasons,
            ("SSPL-1.0 is on the denylist", "Made-Up-1.0 is not on any policy list"),
        )
        self.assertEqual(
            evaluate_expression("SSPL-1.0 OR MIT OR ISC", POLICY).reasons,
            ("MIT is on the allowlist",),
        )

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestLicensePolicy(unittest.TestCase):
    def test_empty_policy_denies(self) -> None:
        self.assertEqual(_decide("MIT", LicensePolicy()), DENY)

    def test_copyleft_licenses_are_valid_entries(self) -> None:
        policy = LicensePolicy(copyleft_review=COPYLEFT_LICENSES)
        for spdx in COPYLEFT_LICENSES:
            with self.subTest(spdx=spdx):
                self.assertEqual(_decide(spdx, policy), REVIEW)

    def test_invalid_entries(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist="MIT")
        with self.assertRaises(TypeError):
            LicensePolicy(allowlist=[1])
        with self.assertRaisesRegex(ValueError, "denylist entry must be a single license"):
            LicensePolicy(denylist=["MIT OR ISC"])
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(denylist=["MIT AND"])


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "b", "license": "MIT"}, {"name": "a", "license": "ISC OR SSPL-1.0"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([c.name for c in report.components], ["a", "b"])

    def test_review_blocks_the_gate(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, REVIEW)

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "copyleft", "license": "MPL-2.0"},
                {"name": "denied", "license": "SSPL-1.0"},
                {"name": "malformed", "license": "MIT XOR ISC"},
                {"name": "missing", "license": None},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(
            {c.name: (c.decision, c.reasons) for c in report.components},
            {
                "ok": (ALLOW, ("MIT is on the allowlist",)),
                "copyleft": (REVIEW, ("MPL-2.0 requires copyleft review",)),
                "denied": (DENY, ("SSPL-1.0 is on the denylist",)),
                "malformed": (
                    DENY,
                    (
                        "invalid license expression: unknown operator 'XOR'; "
                        "expected AND, OR or WITH",
                    ),
                ),
                "missing": (DENY, ("no license declared",)),
            },
        )

    def test_to_dict_is_json_ready(self) -> None:
        report = evaluate_inventory([{"name": "a", "version": "1", "license": "MIT"}], POLICY)
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "passed": True,
                "decision": "allow",
                "counts": {"allow": 1, "review": 0, "deny": 0},
                "components": [
                    {
                        "name": "a",
                        "version": "1",
                        "license": "MIT",
                        "decision": "allow",
                        "reasons": ["MIT is on the allowlist"],
                    }
                ],
            },
        )

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_invalid_components(self) -> None:
        for component, error in (
            ("MIT", TypeError),
            ({"license": "MIT"}, ValueError),
            ({"name": " ", "license": "MIT"}, ValueError),
            ({"name": "a", "license": ["MIT"]}, TypeError),
            ({"name": "a", "version": 1, "license": "MIT"}, TypeError),
        ):
            with self.subTest(component=component), self.assertRaises(error):
                evaluate_inventory([component], POLICY)


if __name__ == "__main__":
    unittest.main()
