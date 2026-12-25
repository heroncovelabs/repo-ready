import unittest

from repo_ready.license_gate_d24e1_316 import (
    And,
    Decision,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "SSPL-1.0"},
    copyleft_review={"GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"},
)


def component(name: str, license: object, version: str = "1.0.0") -> dict:
    return {"name": name, "version": version, "license": license}


def decide(license: object):
    return evaluate_inventory([component("pkg", license)], POLICY).components[0]


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or((And((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        parsed = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            parsed,
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )
        self.assertEqual(str(parsed), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_or_later_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))

    def test_round_trip_string(self) -> None:
        text = "MIT AND (Apache-2.0 OR BSD-3-Clause)"
        self.assertEqual(str(parse_expression(text)), text)


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: object) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)  # type: ignore[arg-type]

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT Apache-2.0")

    def test_invalid_characters(self) -> None:
        self.assert_rejected("MIT & Apache-2.0")
        self.assert_rejected("MIT, Apache-2.0")
        self.assert_rejected("MIT/Apache-2.0")

    def test_dangling_operators(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("GPL-2.0-only WITH")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_misplaced_with(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")
        self.assert_rejected("MIT WITH (Classpath-exception-2.0)")
        self.assert_rejected("GPL-2.0-only WITH Classpath-exception-2.0 WITH X")

    def test_non_string(self) -> None:
        self.assert_rejected(None)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_precedence_changes_outcome(self) -> None:
        def accepted(license: License) -> bool:
            return license.identifier == "MIT"

        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND AGPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND AGPL-3.0-only", accepted))

    def test_with_exception_passed_to_predicate(self) -> None:
        def accepted(license: License) -> bool:
            return license.exception == "Classpath-exception-2.0"

        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", accepted))
        self.assertFalse(evaluate_expression("GPL-2.0-only", accepted))


class TestPolicyGate(unittest.TestCase):
    def test_allowed_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [component("a", "MIT"), component("b", "Apache-2.0 OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, Decision.ALLOW)
        self.assertEqual([c.decision for c in report.components], [Decision.ALLOW] * 2)
        self.assertEqual(report.components[1].licenses, ("Apache-2.0",))

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [component("ok", "MIT"), component("bad", "MIT AND AGPL-3.0-only")], POLICY
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, Decision.DENY)
        bad = report.components[1]
        self.assertEqual(bad.decision, Decision.DENY)
        self.assertEqual(bad.licenses, ("MIT", "AGPL-3.0-only"))
        self.assertEqual(bad.reasons, ("AGPL-3.0-only is on the denylist",))

    def test_copyleft_requires_review(self) -> None:
        result = decide("MIT AND MPL-2.0")
        self.assertEqual(result.decision, Decision.REVIEW)
        self.assertEqual(result.reasons, ("MPL-2.0 requires copyleft review",))
        report = evaluate_inventory([component("a", "LGPL-2.1-or-later")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.to_dict()["decision"], "review")

    def test_nested_precedence_in_policy(self) -> None:
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND SSPL-1.0").decision, Decision.ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND SSPL-1.0").decision, Decision.DENY)
        self.assertEqual(
            decide("(AGPL-3.0-only OR (MPL-2.0 AND MIT)) AND Apache-2.0").decision,
            Decision.REVIEW,
        )

    def test_with_exception_entry_is_more_specific(self) -> None:
        self.assertEqual(decide("GPL-2.0-only").decision, Decision.REVIEW)
        allowed = decide("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(allowed.decision, Decision.ALLOW)
        self.assertEqual(allowed.licenses, ("GPL-2.0-only WITH Classpath-exception-2.0",))

    def test_with_unknown_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Autoconf-exception-2.0").decision, Decision.REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0").decision, Decision.DENY)

    def test_identifiers_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit AND apache-2.0").decision, Decision.ALLOW)

    def test_unlisted_license_denied(self) -> None:
        result = decide("WTFPL")
        self.assertEqual(result.decision, Decision.DENY)
        self.assertEqual(result.reasons, ("WTFPL is not on the allowlist",))

    def test_malformed_expression_fails_closed(self) -> None:
        result = decide("MIT XOR Apache-2.0")
        self.assertEqual(result.decision, Decision.DENY)
        self.assertEqual(result.licenses, ())
        self.assertTrue(result.reasons[0].startswith("malformed expression:"))

    def test_missing_license_denied(self) -> None:
        for license in (None, "", 42):
            with self.subTest(license=license):
                result = decide(license)
                self.assertEqual(result.decision, Decision.DENY)
                self.assertEqual(result.reasons, ("no license declared",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_report_to_dict(self) -> None:
        report = evaluate_inventory([component("bad", "SSPL-1.0", "2.0")], POLICY)
        self.assertEqual(
            report.to_dict(),
            {
                "decision": "deny",
                "passed": False,
                "components": [
                    {
                        "name": "bad",
                        "version": "2.0",
                        "expression": "SSPL-1.0",
                        "decision": "deny",
                        "licenses": ["SSPL-1.0"],
                        "reasons": ["SSPL-1.0 is on the denylist"],
                    }
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
