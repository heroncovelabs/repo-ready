import unittest

from repo_ready.license_gate_d26o7a_173 import (
    AndNode,
    Decision,
    LicensePolicy,
    OrNode,
    SPDXSyntaxError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy.build(
    allowed=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["AGPL-3.0-only", "GPL-2.0-only", "WTFPL-DENY"],
    copyleft_review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.left.text, "MIT")
        self.assertIsInstance(node.right, AndNode)

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.left, OrNode)

    def test_with_binds_to_single_license(self) -> None:
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.left.exception, "Classpath-exception-2.0")
        self.assertEqual(node.left.license_id, "GPL-2.0-only")

    def test_or_later_suffix(self) -> None:
        node = parse_spdx_expression("GPL-2.0+")
        self.assertTrue(node.or_later)

    def test_keywords_case_insensitive(self) -> None:
        node = parse_spdx_expression("mit or apache-2.0")
        self.assertIsInstance(node, OrNode)


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("   ")

    def test_dangling_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT AND")

    def test_unbalanced_parenthesis_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("(MIT OR Apache-2.0")
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT OR Apache-2.0)")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT XOR Apache-2.0")
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT && Apache-2.0")

    def test_missing_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("MIT Apache-2.0")

    def test_with_without_exception_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression("GPL-2.0-only WITH")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SPDXSyntaxError, ValueError))


class TestEvaluation(unittest.TestCase):
    def test_nested_and_or_precedence_evaluation(self) -> None:
        # AND binds tighter: DENY OR (ALLOW AND ALLOW) -> ALLOW
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT AND Apache-2.0", POLICY), Decision.ALLOW)
        # (DENY OR ALLOW) AND ALLOW -> ALLOW ; (DENY OR ALLOW) AND DENY -> DENY
        self.assertEqual(evaluate_expression("(AGPL-3.0-only OR MIT) AND Apache-2.0", POLICY), Decision.ALLOW)
        self.assertEqual(evaluate_expression("(AGPL-3.0-only OR MIT) AND AGPL-3.0-only", POLICY), Decision.DENY)

    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL-DENY", POLICY), Decision.DENY)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MPL-2.0", POLICY), Decision.REVIEW)
        self.assertEqual(evaluate_expression("MPL-2.0 AND MIT", POLICY), Decision.REVIEW)
        self.assertEqual(evaluate_expression("MPL-2.0 AND AGPL-3.0-only", POLICY), Decision.DENY)

    def test_unknown_license_half_of_or_does_not_pass(self) -> None:
        # Denied half plus unknown half must not be allowed.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR UNKNOWN-1.0", POLICY), Decision.DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.build(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy), Decision.DENY)

    def test_with_exception_allowed_as_whole_despite_denied_base(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY),
            Decision.ALLOW,
        )

    def test_with_exception_falls_back_to_base_license(self) -> None:
        # Whole is not named, so the base license alone decides (denied here).
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY),
            Decision.DENY,
        )
        self.assertEqual(
            evaluate_expression("MIT WITH Other-exception", POLICY),
            Decision.ALLOW,
        )

    def test_whole_with_entry_denied_overrides_allowed_base(self) -> None:
        policy = LicensePolicy.build(
            allowed=["GPL-2.0-only", "GPL-2.0-only WITH Bad-exception"],
            denied=["GPL-2.0-only WITH Bad-exception"],
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only WITH Bad-exception", policy), Decision.DENY)
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy), Decision.ALLOW)

    def test_or_later_is_distinct_from_base(self) -> None:
        # "MIT+" is not named, so it is unknown and denied.
        self.assertEqual(evaluate_expression("MIT+", POLICY), Decision.DENY)

    def test_ids_case_insensitive(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY), Decision.ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-only with CLASSPATH-EXCEPTION-2.0", POLICY), Decision.ALLOW)
        policy = LicensePolicy.build(denied=["agpl-3.0-only"])
        self.assertEqual(evaluate_expression("AGPL-3.0-ONLY", policy), Decision.DENY)

    def test_evaluate_expression_raises_on_syntax_error(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            evaluate_expression("MIT OR", POLICY)


class TestPolicyGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())

    def test_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "review", "license": "MPL-2.0"},
                {"name": "deny", "license": "AGPL-3.0-only"},
                {"name": "unknown", "license": "Mystery-1.0"},
            ],
            POLICY,
        )
        by_name = {d.name: d.decision for d in report.decisions}
        self.assertEqual(by_name["ok"], Decision.ALLOW)
        self.assertEqual(by_name["review"], Decision.REVIEW)
        self.assertEqual(by_name["deny"], Decision.DENY)
        self.assertEqual(by_name["unknown"], Decision.DENY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.failures], ["review", "deny", "unknown"])

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "good", "license": "MIT"}, {"name": "empty", "license": "  "}],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["nolic"].decision, Decision.DENY)
        self.assertIn("missing", by_name["nolic"].reason)
        self.assertEqual(by_name["good"].decision, Decision.ALLOW)
        self.assertEqual(by_name["empty"].decision, Decision.DENY)

    def test_malformed_license_denied_with_reason_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "bad", "license": "MIT OR"}, {"name": "good", "license": "MIT"}],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["bad"].decision, Decision.DENY)
        self.assertIn("malformed", by_name["bad"].reason)
        self.assertEqual(by_name["good"].decision, Decision.ALLOW)
        self.assertFalse(report.passed)

    def test_non_string_license_denied(self) -> None:
        report = evaluate_inventory([{"name": "num", "license": 42}], POLICY)
        self.assertEqual(report.decisions[0].decision, Decision.DENY)

    def test_policy_build_normalizes_case_and_whitespace(self) -> None:
        policy = LicensePolicy.build(allowed=["  gpl-2.0-only   with  classpath-exception-2.0 "])
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy),
            Decision.ALLOW,
        )


if __name__ == "__main__":
    unittest.main()
