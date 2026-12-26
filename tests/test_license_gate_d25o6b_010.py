import unittest

from repo_ready.license_gate_d25o6b_010 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxError,
    SpdxSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "WTFPL", "Apache-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("WTFPL"))),
        )

    def test_nested_parentheses_group(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (WTFPL OR MPL-2.0)")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("WTFPL"), License("MPL-2.0")),
            ),
        )

    def test_with_exception_parses_on_license_id(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(License("GPL-2.0-only", exception="Classpath-exception-2.0"), License("MIT")),
        )

    def test_or_later_plus_suffix(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0", or_later=True))

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(
            parse_expression("MIT or Apache-2.0 and WTFPL"),
            parse_expression("MIT OR Apache-2.0 AND WTFPL"),
        )

    def test_with_exception_on_group_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("(MIT OR WTFPL) WITH Classpath-exception-2.0")

    def test_double_with_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 WITH GCC-exception-3.1")

    def test_syntax_errors(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR",
            "(MIT AND Apache-2.0",
            "MIT AND Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (GCC)",
            "MIT Apache-2.0",
            "MIT AND AND WTFPL",
            "MIT,Apache-2.0",
            "-MIT",
        ]
        for expr in bad:
            with self.subTest(expr=expr):
                with self.assertRaises(SpdxSyntaxError):
                    parse_expression(expr)

    def test_non_string_expression_is_syntax_error(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        for expr in ["MIT XOR Apache-2.0", "MIT & Apache-2.0", "(MIT NAND WTFPL)"]:
            with self.subTest(expr=expr):
                with self.assertRaises(UnknownOperatorError):
                    parse_expression(expr)

    def test_errors_are_spdx_errors(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, SpdxError))
        self.assertTrue(issubclass(SpdxSyntaxError, SpdxError))


class TestExpressionEvaluation(unittest.TestCase):
    def test_or_takes_best_and_takes_worst(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR GPL-2.0-only", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY).decision, DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).decision, ALLOW)

    def test_half_forbidden_half_unknown_or_is_not_a_pass(self) -> None:
        # AGPL is denied and UNKNOWN-1.0 is on no list (denied); OR of two denies is deny.
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR UNKNOWN-1.0", POLICY).decision, DENY
        )

    def test_or_with_allowed_half_passes_despite_forbidden_half(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, ALLOW
        )

    def test_nested_precedence_evaluates_correctly(self) -> None:
        # MIT OR (GPL AND MIT) == MIT OR deny == allow
        self.assertEqual(
            evaluate_expression("MIT OR GPL-2.0-only AND MIT", POLICY).decision, ALLOW
        )
        # (MIT OR GPL) AND GPL == allow AND deny == deny
        self.assertEqual(
            evaluate_expression("(MIT OR GPL-2.0-only) AND GPL-2.0-only", POLICY).decision,
            DENY,
        )

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("Totally-Made-Up-1.0", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.leaves[0].reason)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, DENY)

    def test_review_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy).decision, REVIEW)

    def test_with_exception_whole_listed_allows_though_base_denied(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision,
            ALLOW,
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy).decision, DENY)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy).decision,
            DENY,
        )

    def test_with_exception_falls_back_to_base_when_whole_unlisted(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0-only"})
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.leaves[0].license, "GPL-2.0-only")

    def test_with_exception_whole_entry_is_denied_when_listed_denied(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT WITH Foo-exception"})
        self.assertEqual(evaluate_expression("MIT WITH Foo-exception", policy).decision, DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-ONLY", POLICY).decision, DENY)
        policy = LicensePolicy(allowed={"gpl-2.0-only with classpath-exception-2.0"})
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy).decision,
            ALLOW,
        )

    def test_or_later_is_its_own_identifier(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0"})
        self.assertEqual(evaluate_expression("GPL-2.0", policy).decision, ALLOW)
        self.assertEqual(evaluate_expression("GPL-2.0+", policy).decision, DENY)

    def test_syntax_error_propagates_from_evaluate(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression("MIT AND", POLICY)
        with self.assertRaises(UnknownOperatorError):
            evaluate_expression("MIT XOR WTFPL", POLICY)


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, "pass")
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "bad", "version": "1.2", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "fail")
        self.assertEqual([c.name for c in report.denied], ["bad"])
        self.assertEqual(report.denied[0].version, "1.2")
        self.assertIn("AGPL-3.0-only is listed as deny", report.denied[0].reason)

    def test_review_component_is_not_a_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "review")
        self.assertEqual(report.review[0].decision, REVIEW)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}, {"name": "empty", "license": "  "}],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, ALLOW, DENY])
        self.assertEqual(report.components[0].reason, "missing license")

    def test_non_string_license_denied(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": ["MIT"]}, {"name": "y", "license": "MIT"}], POLICY)
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("malformed license", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_malformed_license_denied_with_reason_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "broken", "license": "MIT AND"},
             {"name": "unknown-op", "license": "MIT XOR WTFPL"},
             {"name": "ok", "license": "WTFPL"}],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, DENY, ALLOW])
        self.assertIn("malformed license", report.components[0].reason)
        self.assertIn("MIT AND", report.components[0].reason)

    def test_non_mapping_component_denied(self) -> None:
        report = evaluate_inventory(["not-a-dict", {"name": "ok", "license": "MIT"}], POLICY)
        self.assertEqual(report.components[0].decision, DENY)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_license_expression_key_is_accepted(self) -> None:
        report = evaluate_inventory([{"name": "a", "license_expression": "MIT"}], POLICY)
        self.assertTrue(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


class TestPolicyConstruction(unittest.TestCase):
    def test_string_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowed="MIT")  # type: ignore[arg-type]

    def test_non_string_entry_rejected(self) -> None:
        with self.assertRaises(TypeError):
            LicensePolicy(allowed={1})  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
