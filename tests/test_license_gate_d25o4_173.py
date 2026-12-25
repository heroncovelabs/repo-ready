import unittest

from repo_ready.license_gate_d25o4_173 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicenseExpressionError,
    LicensePolicy,
    LicenseRef,
    OrNode,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def verdict(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy)[0]


class ParserTests(unittest.TestCase):
    def test_parses_simple_id(self) -> None:
        self.assertEqual(parse_spdx_expression("MIT"), LicenseRef("MIT"))

    def test_parses_with_exception(self) -> None:
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrNode(
                LicenseRef("MIT"),
                AndNode(LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause")),
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndNode(
                OrNode(LicenseRef("MIT"), LicenseRef("Apache-2.0")),
                LicenseRef("BSD-3-Clause"),
            ),
        )

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # AND binds tighter: MIT OR (GPL-2.0-only AND MIT) -> MIT OR deny -> allow
        self.assertEqual(verdict("MIT OR GPL-2.0-only AND MIT"), ALLOW)
        # (MIT OR GPL-2.0-only) AND MIT -> allow AND allow -> allow
        self.assertEqual(verdict("(MIT OR GPL-2.0-only) AND MIT"), ALLOW)
        # GPL-2.0-only AND (MIT OR MIT) -> deny AND allow -> deny
        self.assertEqual(verdict("GPL-2.0-only AND (MIT OR MIT)"), DENY)

    def test_with_exception_binds_before_and(self) -> None:
        node = parse_spdx_expression(
            "MIT AND GPL-2.0-only WITH Classpath-exception-2.0"
        )
        self.assertEqual(
            node,
            AndNode(
                LicenseRef("MIT"),
                LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
            ),
        )

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(
            parse_spdx_expression("mit or apache-2.0"),
            OrNode(LicenseRef("mit"), LicenseRef("apache-2.0")),
        )


class WithExceptionEvaluationTests(unittest.TestCase):
    def test_whole_with_term_allowed_although_base_denied(self) -> None:
        self.assertEqual(
            verdict("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW
        )

    def test_base_license_alone_denied_without_whole_term(self) -> None:
        self.assertEqual(verdict("GPL-2.0-only"), DENY)

    def test_unlisted_exception_falls_back_to_base_license(self) -> None:
        # Whole term is not listed, so the base GPL-2.0-only (denied) decides.
        self.assertEqual(verdict("GPL-2.0-only WITH GCC-exception-3.1"), DENY)

    def test_whole_term_lookup_is_case_insensitive(self) -> None:
        self.assertEqual(
            verdict("gpl-2.0-only with classpath-exception-2.0"), ALLOW
        )

    def test_whole_term_on_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only WITH Classpath-exception-2.0"},
        )
        self.assertEqual(verdict("GPL-2.0-only WITH Classpath-exception-2.0", policy), DENY)


class PolicyDecisionTests(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        self.assertEqual(verdict("MIT"), ALLOW)

    def test_denylisted_license_fails(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only"), DENY)

    def test_review_list_needs_review(self) -> None:
        self.assertEqual(verdict("LGPL-2.1-only"), REVIEW)

    def test_unknown_license_is_denied(self) -> None:
        self.assertEqual(verdict("WTFPL"), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"}, review={"MIT"})
        self.assertEqual(verdict("MIT", policy), DENY)

    def test_or_takes_best_part(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR MIT"), ALLOW)

    def test_or_with_denied_and_unknown_is_denied(self) -> None:
        # Regression: must not pass just because one half is unknown.
        self.assertEqual(verdict("AGPL-3.0-only OR WTFPL"), DENY)

    def test_or_prefers_review_over_deny(self) -> None:
        self.assertEqual(verdict("AGPL-3.0-only OR LGPL-2.1-only"), REVIEW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(verdict("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(verdict("MIT AND AGPL-3.0-only"), DENY)

    def test_notes_list_each_leaf_decision(self) -> None:
        verdict_value, notes = evaluate_expression("MIT OR WTFPL", POLICY)
        self.assertEqual(verdict_value, ALLOW)
        self.assertEqual(len(notes), 2)
        self.assertIn("WTFPL: deny", notes[1])

    def test_inventory_pass_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())

    def test_inventory_fail_reports_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "c", "version": "3", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.verdict for d in report.decisions], [ALLOW, DENY, REVIEW])
        self.assertEqual([d.name for d in report.denied], ["b"])
        self.assertEqual([d.name for d in report.needs_review], ["c"])

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "nolic", "version": "1", "license": None},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("missing", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].verdict, ALLOW)

    def test_malformed_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "version": "1", "license": "MIT AND (Apache-2.0"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].verdict, DENY)
        self.assertIn("malformed", report.decisions[0].reasons[0])
        self.assertEqual(report.decisions[1].verdict, ALLOW)
        self.assertFalse(report.passed)

    def test_non_mapping_component_denied(self) -> None:
        report = evaluate_inventory(["MIT"], POLICY)
        self.assertEqual(report.decisions[0].verdict, DENY)

    def test_policy_ids_are_case_insensitive(self) -> None:
        policy = LicensePolicy(allowed={"mit"}, denied={"agpl-3.0-only"})
        self.assertEqual(verdict("MIT", policy), ALLOW)
        self.assertEqual(verdict("AGPL-3.0-ONLY", policy), DENY)

    def test_policy_rejects_string_list(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy(allowed="MIT")  # type: ignore[arg-type]


class SyntaxErrorTests(unittest.TestCase):
    def assertSyntaxError(self, expression: object) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_spdx_expression(expression)

    def test_empty_expression_rejected(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_non_string_rejected(self) -> None:
        self.assertSyntaxError(None)
        self.assertSyntaxError(42)

    def test_missing_closing_parenthesis_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")

    def test_extra_closing_parenthesis_rejected(self) -> None:
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_dangling_operator_rejected(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")

    def test_two_ids_without_operator_rejected(self) -> None:
        self.assertSyntaxError("MIT Apache-2.0")

    def test_unknown_operator_rejected(self) -> None:
        self.assertSyntaxError("MIT XOR Apache-2.0")
        self.assertSyntaxError("MIT && Apache-2.0")
        self.assertSyntaxError("MIT || Apache-2.0")

    def test_with_without_exception_rejected(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")

    def test_with_after_parenthesised_group_rejected(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_double_with_rejected(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH A-exc WITH B-exc")

    def test_empty_parentheses_rejected(self) -> None:
        self.assertSyntaxError("()")

    def test_excessive_nesting_rejected(self) -> None:
        self.assertSyntaxError("(" * 200 + "MIT" + ")" * 200)

    def test_syntax_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


if __name__ == "__main__":
    unittest.main()
