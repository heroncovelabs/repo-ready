import unittest

from repo_ready.license_gate_d25o6a_158 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    With,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "WTFPL", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_expression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            And(Or(License("MIT"), License("Apache-2.0")), License("BSD-3-Clause")),
        )

    def test_nested_and_inside_or_inside_and(self) -> None:
        tree = parse_expression("A AND (B OR (C AND D)) AND E")
        expected = And(
            And(License("A"), Or(License("B"), And(License("C"), License("D")))),
            License("E"),
        )
        self.assertEqual(tree, expected)

    def test_with_binds_to_single_license_only(self) -> None:
        tree = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            Or(With("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # AND binds tighter: MIT OR (Apache AND GPL) -> MIT is allowed, so allow.
        self.assertEqual(
            evaluate_expression("MIT OR Apache-2.0 AND GPL-2.0-only", POLICY).decision,
            ALLOW,
        )
        # (MIT OR Apache) AND GPL -> GPL denied drags the whole down.
        self.assertEqual(
            evaluate_expression("(MIT OR Apache-2.0) AND GPL-2.0-only", POLICY).decision,
            DENY,
        )


class TestWithExceptions(unittest.TestCase):
    def test_whole_entry_overrides_denied_base_license(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        result = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)
        self.assertEqual(result.decision, ALLOW)
        self.assertIn("whole expression", result.reason)

    def test_base_license_alone_still_denied_without_whole_entry(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(evaluate_expression("GPL-2.0-only", policy).decision, DENY)

    def test_unnamed_whole_falls_back_to_base_license(self) -> None:
        policy = LicensePolicy(allowed={"GPL-2.0-only"})
        result = evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)
        self.assertEqual(result.decision, ALLOW)

    def test_unknown_base_with_known_whole_is_judged_by_whole(self) -> None:
        policy = LicensePolicy(allowed={"Foo WITH Bar-exception"})
        self.assertEqual(
            evaluate_expression("Foo WITH Bar-exception", policy).decision, ALLOW
        )

    def test_with_in_policy_entry_is_normalised(self) -> None:
        policy = LicensePolicy(allowed={"gpl-2.0-only  with  classpath-exception-2.0"})
        self.assertEqual(
            evaluate_expression("GPL-2.0-ONLY WITH Classpath-exception-2.0", policy).decision,
            ALLOW,
        )


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        self.assertEqual(evaluate_expression("MIT", POLICY).decision, ALLOW)

    def test_denied_license_fails(self) -> None:
        self.assertEqual(evaluate_expression("AGPL-3.0-only", POLICY).decision, DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).decision, REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        result = evaluate_expression("Unknown-1.0", POLICY)
        self.assertEqual(result.decision, DENY)
        self.assertIn("not on any policy list", result.reason)

    def test_denylist_wins_over_allow_and_review(self) -> None:
        policy = LicensePolicy(allowed={"X"}, denied={"X"}, review={"X"})
        self.assertEqual(evaluate_expression("X", policy).decision, DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed={"X"}, review={"X"})
        self.assertEqual(evaluate_expression("X", policy).decision, REVIEW)

    def test_or_with_one_denied_and_one_unknown_is_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY).decision, DENY
        )

    def test_or_takes_best_part_mixed_denied_and_allowed(self) -> None:
        self.assertEqual(
            evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).decision, ALLOW
        )

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY).decision, DENY)

    def test_or_of_review_and_allow_is_allow(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0 OR MIT", POLICY).decision, ALLOW)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).decision, ALLOW)
        self.assertEqual(evaluate_expression("agpl-3.0-ONLY", POLICY).decision, DENY)

    def test_component_gate_pass_and_fail(self) -> None:
        passing = evaluate_components(
            [{"name": "a", "version": "1", "license": "MIT"}], POLICY
        )
        self.assertTrue(passing.passed)
        self.assertEqual(passing.failures, ())

        failing = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "c", "version": "3", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertFalse(failing.passed)
        self.assertEqual([d.name for d in failing.failures], ["b", "c"])
        self.assertEqual([d.decision for d in failing.decisions], [ALLOW, DENY, REVIEW])

    def test_component_missing_license_denied_others_judged(self) -> None:
        report = evaluate_components(
            [
                {"name": "nolic", "version": "1"},
                {"name": "ok", "version": "1", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("missing license", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, ALLOW)

    def test_component_with_non_string_license_denied(self) -> None:
        report = evaluate_components([{"name": "x", "license": ["MIT"]}], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("not a string", report.decisions[0].reason)


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty_expression(self) -> None:
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_unbalanced_open_parenthesis(self) -> None:
        self.assertSyntaxError("(MIT OR Apache-2.0")

    def test_unbalanced_close_parenthesis(self) -> None:
        self.assertSyntaxError("MIT OR Apache-2.0)")

    def test_empty_parentheses(self) -> None:
        self.assertSyntaxError("()")

    def test_dangling_operator(self) -> None:
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("OR MIT")
        self.assertSyntaxError("MIT OR OR Apache-2.0")

    def test_unknown_operator(self) -> None:
        self.assertSyntaxError("MIT XOR Apache-2.0")
        self.assertSyntaxError("MIT && Apache-2.0")
        self.assertSyntaxError("MIT | Apache-2.0")

    def test_missing_operator_between_ids(self) -> None:
        self.assertSyntaxError("MIT Apache-2.0")

    def test_with_without_exception(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND")

    def test_double_with(self) -> None:
        self.assertSyntaxError("GPL-2.0-only WITH A WITH B")

    def test_with_after_parenthesised_group(self) -> None:
        self.assertSyntaxError("(MIT) WITH Classpath-exception-2.0")

    def test_non_string_expression(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_evaluate_raises_on_syntax_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT AND (", POLICY)

    def test_gate_denies_malformed_and_still_judges_others(self) -> None:
        report = evaluate_components(
            [
                {"name": "bad", "license": "MIT XOR Apache-2.0"},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertEqual(report.decisions[0].decision, DENY)
        self.assertIn("malformed license", report.decisions[0].reason)
        self.assertEqual(report.decisions[1].decision, ALLOW)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
