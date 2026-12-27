import unittest

from repo_ready.license_gate_d27o9a_010 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    UnknownOperatorError,
    decide_expression,
    evaluate_components,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # A OR B AND C  ==  A OR (B AND C)
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_deeply_nested_precedence(self) -> None:
        node = parse_expression("A OR (B AND (C OR D AND E))")
        self.assertEqual(
            node.to_string(),
            "(A OR (B AND (C OR (D AND E))))",
        )

    def test_with_exception_binds_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(
                License("GPL-2.0-only", "Classpath-exception-2.0"),
                License("MIT"),
            ),
        )

    def test_with_exception_inside_and(self) -> None:
        node = parse_expression("(GPL-2.0-only WITH GCC-exception-3.1) AND MIT")
        self.assertEqual(
            node,
            And(License("GPL-2.0-only", "GCC-exception-3.1"), License("MIT")),
        )

    def test_lowercase_keywords_and_ids_parse(self) -> None:
        self.assertEqual(
            parse_expression("mit or apache-2.0"),
            Or(License("mit"), License("apache-2.0")),
        )

    def test_syntax_error_unbalanced_open_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0")

    def test_syntax_error_unbalanced_close_paren(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT OR Apache-2.0)")

    def test_syntax_error_dangling_operator(self) -> None:
        for expr in ("MIT AND", "OR MIT", "MIT OR", "MIT AND OR Apache-2.0"):
            with self.subTest(expr=expr):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expr)

    def test_syntax_error_empty_parentheses(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("()")

    def test_syntax_error_with_without_exception(self) -> None:
        for expr in ("MIT WITH", "MIT WITH AND MIT", "GPL-2.0-only WITH OR MIT"):
            with self.subTest(expr=expr):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expr)

    def test_syntax_error_with_on_parenthesised_group(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(MIT OR Apache-2.0) WITH Foo-exception")

    def test_syntax_error_two_licenses_without_operator(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression("MIT Apache-2.0")

    def test_syntax_error_empty_and_non_string(self) -> None:
        for value in ("", "   ", None, 42):
            with self.subTest(value=value):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(value)  # type: ignore[arg-type]

    def test_syntax_error_malformed_id(self) -> None:
        for expr in ("MIT+ +", "MIT,Apache-2.0", "M*T", "GPL-2.0 WITH Foo+"):
            with self.subTest(expr=expr):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(expr)

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        for expr in ("MIT XOR Apache-2.0", "NOT MIT", "MIT NAND BSD"):
            with self.subTest(expr=expr):
                with self.assertRaises(UnknownOperatorError):
                    parse_expression(expr)

    def test_unknown_operator_error_is_a_license_expression_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, LicenseExpressionError))


class TestDecisions(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        self.assertEqual(decide_expression("MIT", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("LGPL-2.1-only", POLICY)[0], REVIEW)
        self.assertEqual(decide_expression("AGPL-3.0-only", POLICY)[0], DENY)
        self.assertEqual(decide_expression("Unlisted-1.0", POLICY)[0], DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(decide_expression("mit", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("agpl-3.0-ONLY", POLICY)[0], DENY)
        lower_policy = LicensePolicy(allowed={"mit"})
        self.assertEqual(decide_expression("MIT", lower_policy)[0], ALLOW)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"}, copyleft_review={"X-1.0"})
        self.assertEqual(decide_expression("X-1.0", policy)[0], DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed={"X-1.0"}, copyleft_review={"X-1.0"})
        self.assertEqual(decide_expression("X-1.0", policy)[0], REVIEW)

    def test_or_takes_best_part(self) -> None:
        # Denied OR allowed -> allowed.
        self.assertEqual(decide_expression("GPL-2.0-only OR MIT", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("LGPL-2.1-only OR MIT", POLICY)[0], ALLOW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(decide_expression("MIT AND GPL-2.0-only", POLICY)[0], DENY)
        self.assertEqual(decide_expression("MIT AND LGPL-2.1-only", POLICY)[0], REVIEW)

    def test_or_with_denied_and_unknown_is_denied(self) -> None:
        # OR picks the best half: allowed WTFPL rescues denied AGPL.
        self.assertEqual(decide_expression("AGPL-3.0-only OR WTFPL", POLICY)[0], ALLOW)
        # Denied half plus unlisted half must not pass: both are unacceptable.
        self.assertEqual(decide_expression("AGPL-3.0-only OR Unknown-1.0", POLICY)[0], DENY)

    def test_nested_precedence_decisions(self) -> None:
        # MIT OR (AGPL AND MIT) -> MIT OR deny -> allow
        self.assertEqual(decide_expression("MIT OR AGPL-3.0-only AND MIT", POLICY)[0], ALLOW)
        # (MIT OR AGPL) AND MIT -> allow AND allow -> allow
        self.assertEqual(decide_expression("(MIT OR AGPL-3.0-only) AND MIT", POLICY)[0], ALLOW)
        # (AGPL OR MIT) AND LGPL -> allow AND review -> review
        self.assertEqual(
            decide_expression("(AGPL-3.0-only OR MIT) AND LGPL-2.1-only", POLICY)[0], REVIEW
        )

    def test_with_exception_whole_term_overrides_base(self) -> None:
        policy = LicensePolicy(
            denied={"GPL-2.0-only"},
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
        )
        self.assertEqual(
            decide_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0],
            ALLOW,
        )
        self.assertEqual(decide_expression("GPL-2.0-only", policy)[0], DENY)
        # A different exception is not named, so the base license decides.
        self.assertEqual(
            decide_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)[0], DENY
        )

    def test_with_exception_falls_back_to_license_alone(self) -> None:
        self.assertEqual(
            decide_expression("MIT WITH Some-exception", POLICY)[0], ALLOW
        )

    def test_with_exception_whole_term_matches_case_insensitively(self) -> None:
        policy = LicensePolicy(
            denied={"GPL-2.0-only"},
            allowed={"gpl-2.0-only with classpath-exception-2.0"},
        )
        self.assertEqual(
            decide_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0],
            ALLOW,
        )

    def test_reason_names_deciding_list(self) -> None:
        _, reason = decide_expression("AGPL-3.0-only", POLICY)
        self.assertIn("AGPL-3.0-only", reason)
        self.assertIn("denied", reason)

    def test_decide_raises_on_syntax_error(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            decide_expression("MIT AND", POLICY)


class TestPolicyGate(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_components(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "2", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failing, ())
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_failing_inventory_reports_each_component(self) -> None:
        report = evaluate_components(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "review", "license": "MPL-2.0"},
                {"name": "bad", "license": "AGPL-3.0-only"},
                {"name": "unknown", "license": "Foo-1.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].decision, ALLOW)
        self.assertTrue(by_name["ok"].passed)
        self.assertEqual(by_name["review"].decision, REVIEW)
        self.assertEqual(by_name["bad"].decision, DENY)
        self.assertEqual(by_name["unknown"].decision, DENY)
        self.assertEqual([d.name for d in report.failing], ["review", "bad", "unknown"])

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_components(
            [
                {"name": "nolicense"},
                {"name": "blank", "license": "  "},
                {"name": "none", "license": None},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        for name in ("nolicense", "blank", "none"):
            self.assertEqual(by_name[name].decision, DENY)
            self.assertIn("missing", by_name[name].reason)
        self.assertEqual(by_name["good"].decision, ALLOW)

    def test_malformed_license_denied_others_still_judged(self) -> None:
        report = evaluate_components(
            [
                {"name": "broken", "license": "MIT AND"},
                {"name": "typo", "license": "MIT XOR Apache-2.0"},
                {"name": "nonstr", "license": ["MIT"]},
                {"name": "good", "license": "Apache-2.0"},
            ],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["broken"].decision, DENY)
        self.assertIn("malformed", by_name["broken"].reason)
        self.assertEqual(by_name["typo"].decision, DENY)
        self.assertIn("XOR", by_name["typo"].reason)
        self.assertEqual(by_name["nonstr"].decision, DENY)
        self.assertEqual(by_name["good"].decision, ALLOW)
        self.assertFalse(report.passed)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_components([], POLICY).passed)

    def test_version_is_kept_as_string(self) -> None:
        report = evaluate_components([{"name": "a", "version": 2, "license": "MIT"}], POLICY)
        self.assertEqual(report.decisions[0].version, "2")


if __name__ == "__main__":
    unittest.main()
