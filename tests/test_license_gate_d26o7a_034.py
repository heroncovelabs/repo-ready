import unittest

from repo_ready.license_gate_d26o7a_034 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SPDXExpressionError,
    With,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def ev(text: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(parse_spdx_expression(text), policy)


class ParserStructureTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx_expression("MIT OR Apache-2.0 AND WTFPL")
        self.assertEqual(
            node,
            Or((License("MIT"), And((License("Apache-2.0"), License("WTFPL"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx_expression("(MIT OR Apache-2.0) AND WTFPL")
        self.assertEqual(
            node,
            And((Or((License("MIT"), License("Apache-2.0"))), License("WTFPL"))),
        )

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # (AGPL denied AND MIT allowed) OR (MIT allowed AND LGPL review) -> worst
        # of ANDs: deny AND allow = deny; review AND allow = review; OR -> review.
        self.assertEqual(ev("(AGPL-3.0-only AND MIT) OR (MIT AND LGPL-2.1-only)"), REVIEW)
        # Without parentheses AND binds tighter: MIT OR (AGPL AND LGPL) -> allow.
        self.assertEqual(ev("MIT OR AGPL-3.0-only AND LGPL-2.1-only"), ALLOW)
        # Parenthesised: (MIT OR AGPL) AND LGPL -> review.
        self.assertEqual(ev("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), REVIEW)

    def test_or_of_denied_and_unknown_is_deny_and_or_of_denied_and_allowed_is_allow(self) -> None:
        # AGPL is denied, FOO is on no list; both are deny, so OR is deny.
        self.assertEqual(ev("AGPL-3.0-only OR FOO-1.0"), DENY)
        # AGPL denied OR WTFPL allowed: OR takes the best -> allow.
        self.assertEqual(ev("AGPL-3.0-only OR WTFPL"), ALLOW)


class WithExceptionTests(unittest.TestCase):
    def test_with_parses_into_with_node(self) -> None:
        self.assertEqual(
            parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0"),
            With("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_whole_with_term_on_allowlist_overrides_denied_license(self) -> None:
        # GPL-2.0-only alone is denied, but the whole term is allowed.
        self.assertEqual(ev("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(ev("GPL-2.0-only"), DENY)

    def test_with_term_not_listed_falls_back_to_license_alone(self) -> None:
        self.assertEqual(ev("GPL-2.0-only WITH Some-exception"), DENY)
        self.assertEqual(ev("MIT WITH Some-exception"), ALLOW)

    def test_with_requires_simple_license_and_exception_id(self) -> None:
        for bad in ("(MIT OR Apache-2.0) WITH Foo", "MIT WITH", "MIT WITH AND"):
            with self.subTest(expression=bad):
                with self.assertRaises(SPDXExpressionError):
                    parse_spdx_expression(bad)


class PolicyDecisionTests(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        self.assertEqual(ev("mit"), ALLOW)

    def test_denylisted_license_fails(self) -> None:
        self.assertEqual(ev("AGPL-3.0-only"), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(ev("MPL-2.0"), REVIEW)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(ev("BSL-1.0"), DENY)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"MIT"}), denied=frozenset({"MIT"}))
        self.assertEqual(ev("MIT", policy), DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(ev("apache-2.0"), ALLOW)
        self.assertEqual(ev("agpl-3.0-ONLY"), DENY)
        self.assertEqual(ev("gpl-2.0-only with classpath-EXCEPTION-2.0"), ALLOW)

    def test_inventory_judges_each_component_and_reports_pass_fail(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "license": "MPL-2.0"},
                {"name": "c", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, REVIEW, DENY])
        self.assertEqual(report.decisions[0].version, "1")
        self.assertTrue(report.decisions[0].reason)

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MIT OR GPL-2.0-only"}], POLICY)
        self.assertTrue(report.passed)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "no-license"},
                {"name": "blank", "license": "   "},
                {"name": "num", "license": 42},
                {"name": "bad", "license": "MIT AND"},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        for name in ("no-license", "blank", "num", "bad"):
            self.assertEqual(decisions[name].decision, DENY, name)
            self.assertTrue(decisions[name].reason)
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertFalse(report.passed)

    def test_component_with_or_containing_denied_and_allowed(self) -> None:
        decision = evaluate_component({"name": "x", "license": "AGPL-3.0-only OR WTFPL"}, POLICY)
        self.assertEqual(decision.decision, ALLOW)


class SyntaxErrorTests(unittest.TestCase):
    def test_malformed_expressions_raise_dedicated_error(self) -> None:
        bad = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "MIT OR OR Apache-2.0",
            "(MIT AND Apache-2.0",
            "MIT AND Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT & Apache-2.0",
            "MIT || Apache-2.0",
            "MIT WITH WITH X",
        ]
        for text in bad:
            with self.subTest(expression=text):
                with self.assertRaises(SPDXExpressionError):
                    parse_spdx_expression(text)

    def test_non_string_expression_raises_dedicated_error(self) -> None:
        with self.assertRaises(SPDXExpressionError):
            parse_spdx_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))

    def test_unknown_operator_in_component_is_denied_not_raised(self) -> None:
        decision = evaluate_component({"name": "x", "license": "MIT XOR GPL"}, POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertIn("malformed", decision.reason)


if __name__ == "__main__":
    unittest.main()
