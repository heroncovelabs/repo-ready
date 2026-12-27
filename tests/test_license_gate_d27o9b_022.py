import unittest

from repo_ready.license_gate_d27o9b_022 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicensePolicy,
    Or,
    SpdxSyntaxError,
    evaluate_component,
    evaluate_components,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_change_grouping(self) -> None:
        node = parse_spdx("(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), License("ISC")),
            ),
        )

    def test_with_exception_attaches_to_license(self) -> None:
        node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )
        self.assertEqual(node.left.key, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_operators_case_insensitive(self) -> None:
        self.assertEqual(parse_spdx("mit or isc").left, License("mit"))
        self.assertEqual(POLICY.decide("mit or isc"), POLICY.decide("MIT OR ISC"))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("   ")

    def test_unbalanced_parentheses_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(MIT OR ISC")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT OR ISC)")

    def test_dangling_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT AND")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("OR MIT")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT XOR ISC")

    def test_with_without_exception_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH AND")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT/ISC")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(None)  # type: ignore[arg-type]


class TestExpressionDecisions(unittest.TestCase):
    def test_or_takes_best_part(self) -> None:
        # AGPL is denied, WTFPL is on no list: OR must not pass on the unknown half
        self.assertEqual(POLICY.decide("AGPL-3.0-only OR WTFPL"), DENY)
        self.assertEqual(POLICY.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(POLICY.decide("LGPL-2.1-only OR GPL-2.0-only"), REVIEW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(POLICY.decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(POLICY.decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(POLICY.decide("MIT AND Apache-2.0"), ALLOW)

    def test_nested_precedence_in_policy(self) -> None:
        # MIT OR (AGPL AND MIT) -> OR(allow, deny) = allow
        self.assertEqual(POLICY.decide("MIT OR AGPL-3.0-only AND MIT"), ALLOW)
        # (MIT OR AGPL) AND MIT -> AND(allow, allow) = allow
        self.assertEqual(POLICY.decide("(MIT OR AGPL-3.0-only) AND MIT"), ALLOW)
        # (MIT OR AGPL) AND LGPL -> AND(allow, review) = review
        self.assertEqual(POLICY.decide("(MIT OR AGPL-3.0-only) AND LGPL-2.1-only"), REVIEW)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(policy.decide_key("MIT"), DENY)

    def test_unlisted_license_denied(self) -> None:
        self.assertEqual(POLICY.decide_key("WTFPL"), DENY)

    def test_case_insensitive_ids(self) -> None:
        self.assertEqual(POLICY.decide("mit or wtfpl"), ALLOW)
        self.assertEqual(POLICY.decide("agpl-3.0-ONLY"), DENY)

    def test_with_exception_allowed_while_base_denied(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(policy.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(policy.decide("GPL-2.0-only"), DENY)
        self.assertEqual(policy.decide("GPL-2.0-only WITH Other-exception"), DENY)

    def test_with_falls_back_to_license_alone(self) -> None:
        # No list names the whole expression: the base license alone decides.
        self.assertEqual(POLICY.decide("MPL-2.0 WITH Some-exception"), REVIEW)
        self.assertEqual(POLICY.decide("MIT WITH Some-exception"), ALLOW)


class TestPolicyPassFail(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_components(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.totals, {ALLOW: 2, REVIEW: 0, DENY: 0})

    def test_denied_component_fails_gate(self) -> None:
        report = evaluate_components(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, DENY])
        self.assertTrue(report.decisions[1].denied)

    def test_review_passes_by_default_but_fails_when_requested(self) -> None:
        components = [{"name": "a", "license": "MPL-2.0"}]
        self.assertTrue(evaluate_components(components, POLICY).passed)
        self.assertFalse(evaluate_components(components, POLICY, review_fails=True).passed)

    def test_missing_or_malformed_license_denied_others_still_judged(self) -> None:
        report = evaluate_components(
            [
                {"name": "nolic"},
                {"name": "empty", "license": "  "},
                {"name": "num", "license": 3},
                {"name": "bad", "license": "MIT AND"},
                {"name": "ok", "license": "MIT"},
            ],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["nolic"].decision, DENY)
        self.assertIn("missing", decisions["nolic"].reason)
        self.assertEqual(decisions["empty"].decision, DENY)
        self.assertIn("not a string", decisions["num"].reason)
        self.assertIn("malformed", decisions["bad"].reason)
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertFalse(report.passed)
        self.assertEqual(report.totals[DENY], 4)

    def test_component_decision_reason_and_report_dict(self) -> None:
        d = evaluate_component(POLICY, {"name": "x", "license": "MPL-2.0"})
        self.assertEqual(d.decision, REVIEW)
        self.assertIn("review", d.reason)
        report = evaluate_components([{"name": "x", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.to_dict()["components"][0]["decision"], REVIEW)


if __name__ == "__main__":
    unittest.main()
