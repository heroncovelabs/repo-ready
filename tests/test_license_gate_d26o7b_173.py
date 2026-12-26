import unittest

from repo_ready.license_gate_d26o7b_173 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    Component,
    LicensePolicy,
    LicenseRef,
    OrNode,
    SpdxSyntaxError,
    UnknownOperatorError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"AGPL-3.0-only", "GPL-2.0-only", "MIT-DENIED"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def decide(expr, policy=POLICY):
    return evaluate_expression(expr, policy)[0]


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self):
        node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.left, LicenseRef("MIT"))
        self.assertIsInstance(node.right, AndNode)

    def test_parentheses_override_precedence(self):
        node = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.left, OrNode)

    def test_nested_parentheses(self):
        node = parse_spdx("((MIT AND (Apache-2.0 OR BSD-3-Clause)) OR ISC)")
        self.assertIsInstance(node, OrNode)
        self.assertIsInstance(node.left, AndNode)
        self.assertIsInstance(node.left.right, OrNode)

    def test_with_binds_tighter_than_and(self):
        node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertIsInstance(node, AndNode)
        self.assertEqual(node.left, LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_exception_attached_to_license(self):
        self.assertEqual(
            parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0"),
            LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"),
        )

    def test_plus_suffix_and_licenseref_accepted(self):
        self.assertEqual(parse_spdx("GPL-2.0+"), LicenseRef("GPL-2.0+"))
        self.assertEqual(parse_spdx("LicenseRef-Acme"), LicenseRef("LicenseRef-Acme"))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("   ")

    def test_dangling_operator(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT AND")

    def test_leading_operator(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("OR MIT")

    def test_unbalanced_open_paren(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT OR Apache-2.0)")

    def test_two_ids_without_operator(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT Apache-2.0")

    def test_with_without_exception_id(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH")

    def test_with_after_parenthesised_group(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_double_with(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH A-exc WITH B-exc")

    def test_illegal_character(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT && Apache-2.0")

    def test_unknown_operator_xor_is_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_spdx("MIT XOR Apache-2.0")

    def test_lowercase_operator_is_dedicated_error(self):
        with self.assertRaises(UnknownOperatorError):
            parse_spdx("MIT or Apache-2.0")

    def test_unknown_operator_is_a_syntax_error(self):
        self.assertTrue(issubclass(UnknownOperatorError, SpdxSyntaxError))

    def test_non_string_expression(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_and_takes_worst_part(self):
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_or_takes_best_part(self):
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), ALLOW)
        self.assertEqual(decide("LGPL-2.1-only OR MPL-2.0"), REVIEW)

    def test_or_of_denied_and_unknown_is_denied(self):
        self.assertEqual(decide("AGPL-3.0-only OR Unknown-License"), DENY)

    def test_nested_precedence_decision(self):
        # MIT AND (AGPL OR WTFPL) -> allow AND (deny OR allow)=allow ; with unknown inside AND -> deny
        self.assertEqual(decide("MIT AND (AGPL-3.0-only OR WTFPL)"), ALLOW)
        self.assertEqual(decide("MIT OR AGPL-3.0-only AND Unknown-License"), ALLOW)
        self.assertEqual(decide("(MIT OR AGPL-3.0-only) AND Unknown-License"), DENY)

    def test_with_whole_key_overrides_denied_id(self):
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only"), DENY)

    def test_with_falls_back_to_license_alone(self):
        self.assertEqual(decide("MIT WITH Some-exception"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH Other-exception"), DENY)

    def test_denied_id_beats_allowed_whole_key_only_when_whole_unlisted(self):
        policy = LicensePolicy(allowed={"X WITH E"}, denied={"X"})
        self.assertEqual(decide("X WITH E", policy), ALLOW)
        self.assertEqual(decide("X", policy), DENY)

    def test_deny_wins_over_allow_when_both_lists_name_license(self):
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"})
        self.assertEqual(decide("MIT", policy), DENY)

    def test_review_wins_over_allow(self):
        policy = LicensePolicy(allowed={"MIT"}, review={"MIT"})
        self.assertEqual(decide("MIT", policy), REVIEW)

    def test_license_on_no_list_is_denied(self):
        self.assertEqual(decide("Totally-Made-Up-1.0"), DENY)

    def test_ids_match_case_insensitively(self):
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-only OR wtfpl"), ALLOW)
        self.assertEqual(decide("gpl-2.0-only WITH CLASSPATH-EXCEPTION-2.0"), ALLOW)

    def test_reasons_are_reported(self):
        _, trail = evaluate_expression("MIT OR Nope-1.0", POLICY)
        self.assertTrue(any("no policy list" in r for r in trail))


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self):
        report = evaluate_inventory(
            [Component("a", "MIT"), Component("b", "Apache-2.0 OR GPL-2.0-only")], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])

    def test_denied_component_fails_gate(self):
        report = evaluate_inventory([Component("a", "MIT"), Component("bad", "AGPL-3.0-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["bad"])

    def test_review_component_fails_gate(self):
        report = evaluate_inventory([Component("lib", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)
        self.assertIn("review", report.decisions[0].reason)

    def test_missing_license_denied_others_still_judged(self):
        report = evaluate_inventory(
            [Component("nolic", None), Component("ok", "MIT"), Component("bad", "AGPL-3.0-only")],
            POLICY,
        )
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["nolic"].decision, DENY)
        self.assertIn("missing", decisions["nolic"].reason)
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["bad"].decision, DENY)

    def test_blank_license_denied(self):
        report = evaluate_inventory([Component("blank", "   ")], POLICY)
        self.assertEqual(report.decisions[0].decision, DENY)

    def test_malformed_license_denied_with_reason_others_judged(self):
        report = evaluate_inventory(
            [Component("broken", "MIT AND (Apache-2.0"), Component("ok", "MIT")], POLICY
        )
        broken, ok = report.decisions
        self.assertEqual(broken.decision, DENY)
        self.assertIn("malformed", broken.reason)
        self.assertEqual(ok.decision, ALLOW)

    def test_unknown_operator_component_denied_not_raised(self):
        report = evaluate_inventory([Component("x", "MIT XOR ISC"), Component("y", "MIT")], POLICY)
        self.assertEqual([d.decision for d in report.decisions], [DENY, ALLOW])

    def test_mapping_records_accepted(self):
        report = evaluate_inventory([{"name": "m", "license": "MIT", "version": "1"}], POLICY)
        self.assertTrue(report.passed)

    def test_empty_inventory_passes(self):
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_policy_rejects_blank_ids(self):
        with self.assertRaises(ValueError):
            LicensePolicy(allowed={"  "})


if __name__ == "__main__":
    unittest.main()
