import unittest

from repo_ready.license_gate_d27o10c_235 import (
    And,
    Component,
    Decision,
    License,
    LicensePolicy,
    Or,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"},
    denied={"GPL-2.0-only", "AGPL-3.0-only", "WTFPL"},
    review={"LGPL-2.1-only"},
)


class TestParser(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("(MIT OR ISC) AND (Apache-2.0 OR (BSD-3-Clause AND Zlib))")
        self.assertEqual(
            node,
            And(
                Or(License("MIT"), License("ISC")),
                Or(License("Apache-2.0"), And(License("BSD-3-Clause"), License("Zlib"))),
            ),
        )

    def test_with_attaches_exception_to_license(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_with_exception_inside_and(self) -> None:
        node = parse_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(
            node,
            And(License("MIT"), License("GPL-2.0-only", "Classpath-exception-2.0")),
        )

    def test_operators_are_case_insensitive(self) -> None:
        self.assertEqual(
            parse_expression("MIT or ISC And Zlib"),
            Or(License("MIT"), And(License("ISC"), License("Zlib"))),
        )

    def test_or_is_left_associative(self) -> None:
        self.assertEqual(
            parse_expression("A OR B OR C"),
            Or(Or(License("A"), License("B")), License("C")),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("   ")

    def test_dangling_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT AND")

    def test_unbalanced_open_paren_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("(MIT OR ISC")

    def test_unbalanced_close_paren_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT OR ISC)")

    def test_with_without_exception_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("GPL-2.0-only WITH")

    def test_two_ids_without_operator_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT ISC")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression("MIT & ISC")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(SPDXSyntaxError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_unknown_operator_raises_dedicated_error(self) -> None:
        with self.assertRaises(UnknownOperatorError):
            parse_expression("MIT XOR ISC")

    def test_unknown_operator_is_a_syntax_error(self) -> None:
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))


class TestEvaluation(unittest.TestCase):
    def test_or_takes_best_part(self) -> None:
        # AGPL-3.0-only is denied, WTFPL is denied, MIT is allowed
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR MIT", POLICY)[0], Decision.ALLOW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND AGPL-3.0-only", POLICY)[0], Decision.DENY)

    def test_or_of_denied_and_unknown_is_denied(self) -> None:
        # one half forbidden, other unknown: must not pass
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR Unknown-1.0", POLICY)[0], Decision.DENY)

    def test_review_between_allow_and_deny(self) -> None:
        self.assertEqual(evaluate_expression("MIT OR LGPL-2.1-only", POLICY)[0], Decision.ALLOW)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY)[0], Decision.REVIEW)
        self.assertEqual(evaluate_expression("LGPL-2.1-only AND WTFPL", POLICY)[0], Decision.DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"MIT"}, denied={"MIT"}, review={"MIT"})
        self.assertEqual(evaluate_expression("MIT", policy)[0], Decision.DENY)

    def test_unlisted_license_denied(self) -> None:
        decision, reason = evaluate_expression("Unknown-1.0", POLICY)
        self.assertEqual(decision, Decision.DENY)
        self.assertIn("no policy list", reason)

    def test_with_whole_allowed_although_base_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0],
            Decision.ALLOW,
        )

    def test_with_falls_back_to_base_license(self) -> None:
        # whole not listed: base GPL-2.0-only is denied
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Other-exception", POLICY)[0],
            Decision.DENY,
        )

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY)[0], Decision.ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-ONLY", POLICY)[0], Decision.DENY)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only with classpath-EXCEPTION-2.0", POLICY)[0],
            Decision.ALLOW,
        )


class TestPolicyGate(unittest.TestCase):
    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [Component("a", "MIT"), {"name": "b", "license": "Apache-2.0 OR MIT"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.denied, ())

    def test_inventory_fails_on_denied_component(self) -> None:
        report = evaluate_inventory([Component("a", "MIT"), Component("b", "WTFPL")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["b"])

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory([Component("c", "LGPL-2.1-only")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.review], ["c"])

    def test_per_component_decisions_are_reported(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "MIT"),
                Component("rev", "LGPL-2.1-only"),
                Component("bad", "WTFPL"),
            ],
            POLICY,
        )
        decisions = {d.name: d.decision for d in report.decisions}
        self.assertEqual(
            decisions,
            {"ok": Decision.ALLOW, "rev": Decision.REVIEW, "bad": Decision.DENY},
        )
        for d in report.decisions:
            self.assertTrue(d.reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [Component("nolic", None), Component("good", "MIT")],
            POLICY,
        )
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["nolic"].decision, Decision.DENY)
        self.assertIn("missing", by_name["nolic"].reason)
        self.assertEqual(by_name["good"].decision, Decision.ALLOW)

    def test_malformed_license_denied_with_reason_not_raised(self) -> None:
        decision = evaluate_component(Component("broken", "MIT AND (ISC"), POLICY)
        self.assertEqual(decision.decision, Decision.DENY)
        self.assertIn("malformed", decision.reason)

    def test_unknown_operator_denied_with_reason_not_raised(self) -> None:
        decision = evaluate_component({"name": "x", "license": "MIT XOR ISC"}, POLICY)
        self.assertEqual(decision.decision, Decision.DENY)
        self.assertIn("XOR", decision.reason)

    def test_malformed_component_does_not_stop_inventory(self) -> None:
        report = evaluate_inventory(
            [Component("broken", "MIT OR"), Component("good", "MIT")],
            POLICY,
        )
        self.assertEqual(len(report.decisions), 2)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[1].decision, Decision.ALLOW)

    def test_policy_normalizes_case(self) -> None:
        policy = LicensePolicy(allowed={"mit"})
        self.assertEqual(evaluate_component(Component("a", "MIT"), policy).decision, Decision.ALLOW)


if __name__ == "__main__":
    unittest.main()
