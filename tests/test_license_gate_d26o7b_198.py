import unittest

from repo_ready.license_gate_d26o7b_198 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    LicensePolicy,
    LicenseRef,
    Or,
    SpdxSyntaxError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed={"MIT", "Apache-2.0", "BSD-3-Clause", "WTFPL"},
    denied={"AGPL-3.0-only", "GPL-2.0-only"},
    review={"LGPL-2.1-only", "MPL-2.0"},
)


def decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Or(
                (
                    LicenseRef("MIT"),
                    And((LicenseRef("Apache-2.0"), LicenseRef("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            And(
                (
                    Or((LicenseRef("MIT"), LicenseRef("Apache-2.0"))),
                    LicenseRef("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        node = parse_spdx("((MIT))")
        self.assertEqual(node, LicenseRef("MIT"))

    def test_with_exception_is_attached_to_license(self) -> None:
        node = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            Or((LicenseRef("GPL-2.0-only", "Classpath-exception-2.0"), LicenseRef("MIT"))),
        )

    def test_plus_suffix_and_case_insensitive_operators(self) -> None:
        node = parse_spdx("gpl-2.0+ or mit")
        self.assertEqual(node, Or((LicenseRef("gpl-2.0+"), LicenseRef("mit"))))


class TestEvaluation(unittest.TestCase):
    def test_and_takes_worst_outcome(self) -> None:
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)
        self.assertEqual(decide("MIT AND GPL-2.0-only"), DENY)

    def test_or_takes_best_outcome(self) -> None:
        self.assertEqual(decide("MIT OR GPL-2.0-only"), ALLOW)
        self.assertEqual(decide("LGPL-2.1-only OR GPL-2.0-only"), REVIEW)

    def test_or_with_forbidden_and_unknown_is_denied(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR Unknown-License"), DENY)

    def test_nested_and_or_precedence_decision(self) -> None:
        # MIT OR (GPL AND MIT): the OR branch MIT is allowed, so allow
        self.assertEqual(decide("MIT OR GPL-2.0-only AND MIT"), ALLOW)
        # (MIT OR Apache) AND GPL -> AND takes worst -> deny
        self.assertEqual(decide("(MIT OR Apache-2.0) AND GPL-2.0-only"), DENY)
        # without parentheses the AND binds first: MIT OR (GPL AND Apache) -> allow
        self.assertEqual(decide("MIT OR GPL-2.0-only AND Apache-2.0"), ALLOW)

    def test_with_whole_expression_allowed_although_base_denied(self) -> None:
        policy = LicensePolicy(
            allowed={"GPL-2.0-only WITH Classpath-exception-2.0"},
            denied={"GPL-2.0-only"},
        )
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)
        self.assertEqual(decide("GPL-2.0-only", policy), DENY)
        self.assertEqual(decide("GPL-2.0-only WITH Other-exception", policy), DENY)

    def test_with_falls_back_to_base_license_when_whole_unlisted(self) -> None:
        self.assertEqual(decide("MIT WITH Some-exception"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH Some-exception"), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(allowed={"X-1.0"}, denied={"X-1.0"}, review={"X-1.0"})
        self.assertEqual(decide("X-1.0", policy), DENY)

    def test_review_list_yields_review(self) -> None:
        self.assertEqual(decide("MPL-2.0"), REVIEW)

    def test_unlisted_license_denied(self) -> None:
        self.assertEqual(decide("Totally-Made-Up"), DENY)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("gpl-2.0-ONLY"), DENY)

    def test_leaf_trace_records_each_license(self) -> None:
        result = evaluate_expression("MIT AND Totally-Made-Up", POLICY)
        self.assertEqual([leaf.text for leaf in result.leaves], ["MIT", "Totally-Made-Up"])
        self.assertEqual([leaf.decision for leaf in result.leaves], [ALLOW, DENY])


class TestInventoryPolicy(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        result = evaluate_inventory(
            [{"name": "a", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.count(ALLOW), 2)

    def test_review_component_fails_gate(self) -> None:
        result = evaluate_inventory([{"name": "lib", "license": "MPL-2.0"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].decision, REVIEW)
        self.assertIn("MPL-2.0", result.decisions[0].reason)

    def test_denied_component_fails_gate_with_reason(self) -> None:
        result = evaluate_inventory(
            [{"name": "ok", "license": "MIT"}, {"name": "bad", "version": "1.2", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(result.passed)
        bad = result.decisions[1]
        self.assertEqual((bad.name, bad.version, bad.decision), ("bad", "1.2", DENY))
        self.assertIn("AGPL-3.0-only", bad.reason)
        self.assertEqual(result.decisions[0].decision, ALLOW)

    def test_missing_license_denied_others_still_judged(self) -> None:
        result = evaluate_inventory(
            [{"name": "nolic"}, {"name": "ok", "license": "MIT"}, {"name": "blank", "license": "  "}],
            POLICY,
        )
        self.assertEqual([d.decision for d in result.decisions], [DENY, ALLOW, DENY])
        self.assertIn("missing", result.decisions[0].reason)
        self.assertFalse(result.passed)

    def test_malformed_license_denied_with_reason_and_parser_still_raises(self) -> None:
        result = evaluate_inventory(
            [{"name": "broken", "license": "MIT AND"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(result.decisions[0].decision, DENY)
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].decision, ALLOW)
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT AND")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("   ")

    def test_unbalanced_open_parenthesis_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(MIT OR Apache-2.0")

    def test_unbalanced_close_parenthesis_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT)")

    def test_dangling_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT OR")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("AND MIT")

    def test_unknown_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT XOR Apache-2.0")

    def test_unknown_symbol_operator_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT && Apache-2.0")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT | Apache-2.0")

    def test_with_without_exception_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH")
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("GPL-2.0-only WITH AND MIT")

    def test_with_on_parenthesised_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(MIT OR Apache-2.0) WITH Classpath-exception-2.0")

    def test_adjacent_identifiers_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT Apache-2.0")

    def test_empty_parentheses_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("()")

    def test_non_string_expression_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(None)  # type: ignore[arg-type]

    def test_excessive_nesting_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("(" * 200 + "MIT" + ")" * 200)


if __name__ == "__main__":
    unittest.main()
