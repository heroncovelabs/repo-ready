from __future__ import annotations

import unittest

from repo_ready.license_gate_d25o6a_185 import (
    ALLOW,
    DENY,
    REVIEW,
    Compound,
    LicensePolicy,
    LicenseRef,
    SpdxError,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denied=frozenset({"AGPL-3.0-only", "GPL-2.0-only"}),
    review=frozenset({"LGPL-2.1-only", "MPL-2.0"}),
)


def decide(expr: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expr, policy)[0]


class ParserPrecedenceTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        ast = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(ast, Compound)
        self.assertEqual(ast.operator, "OR")
        self.assertEqual(ast.left, LicenseRef("MIT"))
        self.assertIsInstance(ast.right, Compound)
        self.assertEqual(ast.right.operator, "AND")

    def test_parentheses_override_precedence(self) -> None:
        ast = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(ast.operator, "AND")
        self.assertIsInstance(ast.left, Compound)
        self.assertEqual(ast.left.operator, "OR")

    def test_nested_and_or_precedence_evaluates(self) -> None:
        # MIT OR (AGPL AND MPL): AGPL denied -> AND is deny, OR takes MIT allow.
        self.assertEqual(decide("MIT OR (AGPL-3.0-only AND MPL-2.0)"), ALLOW)
        # (MIT AND AGPL) OR MPL: AND is deny, MPL review -> review.
        self.assertEqual(decide("(MIT AND AGPL-3.0-only) OR MPL-2.0"), REVIEW)
        # Without parentheses MIT AND AGPL OR MPL parses as (MIT AND AGPL) OR MPL.
        self.assertEqual(decide("MIT AND AGPL-3.0-only OR MPL-2.0"), REVIEW)

    def test_deeply_nested_parentheses(self) -> None:
        self.assertEqual(decide("((((MIT))))"), ALLOW)
        self.assertEqual(decide("(((MIT OR GPL-2.0-only) AND (Apache-2.0)))"), ALLOW)

    def test_with_binds_to_license_id_before_and(self) -> None:
        ast = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 AND MIT")
        self.assertEqual(ast.operator, "AND")
        self.assertEqual(ast.left, LicenseRef("GPL-2.0-only", False, "Classpath-exception-2.0"))

    def test_or_later_suffix_parsed(self) -> None:
        self.assertEqual(parse_spdx("GPL-2.0+"), LicenseRef("GPL-2.0", True, None))


class WithExceptionTests(unittest.TestCase):
    def test_whole_with_term_allowed_although_license_denied(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)
        # Without the exception the license alone is denied.
        self.assertEqual(decide("GPL-2.0-only", policy), DENY)

    def test_license_alone_decides_when_whole_not_named(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"GPL-2.0-only"}))
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)

    def test_unlisted_with_term_denied_when_license_unlisted(self) -> None:
        self.assertEqual(decide("Foo-1.0 WITH Bar-exception"), DENY)

    def test_whole_term_review_beats_denied_license(self) -> None:
        policy = LicensePolicy(
            review=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denied=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), REVIEW)

    def test_with_term_terms_are_reported(self) -> None:
        _, terms = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(terms[0].term, "GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(terms[0].decision, DENY)


class PolicyDecisionTests(unittest.TestCase):
    def test_allowlisted_license_passes(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)

    def test_denylisted_license_fails(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only"), DENY)

    def test_review_license_needs_review(self) -> None:
        self.assertEqual(decide("LGPL-2.1-only"), REVIEW)

    def test_unlisted_license_denied(self) -> None:
        self.assertEqual(decide("Totally-Unknown-1.0"), DENY)

    def test_denylist_wins_over_other_lists(self) -> None:
        policy = LicensePolicy(
            allowed=frozenset({"X-1.0"}),
            denied=frozenset({"X-1.0"}),
            review=frozenset({"X-1.0"}),
        )
        self.assertEqual(decide("X-1.0", policy), DENY)

    def test_review_wins_over_allow(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"X-1.0"}), review=frozenset({"X-1.0"}))
        self.assertEqual(decide("X-1.0", policy), REVIEW)

    def test_or_takes_best_part(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("AGPL-3.0-only OR LGPL-2.1-only"), REVIEW)

    def test_and_takes_worst_part(self) -> None:
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT AND LGPL-2.1-only"), REVIEW)

    def test_or_with_denied_and_unknown_is_not_allowed(self) -> None:
        # Regression: must not pass with one half forbidden and the other unknown.
        self.assertEqual(decide("AGPL-3.0-only OR WTFPL"), DENY)

    def test_identifiers_are_case_insensitive(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("agpl-3.0-ONLY"), DENY)
        policy = LicensePolicy(allowed=frozenset({"gpl-2.0-only with classpath-EXCEPTION-2.0"}))
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0", policy), ALLOW)

    def test_inventory_pass_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}, {"name": "b", "license": "Apache-2.0"}],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.failing, ())
        self.assertEqual([c.decision for c in report.components], [ALLOW, ALLOW])

    def test_inventory_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copy", "license": "LGPL-2.1-only"},
                {"name": "bad", "license": "AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {c.name: c.decision for c in report.components}
        self.assertEqual(decisions, {"ok": ALLOW, "copy": REVIEW, "bad": DENY})
        self.assertEqual([c.name for c in report.failing], ["copy", "bad"])
        self.assertIn("denylist", report.failing[1].reason)
        self.assertIn("copyleft review", report.failing[0].reason)

    def test_missing_license_denied_others_still_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "nolic"}, {"name": "blank", "license": "  "}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual([c.decision for c in report.components], [DENY, DENY, ALLOW])
        self.assertIn("missing", report.components[0].reason)

    def test_malformed_license_denied_with_reason_others_judged(self) -> None:
        report = evaluate_inventory(
            [{"name": "broken", "license": "MIT AND (Apache-2.0"}, {"name": "ok", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(report.components[0].decision, DENY)
        self.assertIn("malformed", report.components[0].reason)
        self.assertEqual(report.components[1].decision, ALLOW)

    def test_non_string_license_denied(self) -> None:
        c = evaluate_component({"name": "x", "license": 42}, POLICY)
        self.assertEqual(c.decision, DENY)

    def test_policy_lists_normalised_on_construction(self) -> None:
        policy = LicensePolicy(allowed=frozenset({"  mit  "}))
        self.assertEqual(decide("MIT", policy), ALLOW)


class SyntaxErrorTests(unittest.TestCase):
    def assertSpdxError(self, expr: str) -> None:
        with self.assertRaises(SpdxError):
            parse_spdx(expr)

    def test_unbalanced_open_paren(self) -> None:
        self.assertSpdxError("(MIT OR Apache-2.0")

    def test_unbalanced_close_paren(self) -> None:
        self.assertSpdxError("MIT OR Apache-2.0)")

    def test_empty_expression(self) -> None:
        self.assertSpdxError("")
        self.assertSpdxError("   ")

    def test_empty_parentheses(self) -> None:
        self.assertSpdxError("()")

    def test_dangling_operator(self) -> None:
        self.assertSpdxError("MIT AND")
        self.assertSpdxError("OR MIT")
        self.assertSpdxError("MIT OR")

    def test_double_operator(self) -> None:
        self.assertSpdxError("MIT AND OR Apache-2.0")

    def test_missing_operator_between_ids(self) -> None:
        self.assertSpdxError("MIT Apache-2.0")

    def test_with_without_exception(self) -> None:
        self.assertSpdxError("GPL-2.0-only WITH")
        self.assertSpdxError("GPL-2.0-only WITH AND MIT")

    def test_with_after_parenthesis_rejected(self) -> None:
        self.assertSpdxError("(MIT) WITH Classpath-exception-2.0")

    def test_double_with_rejected(self) -> None:
        self.assertSpdxError("GPL-2.0-only WITH A-exc WITH B-exc")

    def test_or_later_with_exception_rejected(self) -> None:
        self.assertSpdxError("GPL-2.0+ WITH Classpath-exception-2.0")

    def test_unknown_operator_is_dedicated_error(self) -> None:
        with self.assertRaisesRegex(SpdxError, "unknown operator 'XOR'"):
            parse_spdx("MIT XOR Apache-2.0")

    def test_unknown_symbol_operators_rejected(self) -> None:
        self.assertSpdxError("MIT & Apache-2.0")
        self.assertSpdxError("MIT | Apache-2.0")
        self.assertSpdxError("MIT, Apache-2.0")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(SpdxError):
            parse_spdx(None)  # type: ignore[arg-type]

    def test_spdx_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(SpdxError, ValueError))


if __name__ == "__main__":
    unittest.main()
