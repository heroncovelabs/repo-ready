import unittest

from repo_ready.license_gate_d27o9a_185 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpr,
    LicenseExpressionError,
    LicenseId,
    LicensePolicy,
    OrExpr,
    WithException,
    evaluate_component,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


class ParseTests(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            OrExpr(LicenseId("MIT"), AndExpr(LicenseId("Apache-2.0"), LicenseId("BSD-3-Clause"))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            OrExpr(AndExpr(LicenseId("MIT"), LicenseId("Apache-2.0")), LicenseId("BSD-3-Clause")),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AndExpr(
                OrExpr(LicenseId("MIT"), LicenseId("Apache-2.0")),
                OrExpr(LicenseId("BSD-3-Clause"), AndExpr(LicenseId("ISC"), LicenseId("Zlib"))),
            ),
        )

    def test_with_exception_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR GPL-2.0-or-later WITH Classpath-exception-2.0 AND ISC"),
            OrExpr(
                LicenseId("MIT"),
                AndExpr(WithException("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseId("ISC")),
            ),
        )

    def test_plus_and_license_refs(self) -> None:
        self.assertEqual(parse_expression("GPL-2.0+"), LicenseId("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            LicenseId("DocumentRef-spdx:LicenseRef-custom"),
        )


class SyntaxErrorTests(unittest.TestCase):
    def assert_rejected(self, text: object, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(text)  # type: ignore[arg-type]
        self.assertIn(fragment, str(ctx.exception))

    def test_malformed_expressions(self) -> None:
        self.assert_rejected("", "empty")
        self.assert_rejected("   ", "empty")
        self.assert_rejected("MIT AND", "expected a license")
        self.assert_rejected("OR MIT", "expected license identifier")
        self.assert_rejected("(MIT OR Apache-2.0", "expected ')'")
        self.assert_rejected("MIT)", "unbalanced")
        self.assert_rejected("()", "expected license identifier")
        self.assert_rejected("MIT WITH", "exception identifier")
        self.assert_rejected("MIT WITH (Apache-2.0)", "expected exception identifier")
        self.assert_rejected("(MIT) WITH Classpath-exception-2.0", "unknown operator 'WITH'")
        self.assert_rejected("+MIT", "invalid license identifier")
        self.assert_rejected(None, "must be a string")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assert_rejected("MIT Apache-2.0", "unknown operator 'Apache-2.0'")
        self.assert_rejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")
        self.assert_rejected("MIT & Apache-2.0", "unexpected character '&'")
        self.assert_rejected("MIT, Apache-2.0", "unexpected character ','")

    def test_lowercase_operators_are_rejected(self) -> None:
        self.assert_rejected("MIT or Apache-2.0", "unknown operator 'or'")
        self.assert_rejected("and MIT", "must be upper-case 'AND'")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class EvaluateExpressionTests(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = {"MIT"}
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND GPL-3.0-only", accepted))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND GPL-3.0-only", accepted))

    def test_nested_groups(self) -> None:
        expression = "(MIT AND (ISC OR Zlib)) OR (GPL-3.0-only AND Apache-2.0)"
        self.assertTrue(evaluate_expression(expression, {"MIT", "Zlib"}))
        self.assertFalse(evaluate_expression(expression, {"MIT", "Apache-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"gpl-3.0-only", "apache-2.0"}))

    def test_with_exception(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(evaluate_expression(expression, {"GPL-2.0-only"}))
        self.assertFalse(evaluate_expression(expression, {"Classpath-exception-2.0"}))

    def test_accepts_parsed_tree(self) -> None:
        self.assertTrue(evaluate_expression(parse_expression("MIT"), ["MIT"]))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", {"MIT"})


class PolicyGateTests(unittest.TestCase):
    def test_allowlisted_inventory_passes(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause"},
                {"name": "dual", "license": "MIT OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual([d.decision for d in result.decisions], [ALLOW, ALLOW, ALLOW])
        self.assertEqual(result.decisions[2].reasons, ("MIT is on the allowlist",))

    def test_denylisted_component_fails(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "bad", "license": "MIT AND AGPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertFalse(result.passed)
        self.assertEqual(result.decision, DENY)
        bad = result.decisions[1]
        self.assertEqual((bad.name, bad.decision), ("bad", DENY))
        self.assertIn("AGPL-3.0-only is on the denylist", bad.reasons)

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), denylist=frozenset({"mit"}))
        self.assertEqual(evaluate_component("x", "MIT", policy).decision, DENY)

    def test_copyleft_requires_review(self) -> None:
        result = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-only AND MIT"}], POLICY)
        self.assertFalse(result.passed)
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.decisions[0].reasons, ("LGPL-2.1-only requires copyleft review", "MIT is on the allowlist"))

    def test_or_picks_most_lenient_and_and_strictest(self) -> None:
        self.assertEqual(evaluate_component("a", "MPL-2.0 OR SSPL-1.0", POLICY).decision, REVIEW)
        self.assertEqual(evaluate_component("b", "MPL-2.0 AND SSPL-1.0", POLICY).decision, DENY)
        self.assertEqual(
            evaluate_component("c", "(MPL-2.0 OR MIT) AND (SSPL-1.0 OR Apache-2.0)", POLICY).decision,
            ALLOW,
        )

    def test_with_exception_uses_combined_entry_then_base(self) -> None:
        combined = evaluate_component("jdk", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(combined.decision, ALLOW)
        fallback = evaluate_component("gcc", "GPL-2.0-only WITH GCC-exception-3.1", POLICY)
        self.assertEqual(fallback.decision, REVIEW)
        self.assertEqual(fallback.reasons, ("GPL-2.0-only requires copyleft review",))

    def test_unknown_license_fails_closed(self) -> None:
        decision = evaluate_component("mystery", "LicenseRef-internal", POLICY)
        self.assertEqual(decision.decision, DENY)
        self.assertEqual(decision.reasons, ("LicenseRef-internal is not covered by the policy",))

    def test_missing_or_malformed_expression_fails_closed(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "none"},
                {"name": "blank", "license": "  "},
                {"name": "bad-op", "license": "MIT XOR Apache-2.0"},
                {"name": "unbalanced", "license": "(MIT OR Apache-2.0"},
            ],
            POLICY,
        )
        self.assertEqual([d.decision for d in result.decisions], [DENY] * 4)
        self.assertEqual(result.decisions[0].reasons, ("no license expression declared",))
        self.assertTrue(result.decisions[2].reasons[0].startswith("invalid license expression: unknown operator"))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
