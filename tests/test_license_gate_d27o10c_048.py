import unittest

from repo_ready.license_gate_d27o10c_048 import (
    ALLOW,
    DENY,
    REVIEW,
    AndNode,
    LicensePolicy,
    LicenseTerm,
    OrNode,
    SpdxSyntaxError,
    check_inventory,
    evaluate_expression,
    parse_spdx,
)

POLICY = LicensePolicy(
    allowed=["MIT", "Apache-2.0", "WTFPL", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denied=["GPL-2.0-only", "AGPL-3.0-only"],
    review=["LGPL-2.1-only", "MPL-2.0"],
)


class TestParserPrecedence(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertIsInstance(node, OrNode)
        self.assertEqual(node.items[0], LicenseTerm("MIT"))
        self.assertIsInstance(node.items[1], AndNode)
        self.assertEqual(
            node.items[1].items,
            (LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause")),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertIsInstance(node, AndNode)
        self.assertIsInstance(node.items[0], OrNode)

    def test_nested_and_or_evaluation(self) -> None:
        # MIT AND (LGPL OR GPL-2.0-only): AND takes the worst -> review
        result = evaluate_expression("MIT AND (LGPL-2.1-only OR GPL-2.0-only)", POLICY)
        self.assertEqual(result.verdict, REVIEW)
        # MIT OR (GPL-2.0-only AND LGPL-2.1-only): OR takes the best -> allow
        result = evaluate_expression("MIT OR (GPL-2.0-only AND LGPL-2.1-only)", POLICY)
        self.assertEqual(result.verdict, ALLOW)

    def test_or_takes_best_of_parts(self) -> None:
        # One half forbidden, the other unknown: the unknown half is not
        # allowed either, but a known-allowed half still wins.
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR WTFPL", POLICY).verdict, ALLOW)
        self.assertEqual(evaluate_expression("AGPL-3.0-only OR UNKNOWN-1.0", POLICY).verdict, DENY)

    def test_and_takes_worst_of_parts(self) -> None:
        self.assertEqual(evaluate_expression("MIT AND GPL-2.0-only", POLICY).verdict, DENY)
        self.assertEqual(evaluate_expression("MIT AND LGPL-2.1-only", POLICY).verdict, REVIEW)
        self.assertEqual(evaluate_expression("MIT AND Apache-2.0", POLICY).verdict, ALLOW)


class TestWithExceptions(unittest.TestCase):
    def test_whole_with_expression_can_be_allowed_though_base_denied(self) -> None:
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY).verdict,
            ALLOW,
        )
        # The base license alone is still denied.
        self.assertEqual(evaluate_expression("GPL-2.0-only", POLICY).verdict, DENY)

    def test_base_license_decides_when_whole_not_listed(self) -> None:
        # GCC exception is not on any list, so GPL-2.0-only alone decides.
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY).verdict,
            DENY,
        )
        self.assertEqual(
            evaluate_expression("MIT WITH GCC-exception-3.1", POLICY).verdict,
            ALLOW,
        )

    def test_with_binds_tighter_than_and(self) -> None:
        node = parse_spdx("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertIsInstance(node, AndNode)
        self.assertEqual(
            node.items[1],
            LicenseTerm("GPL-2.0-only", exception="Classpath-exception-2.0"),
        )
        self.assertEqual(
            evaluate_expression("MIT AND GPL-2.0-only WITH Classpath-exception-2.0", POLICY).verdict,
            ALLOW,
        )


class TestPolicyDecisions(unittest.TestCase):
    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy(allowed=["MIT"], denied=["MIT"])
        self.assertEqual(evaluate_expression("MIT", policy).verdict, DENY)

    def test_unlisted_license_is_denied(self) -> None:
        self.assertEqual(evaluate_expression("Totally-Unknown-1.0", POLICY).verdict, DENY)

    def test_review_list_gives_review(self) -> None:
        self.assertEqual(evaluate_expression("MPL-2.0", POLICY).verdict, REVIEW)

    def test_ids_match_case_insensitively(self) -> None:
        self.assertEqual(evaluate_expression("mit", POLICY).verdict, ALLOW)
        self.assertEqual(evaluate_expression("gpl-2.0-ONLY", POLICY).verdict, DENY)
        self.assertEqual(
            evaluate_expression("gpl-2.0-only WITH classpath-EXCEPTION-2.0", POLICY).verdict,
            ALLOW,
        )

    def test_inventory_pass_when_all_allowed(self) -> None:
        result = check_inventory(
            [{"name": "a", "version": "1", "license": "MIT"},
             {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"}],
            POLICY,
        )
        self.assertTrue(result.passed)
        self.assertEqual([d.verdict for d in result.decisions], [ALLOW, ALLOW])

    def test_inventory_fail_with_per_component_decisions(self) -> None:
        result = check_inventory(
            [{"name": "ok", "license": "MIT"},
             {"name": "copy", "license": "MPL-2.0"},
             {"name": "bad", "license": "AGPL-3.0-only"}],
            POLICY,
        )
        self.assertFalse(result.passed)
        verdicts = {d.name: d.verdict for d in result.decisions}
        self.assertEqual(verdicts, {"ok": ALLOW, "copy": REVIEW, "bad": DENY})
        self.assertEqual([d.name for d in result.denied], ["bad"])
        self.assertEqual([d.name for d in result.needs_review], ["copy"])
        self.assertTrue(all(d.reason for d in result.decisions))

    def test_missing_license_denied_others_still_judged(self) -> None:
        result = check_inventory(
            [{"name": "nolic"}, {"name": "blank", "license": "  "},
             {"name": "good", "license": "MIT"}],
            POLICY,
        )
        verdicts = {d.name: d.verdict for d in result.decisions}
        self.assertEqual(verdicts, {"nolic": DENY, "blank": DENY, "good": ALLOW})
        self.assertIn("missing", result.decisions[0].reason)

    def test_malformed_license_denied_others_still_judged(self) -> None:
        result = check_inventory(
            [{"name": "broken", "license": "MIT AND (Apache-2.0"},
             {"name": "good", "license": "MIT"}],
            POLICY,
        )
        self.assertEqual(result.decisions[0].verdict, DENY)
        self.assertIn("malformed", result.decisions[0].reason)
        self.assertEqual(result.decisions[1].verdict, ALLOW)

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(check_inventory([], POLICY).passed)


class TestSyntaxErrors(unittest.TestCase):
    def assert_syntax_error(self, text: str) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(text)
        with self.assertRaises(SpdxSyntaxError):
            evaluate_expression(text, POLICY)

    def test_empty_expression(self) -> None:
        self.assert_syntax_error("")
        self.assert_syntax_error("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_syntax_error("(MIT OR Apache-2.0")
        self.assert_syntax_error("MIT OR Apache-2.0)")

    def test_dangling_operator(self) -> None:
        self.assert_syntax_error("MIT AND")
        self.assert_syntax_error("OR MIT")
        self.assert_syntax_error("MIT OR OR Apache-2.0")

    def test_unknown_word_operator_fails_closed(self) -> None:
        with self.assertRaisesRegex(SpdxSyntaxError, "unknown operator 'XOR'"):
            parse_spdx("MIT XOR Apache-2.0")

    def test_lowercase_operator_rejected(self) -> None:
        self.assert_syntax_error("MIT or Apache-2.0")

    def test_symbol_operators_rejected(self) -> None:
        with self.assertRaisesRegex(SpdxSyntaxError, "unknown operator"):
            parse_spdx("MIT & Apache-2.0")
        self.assert_syntax_error("MIT | Apache-2.0")

    def test_two_licenses_without_operator(self) -> None:
        self.assert_syntax_error("MIT Apache-2.0")

    def test_with_misuse(self) -> None:
        self.assert_syntax_error("MIT WITH")
        self.assert_syntax_error("(MIT) WITH Classpath-exception-2.0")
        self.assert_syntax_error("MIT WITH Foo WITH Bar")
        self.assert_syntax_error("MIT WITH AND")
        self.assert_syntax_error("MIT+ WITH Foo+")

    def test_excessive_nesting_rejected(self) -> None:
        self.assert_syntax_error("(" * 200 + "MIT" + ")" * 200)

    def test_non_string_expression(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(None)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
