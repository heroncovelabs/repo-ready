import unittest

from repo_ready.license_gate_d26o8a_073 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "LGPL-2.1-or-later", "MPL-2.0"],
)


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-custom"),
            And((License("GPL-2.0+"), License("LicenseRef-custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, text: str) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(text)

    def test_empty(self) -> None:
        self.assert_rejected("")
        self.assert_rejected("   ")

    def test_unbalanced_parentheses(self) -> None:
        self.assert_rejected("(MIT OR Apache-2.0")
        self.assert_rejected("MIT OR Apache-2.0)")
        self.assert_rejected("()")

    def test_missing_operand(self) -> None:
        self.assert_rejected("MIT AND")
        self.assert_rejected("OR MIT")
        self.assert_rejected("MIT AND OR Apache-2.0")
        self.assert_rejected("GPL-2.0-only WITH")

    def test_unknown_operators(self) -> None:
        self.assert_rejected("MIT XOR Apache-2.0")
        self.assert_rejected("MIT and Apache-2.0")
        self.assert_rejected("MIT / Apache-2.0")
        self.assert_rejected("MIT & Apache-2.0")
        self.assert_rejected("MIT Apache-2.0")

    def test_with_requires_single_license(self) -> None:
        self.assert_rejected("(GPL-2.0-only OR MIT) WITH Classpath-exception-2.0")
        self.assert_rejected("GPL-2.0-only WITH (Classpath-exception-2.0)")

    def test_invalid_identifier(self) -> None:
        self.assert_rejected("MIT+foo")

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_evaluate_expression_fails_closed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT XOR Apache-2.0", POLICY)


class TestEvaluation(unittest.TestCase):
    def verdict(self, text: str) -> str:
        return evaluate_expression(text, POLICY).verdict

    def test_single_licenses(self) -> None:
        self.assertEqual(self.verdict("MIT"), ALLOW)
        self.assertEqual(self.verdict("mit"), ALLOW)
        self.assertEqual(self.verdict("MPL-2.0"), REVIEW)
        self.assertEqual(self.verdict("AGPL-3.0-only"), DENY)

    def test_unknown_license_is_denied(self) -> None:
        decision = evaluate_expression("WTFPL", POLICY)
        self.assertEqual(decision.verdict, DENY)
        self.assertEqual(decision.reasons, ("WTFPL: not on allowlist",))

    def test_or_picks_best_and_and_picks_worst(self) -> None:
        self.assertEqual(self.verdict("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.verdict("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(self.verdict("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence(self) -> None:
        # MIT OR (Apache-2.0 AND SSPL-1.0) -> MIT is enough.
        self.assertEqual(self.verdict("MIT OR Apache-2.0 AND SSPL-1.0"), ALLOW)
        # (MIT OR Apache-2.0) AND SSPL-1.0 -> SSPL is required.
        self.assertEqual(self.verdict("(MIT OR Apache-2.0) AND SSPL-1.0"), DENY)
        self.assertEqual(self.verdict("(AGPL-3.0-only OR (MPL-2.0 AND MIT)) AND Apache-2.0"), REVIEW)

    def test_with_exception_allowlisted(self) -> None:
        decision = evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)
        self.assertEqual(decision.verdict, ALLOW)
        self.assertEqual(decision.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allowlisted",))

    def test_with_unlisted_exception_falls_back_to_base_license(self) -> None:
        self.assertEqual(self.verdict("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)
        self.assertEqual(self.verdict("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_and_reasons_list_worst_operands(self) -> None:
        decision = evaluate_expression("MIT AND MPL-2.0 AND LGPL-2.1-or-later", POLICY)
        self.assertEqual(
            decision.reasons,
            ("MPL-2.0: copyleft, needs review", "LGPL-2.1-or-later: copyleft, needs review"),
        )


class TestInventoryGate(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.verdict for d in report.decisions], [ALLOW, ALLOW])

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)

    def test_review_blocks_gate(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "certifi", "license": "MPL-2.0"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual([d.name for d in report.with_verdict(REVIEW)], ["certifi"])

    def test_per_component_decisions_and_failure(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "db", "license": "SSPL-1.0"},
                {"name": "lib", "license": "MPL-2.0"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "bare"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        by_name = {d.name: d for d in report.decisions}
        self.assertEqual(by_name["ok"].verdict, ALLOW)
        self.assertEqual(by_name["db"].verdict, DENY)
        self.assertEqual(by_name["db"].reasons, ("SSPL-1.0: denylisted",))
        self.assertEqual(by_name["lib"].verdict, REVIEW)
        self.assertEqual(by_name["broken"].verdict, DENY)
        self.assertIn("malformed expression", by_name["broken"].reasons[0])
        self.assertEqual(by_name["bare"].verdict, DENY)
        self.assertEqual(by_name["bare"].reasons, ("missing license",))
        self.assertEqual([d.name for d in report.with_verdict(DENY)], ["db", "broken", "bare"])


if __name__ == "__main__":
    unittest.main()
