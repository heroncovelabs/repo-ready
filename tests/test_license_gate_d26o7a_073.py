import unittest

from repo_ready.license_gate_d26o7a_073 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    decide_expression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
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
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC))"),
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), License("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(node, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT"))))
        self.assertEqual(node.operands[0].term, "GPL-2.0-only WITH Classpath-exception-2.0")

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        for text in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT & Apache-2.0",
            "MIT, Apache-2.0",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ("MIT XOR Apache-2.0", "MIT and Apache-2.0", "MIT Apache-2.0"):
            with self.subTest(text=text), self.assertRaisesRegex(LicenseExpressionError, "unknown operator"):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(42)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class TestSatisfies(unittest.TestCase):
    def test_precedence_in_evaluation(self) -> None:
        # MIT OR (Apache-2.0 AND GPL-3.0-only): MIT alone suffices.
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-3.0-only", {"MIT"}))
        # (MIT OR Apache-2.0) AND GPL-3.0-only: GPL is required.
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", {"MIT"}))
        self.assertTrue(satisfies("(MIT OR Apache-2.0) AND GPL-3.0-only", {"Apache-2.0", "GPL-3.0-only"}))

    def test_case_insensitive_ids(self) -> None:
        self.assertTrue(satisfies("mit AND apache-2.0", {"MIT", "Apache-2.0"}))

    def test_with_exception_matches_term_or_id(self) -> None:
        expression = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(satisfies(expression, {"GPL-2.0-only WITH Classpath-exception-2.0"}))
        self.assertTrue(satisfies(expression, {"GPL-2.0-only"}))
        self.assertFalse(satisfies(expression, {"MIT"}))


class TestPolicyDecisions(unittest.TestCase):
    def test_leaf_decisions(self) -> None:
        self.assertEqual(decide_expression("MIT", POLICY), (ALLOW, ("MIT: allowlisted",)))
        self.assertEqual(decide_expression("MPL-2.0", POLICY), (REVIEW, ("MPL-2.0: copyleft requires review",)))
        self.assertEqual(decide_expression("AGPL-3.0-only", POLICY), (DENY, ("AGPL-3.0-only: denylisted",)))
        self.assertEqual(decide_expression("Unknown-1.0", POLICY), (DENY, ("Unknown-1.0: not allowlisted",)))

    def test_or_picks_least_restrictive(self) -> None:
        self.assertEqual(decide_expression("AGPL-3.0-only OR MIT", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("AGPL-3.0-only OR MPL-2.0", POLICY)[0], REVIEW)

    def test_and_picks_most_restrictive(self) -> None:
        decision, reasons = decide_expression("MIT AND MPL-2.0 AND LGPL-2.1-only", POLICY)
        self.assertEqual(decision, REVIEW)
        self.assertEqual(reasons, ("MPL-2.0: copyleft requires review", "LGPL-2.1-only: copyleft requires review"))

    def test_nested_precedence_decision(self) -> None:
        self.assertEqual(decide_expression("MIT OR SSPL-1.0 AND Apache-2.0", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("(MIT OR Apache-2.0) AND SSPL-1.0", POLICY)[0], DENY)

    def test_allowlisted_with_exception_overrides_copyleft_review(self) -> None:
        self.assertEqual(decide_expression("GPL-2.0-only WITH Classpath-exception-2.0", POLICY)[0], ALLOW)
        self.assertEqual(decide_expression("GPL-2.0-only WITH GCC-exception-3.1", POLICY)[0], REVIEW)

    def test_denylisted_license_denied_despite_exception(self) -> None:
        self.assertEqual(decide_expression("AGPL-3.0-only WITH Classpath-exception-2.0", POLICY)[0], DENY)


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "click", "version": "8.1.7", "license": "BSD-3-Clause OR MIT"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.denied, ())
        self.assertEqual(report.needs_review, ())

    def test_gate_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1.0", "license": "MIT"},
                {"name": "weak", "version": "2.0", "license": "MPL-2.0"},
                {"name": "strong", "version": "3.0", "license": "AGPL-3.0-only"},
                {"name": "broken", "version": "4.0", "license": "MIT XOR Apache-2.0"},
                {"name": "missing", "version": "5.0"},
                {"name": "typed", "version": "6.0", "license": 7},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: item for item in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["weak"].decision, REVIEW)
        self.assertEqual(decisions["strong"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("invalid license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))
        self.assertEqual(decisions["typed"].decision, DENY)
        self.assertEqual([item.name for item in report.needs_review], ["weak"])
        self.assertEqual([item.name for item in report.denied], ["strong", "broken", "missing", "typed"])

    def test_review_only_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "lib", "version": "1", "license": "LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.denied, ())


if __name__ == "__main__":
    unittest.main()
