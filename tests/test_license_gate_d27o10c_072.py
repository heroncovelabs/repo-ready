import unittest

from repo_ready.license_gate_d27o10c_072 import (
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only"],
    review=["LGPL-2.1-only", "GPL-2.0-only"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("GPL-2.0+"), License("GPL-2.0+"))
        self.assertEqual(parse_expression("LicenseRef-acme"), License("LicenseRef-acme"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 OR BSD-3-Clause"),
            Or((And((License("MIT"), License("Apache-2.0"))), License("BSD-3-Clause"))),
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
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node, Or((License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")))
        )
        self.assertEqual(str(node), "GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")

    def test_str_round_trip_keeps_grouping(self) -> None:
        node = parse_expression("(MIT OR ISC) AND Apache-2.0")
        self.assertEqual(str(node), "(MIT OR ISC) AND Apache-2.0")
        self.assertEqual(parse_expression(str(node)), node)


class TestSyntaxErrors(unittest.TestCase):
    def assert_rejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        return context.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR ISC",
            "MIT OR ISC)",
            "()",
            "MIT ISC",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT AND AND ISC",
        ):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_unknown_operators(self) -> None:
        for expression in ("MIT & ISC", "MIT | ISC", "MIT XOR ISC", "MIT, ISC", "MIT and ISC"):
            with self.subTest(expression=expression):
                self.assert_rejected(expression)

    def test_error_reports_position(self) -> None:
        error = self.assert_rejected("MIT & ISC")
        self.assertEqual(error.position, 4)
        self.assertIsInstance(error, ValueError)


class TestPolicy(unittest.TestCase):
    def test_or_picks_most_permissive(self) -> None:
        self.assertEqual(evaluate_component("a", "AGPL-3.0-only OR MIT", POLICY).decision, "allow")

    def test_and_picks_strictest(self) -> None:
        self.assertEqual(evaluate_component("a", "MIT AND AGPL-3.0-only", POLICY).decision, "deny")
        mixed = evaluate_component("a", "MIT AND LGPL-2.1-only", POLICY)
        self.assertEqual(mixed.decision, "review")

    def test_nested_precedence_affects_decision(self) -> None:
        # MIT OR (Apache-2.0 AND AGPL) -> allow; (MIT OR Apache-2.0) AND AGPL -> deny
        self.assertEqual(
            evaluate_component("a", "MIT OR Apache-2.0 AND AGPL-3.0-only", POLICY).decision, "allow"
        )
        self.assertEqual(
            evaluate_component("a", "(MIT OR Apache-2.0) AND AGPL-3.0-only", POLICY).decision,
            "deny",
        )

    def test_with_exception_entry_overrides_base_license(self) -> None:
        with_exception = evaluate_component(
            "a", "GPL-2.0-only WITH Classpath-exception-2.0", POLICY
        )
        self.assertEqual(with_exception.decision, "allow")
        self.assertEqual(
            with_exception.reasons, ("GPL-2.0-only WITH Classpath-exception-2.0: allow",)
        )
        other_exception = evaluate_component(
            "a", "GPL-2.0-only WITH Autoconf-exception-2.0", POLICY
        )
        self.assertEqual(other_exception.decision, "review")

    def test_case_insensitive_identifiers(self) -> None:
        self.assertEqual(evaluate_component("a", "mit", POLICY).decision, "allow")

    def test_unknown_license_fails_closed(self) -> None:
        decision = evaluate_component("a", "LicenseRef-mystery", POLICY)
        self.assertEqual(decision.decision, "deny")
        self.assertEqual(decision.reasons, ("LicenseRef-mystery: deny",))

    def test_malformed_and_missing_expressions_are_denied(self) -> None:
        malformed = evaluate_component("a", "MIT &&", POLICY)
        self.assertEqual(malformed.decision, "deny")
        self.assertTrue(malformed.reasons[0].startswith("invalid expression:"))
        self.assertEqual(evaluate_component("b", "", POLICY).reasons, ("no license declared",))

    def test_policy_entries_must_be_single_licenses(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy.from_lists(allow=["MIT OR ISC"])
        with self.assertRaises(LicenseExpressionError):
            LicensePolicy.from_lists(deny=["GPL &"])


class TestInventory(unittest.TestCase):
    def test_gate_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "glibc-shim", "license": "LGPL-2.1-only OR MIT"},
                {"name": "chardet", "license": "LGPL-2.1-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], ["allow", "allow", "review"])
        self.assertEqual([d.name for d in report.needs_review], ["chardet"])

    def test_gate_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR ISC"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual([d.name for d in report.denied], ["agpl", "broken", "missing"])


if __name__ == "__main__":
    unittest.main()
