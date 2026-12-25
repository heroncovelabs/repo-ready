import unittest

from repo_ready.license_gate_d25o2_198 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    decide_expression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause"},
    deny={"AGPL-3.0-only"},
    copyleft={"GPL-2.0-only", "LGPL-2.1-only"},
    allowed_exceptions={"Classpath-exception-2.0"},
)


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or(License("MIT"), And(License("Apache-2.0"), License("BSD-3-Clause"))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))"),
            And(
                Or(License("MIT"), License("Apache-2.0")),
                Or(License("BSD-3-Clause"), And(License("ISC"), License("Zlib"))),
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or(License("GPL-2.0-only", "Classpath-exception-2.0"), License("MIT")),
        )

    def test_lowercase_operators_and_plus_suffix(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ or LicenseRef-Internal"),
            Or(License("GPL-2.0+"), License("LicenseRef-Internal")),
        )

    def test_evaluate_expression_respects_precedence(self) -> None:
        accepted = {"MIT"}
        accept = lambda term: term.identifier in accepted  # noqa: E731
        self.assertTrue(evaluate_expression("MIT OR Apache-2.0 AND BSD-3-Clause", accept))
        self.assertFalse(evaluate_expression("(MIT OR Apache-2.0) AND BSD-3-Clause", accept))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as ctx:
            parse_expression(text)
        self.assertIn(message, str(ctx.exception))

    def test_unknown_operator(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("(MIT NOT Apache-2.0)", "unknown operator 'NOT'")

    def test_malformed_expressions(self) -> None:
        cases = {
            "": "empty",
            "   ": "empty",
            "MIT AND": "unexpected end",
            "OR MIT": "expected license identifier",
            "(MIT OR Apache-2.0": "missing ')'",
            "MIT)": "unexpected token ')'",
            "MIT && Apache-2.0": "illegal character '&'",
            "MIT WITH": "unexpected end",
            "(MIT) WITH Classpath-exception-2.0": "WITH must follow",
            "MIT And Apache-2.0": "all upper or all lower",
            "()": "expected license identifier",
        }
        for text, message in cases.items():
            with self.subTest(text=text):
                self.assertRejected(text, message)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestPolicy(unittest.TestCase):
    def decide(self, text: str) -> str:
        return decide_expression(parse_expression(text), POLICY)[0]

    def test_term_decisions(self) -> None:
        self.assertEqual(self.decide("mit"), ALLOW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decide("Unlisted-1.0"), DENY)

    def test_with_exception_decisions(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only WITH Unknown-exception"), DENY)
        self.assertEqual(self.decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_or_picks_least_and_and_picks_most_restrictive(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("MIT AND GPL-2.0-only"), REVIEW)
        self.assertEqual(self.decide("MIT OR GPL-2.0-only AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(self.decide("(MIT OR GPL-2.0-only) AND AGPL-3.0-only"), DENY)

    def test_inventory_passes_when_all_allowed(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "a", "version": "1.0", "license": "MIT"},
                {"name": "b", "license": "Apache-2.0 OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[0].version, "1.0")
        self.assertIsNone(report.decisions[1].version)

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "BSD-3-Clause"},
                {"name": "copyleft", "license": "LGPL-2.1-only"},
                {"name": "denied", "license": "AGPL-3.0-only"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {d.name: (d.decision, d.reason) for d in report.decisions}
        self.assertEqual(decisions["ok"][0], ALLOW)
        self.assertEqual(decisions["copyleft"], (REVIEW, "LGPL-2.1-only is copyleft and needs review"))
        self.assertEqual(decisions["denied"], (DENY, "AGPL-3.0-only is on the denylist"))
        self.assertEqual(decisions["broken"][0], DENY)
        self.assertIn("unknown operator", decisions["broken"][1])
        self.assertEqual(decisions["missing"][0], DENY)
        self.assertEqual([d.name for d in report.by_decision(DENY)], ["denied", "broken", "missing"])

    def test_review_alone_fails_gate(self) -> None:
        report = evaluate_inventory([{"name": "c", "license": "GPL-2.0-only"}], POLICY)
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
