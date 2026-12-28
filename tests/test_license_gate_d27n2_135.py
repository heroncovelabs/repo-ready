import unittest

from repo_ready.license_gate_d27n2_135 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    UnknownOperatorError,
    With,
    evaluate,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    review=["GPL-2.0-only", "GPL-3.0-only", "LGPL-2.1-or-later"],
)


def decide(expression: str) -> str:
    return evaluate(parse_expression(expression), POLICY)[0]


class TestParse(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))
        self.assertEqual(parse_expression("  GPL-2.0+ "), License("GPL-2.0+"))
        self.assertEqual(
            parse_expression("DocumentRef-spdx:LicenseRef-custom"),
            License("DocumentRef-spdx:LicenseRef-custom"),
        )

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
        self.assertEqual(
            parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT"),
            Or((With(License("GPL-2.0-only"), "Classpath-exception-2.0"), License("MIT"))),
        )

    def test_str_round_trips(self) -> None:
        text = "(MIT OR Apache-2.0) AND GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertEqual(str(parse_expression(text)), text)
        self.assertEqual(parse_expression(str(parse_expression(text))), parse_expression(text))


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions(self) -> None:
        for text in [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT",
            "MIT)",
            "()",
            "MIT AND (Apache-2.0 OR)",
            "MIT WITH",
            "MIT WITH AND",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "MIT WITH Foo-exception+",
            "MIT (Apache-2.0)",
            "MIT AND AND Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators(self) -> None:
        for text in [
            "MIT and Apache-2.0",
            "MIT Or Apache-2.0",
            "MIT XOR Apache-2.0",
            "MIT && Apache-2.0",
            "MIT | Apache-2.0",
            "MIT, Apache-2.0",
            "MIT Apache-2.0",
        ]:
            with self.subTest(text=text), self.assertRaises(UnknownOperatorError):
                parse_expression(text)

    def test_error_reports_position(self) -> None:
        with self.assertRaises(UnknownOperatorError) as caught:
            parse_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)
        self.assertIsInstance(caught.exception, ValueError)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluate(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("MIT"), ALLOW)
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("Unlisted-1.0"), DENY)

    def test_and_takes_strictest_or_takes_most_permissive(self) -> None:
        self.assertEqual(decide("MIT AND GPL-3.0-only"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("MIT OR AGPL-3.0-only"), ALLOW)
        self.assertEqual(decide("GPL-3.0-only OR SSPL-1.0"), REVIEW)

    def test_nested_precedence_changes_decision(self) -> None:
        # MIT OR (SSPL AND Apache) -> allowed via MIT.
        self.assertEqual(decide("MIT OR SSPL-1.0 AND Apache-2.0"), ALLOW)
        # (MIT OR SSPL) AND AGPL -> denied by AGPL.
        self.assertEqual(decide("(MIT OR SSPL-1.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(decide("(SSPL-1.0 OR (GPL-3.0-only AND MIT)) AND Apache-2.0"), REVIEW)

    def test_with_exception_lookup(self) -> None:
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH Autoconf-exception-2.0"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Some-exception"), DENY)
        decision, reason = evaluate(parse_expression("Unlisted WITH Foo"), POLICY)
        self.assertEqual(decision, DENY)
        self.assertIn("Unlisted WITH Foo", reason)

    def test_strictest_list_wins_on_overlap(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT"])
        self.assertEqual(evaluate(License("MIT"), policy)[0], DENY)


class TestInventory(unittest.TestCase):
    def test_policy_pass(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "license": "Apache-2.0"},
                {"name": "dual", "license": "MIT OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.decisions[1].reason, "MIT is allowlisted")

    def test_policy_fail_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "copyleft", "license": "GPL-3.0-only AND MIT"},
                {"name": "banned", "license": "SSPL-1.0"},
                {"name": "mystery", "license": "Unlisted-1.0"},
                {"name": "broken", "license": "MIT AND (ISC"},
                {"name": "bad-op", "license": "MIT XOR ISC"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        decisions = {item.name: (item.decision, item.reason) for item in report.decisions}
        self.assertEqual(decisions["ok"], (ALLOW, "MIT is allowlisted"))
        self.assertEqual(
            decisions["copyleft"], (REVIEW, "GPL-3.0-only is copyleft and requires review")
        )
        self.assertEqual(decisions["banned"], (DENY, "SSPL-1.0 is denylisted"))
        self.assertEqual(decisions["mystery"], (DENY, "Unlisted-1.0 is not on the allowlist"))
        self.assertEqual(decisions["broken"][0], DENY)
        self.assertIn("invalid expression", decisions["broken"][1])
        self.assertIn("unknown operator 'XOR'", decisions["bad-op"][1])
        self.assertEqual(decisions["missing"], (DENY, "no license expression declared"))
        self.assertEqual([item.name for item in report.by_decision(REVIEW)], ["copyleft"])

    def test_review_alone_blocks_the_gate(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "LGPL-2.1-or-later"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].decision, REVIEW)


if __name__ == "__main__":
    unittest.main()
