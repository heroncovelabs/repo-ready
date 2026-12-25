import unittest

from repo_ready.license_gate_d25o3_158 import (
    ALLOW,
    DENY,
    REVIEW,
    Conjunction,
    Disjunction,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    evaluate_component,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allow={"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"},
    deny={"AGPL-3.0-only", "GPL-2.0-only"},
    copyleft_review={"LGPL-2.1-only", "MPL-2.0"},
)


def accepts(*ids: str):
    return lambda term: str(term) in ids


class ParseTests(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), LicenseTerm("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND GPL-2.0-only"),
            Disjunction((LicenseTerm("MIT"), Conjunction((LicenseTerm("Apache-2.0"), LicenseTerm("GPL-2.0-only"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))"),
            Conjunction(
                (
                    Disjunction((LicenseTerm("MIT"), LicenseTerm("Apache-2.0"))),
                    Disjunction((LicenseTerm("BSD-3-Clause"), LicenseTerm("ISC"))),
                )
            ),
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Classpath-exception-2.0 OR MIT"),
            Disjunction((LicenseTerm("GPL-2.0-or-later", "Classpath-exception-2.0"), LicenseTerm("MIT"))),
        )

    def test_or_later_and_license_ref(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND LicenseRef-acme-1"),
            Conjunction((LicenseTerm("GPL-2.0+"), LicenseTerm("LicenseRef-acme-1"))),
        )


class SyntaxErrorTests(unittest.TestCase):
    def test_malformed_expressions_raise(self) -> None:
        cases = [
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "(MIT OR Apache-2.0) WITH Classpath-exception-2.0",
            "MIT AND AND Apache-2.0",
        ]
        for text in cases:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_unknown_operators_raise(self) -> None:
        for text in ["MIT and Apache-2.0", "MIT Or Apache-2.0", "MIT XOR Apache-2.0", "MIT & Apache-2.0", "MIT | ISC"]:
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)

    def test_non_string_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))


class SatisfiesTests(unittest.TestCase):
    def test_precedence_affects_result(self) -> None:
        accepted = accepts("MIT")
        self.assertTrue(satisfies("MIT OR Apache-2.0 AND GPL-2.0-only", accepted))
        self.assertFalse(satisfies("(MIT OR Apache-2.0) AND GPL-2.0-only", accepted))

    def test_with_exception_is_part_of_term(self) -> None:
        accepted = accepts("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(satisfies("GPL-2.0-only WITH Classpath-exception-2.0", accepted))
        self.assertFalse(satisfies("GPL-2.0-only", accepted))


class PolicyTests(unittest.TestCase):
    def decide(self, expression: str) -> str:
        return POLICY.decide(parse_expression(expression))[0]

    def test_term_decisions(self) -> None:
        self.assertEqual(self.decide("MIT"), ALLOW)
        self.assertEqual(self.decide("mit"), ALLOW)
        self.assertEqual(self.decide("MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("WTFPL"), DENY)

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(self.decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(self.decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(self.decide("MIT OR MPL-2.0 AND AGPL-3.0-only"), ALLOW)
        self.assertEqual(self.decide("(MIT OR MPL-2.0) AND AGPL-3.0-only"), DENY)
        self.assertEqual(self.decide("(AGPL-3.0-only OR MPL-2.0) AND (MIT OR Apache-2.0)"), REVIEW)

    def test_with_exception_entry_overrides_bare_license(self) -> None:
        self.assertEqual(self.decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(self.decide("GPL-2.0-only"), DENY)
        self.assertEqual(self.decide("GPL-2.0-only WITH GCC-exception-2.0"), DENY)

    def test_and_reasons_list_the_worst_terms(self) -> None:
        decision, reasons = POLICY.decide(parse_expression("MIT AND AGPL-3.0-only AND WTFPL"))
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("AGPL-3.0-only is on the denylist", "WTFPL is not on the allowlist"))


class GateTests(unittest.TestCase):
    def test_inventory_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "requests", "version": "2.31.0", "license": "Apache-2.0"},
                {"name": "dual", "version": "1.0", "license": "MIT OR GPL-2.0-only"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([item.decision for item in report.decisions], [ALLOW, ALLOW])

    def test_inventory_review(self) -> None:
        report = evaluate_inventory([{"name": "lib", "license": "MIT AND LGPL-2.1-only"}], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual([item.name for item in report.needs_review], ["lib"])
        self.assertEqual(report.decisions[0].reasons, ("LGPL-2.1-only requires copyleft review",))

    def test_inventory_fails_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "ok", "version": "1", "license": "MIT"},
                {"name": "agpl", "version": "2", "license": "AGPL-3.0-only"},
                {"name": "mpl", "version": "3", "license": "MPL-2.0"},
                {"name": "broken", "version": "4", "license": "MIT and ISC"},
                {"name": "missing", "version": "5"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        self.assertEqual(
            [(item.name, item.decision) for item in report.decisions],
            [("ok", ALLOW), ("agpl", DENY), ("mpl", REVIEW), ("broken", DENY), ("missing", DENY)],
        )
        self.assertEqual([item.name for item in report.denied], ["agpl", "broken", "missing"])
        self.assertTrue(report.decisions[3].reasons[0].startswith("invalid SPDX expression:"))
        self.assertEqual(report.decisions[4].reasons, ("no license expression declared",))

    def test_component_decision_fields(self) -> None:
        decision = evaluate_component({"name": "x", "version": 1, "license": "BSD-3-Clause"}, POLICY)
        self.assertEqual(decision.name, "x")
        self.assertEqual(decision.version, "1")
        self.assertEqual(decision.expression, "BSD-3-Clause")
        self.assertEqual(decision.reasons, ("BSD-3-Clause is on the allowlist",))

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
