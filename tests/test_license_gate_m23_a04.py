import unittest

from repo_ready.license_gate_m23_a04 import (
    ComponentDecision,
    Conjunction,
    License,
    LicenseExpressionError,
    LicensePolicy,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)


def _allowing(*identifiers: str):
    allowed = set(identifiers)
    return lambda term: str(term) in allowed


POLICY = LicensePolicy.from_lists(
    allow=["MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"],
    deny=["AGPL-3.0-only", "SSPL-1.0"],
    copyleft_review=["GPL-2.0-only", "GPL-3.0-or-later", "LGPL-2.1-only"],
)


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("MIT"), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            Conjunction("OR", (License("MIT"), Conjunction("AND", (License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            node,
            Conjunction(
                "AND",
                (
                    Conjunction("OR", (License("MIT"), License("Apache-2.0"))),
                    Conjunction("OR", (License("BSD-3-Clause"), Conjunction("AND", (License("ISC"), License("Zlib"))))),
                ),
            ),
        )
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC AND Zlib))")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT")
        self.assertEqual(
            node,
            Conjunction("OR", (License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_operators_are_case_insensitive_and_plus_suffix_allowed(self) -> None:
        node = parse_expression("GPL-2.0+ or mit")
        self.assertEqual(node, Conjunction("OR", (License("GPL-2.0+"), License("mit"))))

    def test_license_ref_identifiers(self) -> None:
        self.assertEqual(parse_expression("DocumentRef-spdx:LicenseRef-Custom"), License("DocumentRef-spdx:LicenseRef-Custom"))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str, message: str) -> None:
        with self.assertRaises(LicenseExpressionError) as context:
            parse_expression(expression)
        self.assertIn(message, str(context.exception))

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))

    def test_empty_expression(self) -> None:
        self.assertRejected("   ", "empty")

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT && Apache-2.0", "unknown operator '&&'")

    def test_dangling_operators(self) -> None:
        self.assertRejected("MIT AND", "unexpected end")
        self.assertRejected("OR MIT", "unexpected 'OR'")
        self.assertRejected("MIT WITH", "unexpected end")
        self.assertRejected("MIT WITH (Classpath-exception-2.0)", "unexpected '('")

    def test_unbalanced_parentheses(self) -> None:
        self.assertRejected("(MIT OR Apache-2.0", "unexpected end")
        self.assertRejected("MIT OR Apache-2.0)", "unexpected ')'")
        self.assertRejected("()", "unexpected ')'")

    def test_invalid_identifiers(self) -> None:
        self.assertRejected("MIT, Apache-2.0", "invalid license identifier 'MIT,'")
        self.assertRejected("GPL-2.0-only WITH Classpath+", "invalid exception identifier")


class TestEvaluateExpression(unittest.TestCase):
    def test_nested_and_or_precedence(self) -> None:
        # Parsed as MIT OR (GPL-3.0-only AND Apache-2.0).
        self.assertTrue(evaluate_expression("MIT OR GPL-3.0-only AND Apache-2.0", _allowing("MIT")))
        # Parentheses force (MIT OR GPL-3.0-only) AND Apache-2.0.
        self.assertFalse(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", _allowing("MIT")))
        self.assertTrue(evaluate_expression("(MIT OR GPL-3.0-only) AND Apache-2.0", _allowing("MIT", "Apache-2.0")))

    def test_with_exception_is_a_distinct_term(self) -> None:
        acceptable = _allowing("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertTrue(evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", acceptable))
        self.assertFalse(evaluate_expression("GPL-2.0-only", acceptable))

    def test_malformed_expression_raises(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", _allowing("MIT"))


class TestLicensePolicy(unittest.TestCase):
    def test_term_decisions(self) -> None:
        self.assertEqual(POLICY.decide(License("mit")), ("allow", "mit is allowlisted"))
        self.assertEqual(POLICY.decide(License("SSPL-1.0")), ("deny", "SSPL-1.0 is denylisted"))
        self.assertEqual(POLICY.decide(License("GPL-2.0-only"))[0], "review")
        self.assertEqual(POLICY.decide(License("WTFPL")), ("deny", "WTFPL is not on the allowlist"))

    def test_exception_lookup_prefers_full_term_then_base_license(self) -> None:
        self.assertEqual(POLICY.decide(License("GPL-2.0-only", "Classpath-exception-2.0"))[0], "allow")
        self.assertEqual(POLICY.decide(License("GPL-3.0-or-later", "GCC-exception-3.1"))[0], "review")
        self.assertEqual(POLICY.decide(License("AGPL-3.0-only", "Classpath-exception-2.0"))[0], "deny")

    def test_denylist_wins_over_allowlist(self) -> None:
        policy = LicensePolicy.from_lists(allow=["MIT"], deny=["MIT"])
        self.assertEqual(policy.decide(License("MIT"))[0], "deny")


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            {
                "requests": "Apache-2.0",
                "openjdk-lib": "GPL-2.0-only WITH Classpath-exception-2.0",
                "dual": "AGPL-3.0-only OR MIT",
            },
            POLICY,
        )
        self.assertEqual(report.status, "pass")
        self.assertTrue(report.passed)
        self.assertEqual(report.summary(), {"allow": 3, "review": 0, "deny": 0})
        self.assertEqual(
            report.decisions[0],
            ComponentDecision("dual", "AGPL-3.0-only OR MIT", "allow", "MIT is allowlisted"),
        )

    def test_copyleft_requires_review(self) -> None:
        report = evaluate_inventory({"readline": "GPL-3.0-or-later", "six": "MIT"}, POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)
        self.assertEqual(report.decisions[0].reason, "GPL-3.0-or-later is copyleft and requires review")

    def test_failing_inventory_with_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            {
                "mongo-thing": "SSPL-1.0",
                "mixed": "MIT AND (LGPL-2.1-only OR BSD-3-Clause) AND AGPL-3.0-only",
                "unknown": "WTFPL",
                "broken": "MIT XOR Apache-2.0",
                "missing": None,
                "ok": "(MIT OR GPL-2.0-only) AND Apache-2.0",
            },
            POLICY,
        )
        self.assertEqual(report.status, "fail")
        self.assertFalse(report.passed)
        decisions = {d.component: (d.decision, d.reason) for d in report.decisions}
        self.assertEqual(
            decisions,
            {
                "broken": ("deny", "malformed license expression: unknown operator 'XOR' at position 4"),
                "missing": ("deny", "no license declared"),
                "mixed": ("deny", "AGPL-3.0-only is denylisted"),
                "mongo-thing": ("deny", "SSPL-1.0 is denylisted"),
                "ok": ("allow", "MIT is allowlisted"),
                "unknown": ("deny", "WTFPL is not on the allowlist"),
            },
        )
        self.assertEqual(report.summary(), {"allow": 1, "review": 0, "deny": 5})

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory({}, POLICY).passed)


if __name__ == "__main__":
    unittest.main()
