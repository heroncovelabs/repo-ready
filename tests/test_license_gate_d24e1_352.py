import unittest

from repo_ready.license_gate_d24e1_352 import (
    ALLOW,
    DENY,
    REVIEW,
    AndExpression,
    LicenseExpressionError,
    LicensePolicy,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
    satisfies,
)

POLICY = LicensePolicy(
    allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
    denylist=frozenset({"AGPL-3.0-only", "GPL-3.0-only"}),
    copyleft_review=frozenset({"LGPL-2.1-only", "MPL-2.0", "GPL-2.0-only"}),
)


class TestParsing(unittest.TestCase):
    def test_and_binds_tighter_than_or(self) -> None:
        node = parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpression(
                (
                    LicenseTerm("MIT"),
                    AndExpression((LicenseTerm("Apache-2.0"), LicenseTerm("BSD-3-Clause"))),
                )
            ),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0) AND (BSD-3-Clause OR (ISC)))")
        self.assertIsInstance(node, AndExpression)
        self.assertEqual(str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC)")

    def test_with_exception(self) -> None:
        node = parse_expression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node.operands[0], LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_license_ref_and_or_later(self) -> None:
        node = parse_expression("LicenseRef-Acme AND GPL-2.0+")
        self.assertEqual(node, AndExpression((LicenseTerm("LicenseRef-Acme"), LicenseTerm("GPL-2.0+"))))


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, text: str, fragment: str) -> None:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(text)
        self.assertIn(fragment, str(caught.exception))

    def test_unknown_operators(self) -> None:
        self.assertRejected("MIT XOR Apache-2.0", "unknown operator 'XOR'")
        self.assertRejected("MIT and Apache-2.0", "unknown operator 'and'")
        self.assertRejected("MIT && Apache-2.0", "unexpected character '&'")

    def test_malformed_expressions(self) -> None:
        self.assertRejected("", "empty")
        self.assertRejected("   ", "empty")
        self.assertRejected("MIT AND", "unexpected end")
        self.assertRejected("OR MIT", "expected license identifier")
        self.assertRejected("(MIT OR Apache-2.0", "unexpected end")
        self.assertRejected("MIT)", "unbalanced")
        self.assertRejected("()", "expected license identifier")
        self.assertRejected("MIT WITH", "unexpected end")
        self.assertRejected("(MIT) WITH Classpath-exception-2.0", "WITH must follow")
        self.assertRejected("MIT WITH AND", "expected exception identifier")

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(LicenseExpressionError, ValueError))
        with self.assertRaises(LicenseExpressionError):
            parse_expression(None)  # type: ignore[arg-type]


class TestEvaluation(unittest.TestCase):
    def test_satisfies_respects_precedence(self) -> None:
        self.assertTrue(satisfies("MIT OR GPL-3.0-only AND Apache-2.0", {"MIT"}))
        self.assertFalse(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", {"MIT"}))
        self.assertTrue(satisfies("(MIT OR GPL-3.0-only) AND Apache-2.0", {"mit", "APACHE-2.0"}))

    def test_satisfies_with_exception(self) -> None:
        exact = {"GPL-2.0-only WITH Classpath-exception-2.0"}
        self.assertTrue(satisfies("GPL-2.0-only WITH Classpath-exception-2.0", exact))
        self.assertFalse(satisfies("GPL-2.0-only", exact))
        self.assertTrue(satisfies("GPL-2.0-only WITH Classpath-exception-2.0", {"GPL-2.0-only"}))

    def test_or_picks_most_permissive_and_and_most_restrictive(self) -> None:
        self.assertEqual(evaluate_expression("GPL-3.0-only OR MIT", POLICY)[0], ALLOW)
        self.assertEqual(evaluate_expression("MIT AND MPL-2.0", POLICY)[0], REVIEW)
        decision, reasons = evaluate_expression("MIT AND (GPL-3.0-only OR AGPL-3.0-only)", POLICY)
        self.assertEqual(decision, DENY)
        self.assertEqual(reasons, ("GPL-3.0-only is denylisted",))

    def test_with_exception_prefers_exact_policy_entry(self) -> None:
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}),
            denylist=frozenset({"GPL-2.0-only"}),
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH Classpath-exception-2.0", policy)[0], ALLOW
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH GCC-exception-3.1", policy)[0], DENY
        )


class TestInventoryGate(unittest.TestCase):
    def test_gate_passes_for_allowed_components(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "requests", "version": "2.32.0", "license": "Apache-2.0"},
                {"name": "click", "license": "BSD-3-Clause OR GPL-3.0-only"},
            ],
            POLICY,
        )
        self.assertEqual(result.status, "pass")
        self.assertTrue(result.passed)
        self.assertEqual([d.decision for d in result.decisions], [ALLOW, ALLOW])

    def test_gate_requires_review_for_copyleft(self) -> None:
        result = evaluate_inventory([{"name": "chardet", "license": "LGPL-2.1-only"}], POLICY)
        self.assertEqual(result.status, "review")
        self.assertFalse(result.passed)
        self.assertEqual(result.decisions[0].reasons, ("LGPL-2.1-only requires copyleft review",))

    def test_gate_fails_closed(self) -> None:
        result = evaluate_inventory(
            [
                {"name": "ok", "license": "MIT"},
                {"name": "agpl", "license": "AGPL-3.0-only"},
                {"name": "unlisted", "license": "WTFPL"},
                {"name": "broken", "license": "MIT XOR Apache-2.0"},
                {"name": "missing"},
            ],
            POLICY,
        )
        self.assertEqual(result.status, "fail")
        decisions = {d.name: d for d in result.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["agpl"].reasons, ("AGPL-3.0-only is denylisted",))
        self.assertEqual(decisions["unlisted"].reasons, ("WTFPL is not on any policy list",))
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertIn("malformed license expression", decisions["broken"].reasons[0])
        self.assertEqual(decisions["missing"].reasons, ("no license expression declared",))

    def test_empty_inventory_passes(self) -> None:
        self.assertEqual(evaluate_inventory([], POLICY).status, "pass")


if __name__ == "__main__":
    unittest.main()
