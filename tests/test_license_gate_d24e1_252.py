import unittest

from repo_ready.license_gate_d24e1_252 import (
    Compound,
    LicenseTerm,
    SpdxError,
    SpdxSyntaxError,
    SpdxUnknownOperatorError,
    evaluate_policy,
    evaluate_spdx,
    parse_spdx,
)


def _allow(*ids):
    allowed = set(ids)
    return lambda lid: lid in allowed


class TestParsing(unittest.TestCase):
    def test_single_license(self):
        self.assertEqual(parse_spdx("MIT"), LicenseTerm("MIT"))

    def test_or_later_identifier(self):
        self.assertEqual(parse_spdx("GPL-2.0+"), LicenseTerm("GPL-2.0+"))

    def test_and_binds_tighter_than_or(self):
        node = parse_spdx("MIT OR Apache-2.0 AND GPL-3.0")
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.children[0], LicenseTerm("MIT"))
        self.assertIsInstance(node.children[1], Compound)
        self.assertEqual(node.children[1].operator, "AND")

    def test_parentheses_override_precedence(self):
        node = parse_spdx("(MIT OR Apache-2.0) AND GPL-3.0")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.children[0].operator, "OR")

    def test_with_binds_tighter_than_and(self):
        node = parse_spdx("MIT AND GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(
            node.children[1], LicenseTerm("GPL-2.0-only", "Classpath-exception-2.0")
        )

    def test_nested_parentheses(self):
        node = parse_spdx("((MIT))")
        self.assertEqual(node, LicenseTerm("MIT"))


class TestEvaluation(unittest.TestCase):
    def test_and_or_precedence(self):
        expr = "MIT OR Apache-2.0 AND GPL-3.0"
        self.assertTrue(evaluate_spdx(expr, _allow("MIT")))
        self.assertFalse(evaluate_spdx(expr, _allow("Apache-2.0")))
        self.assertTrue(evaluate_spdx(expr, _allow("Apache-2.0", "GPL-3.0")))

    def test_parentheses_change_result(self):
        expr = "(MIT OR Apache-2.0) AND GPL-3.0"
        self.assertFalse(evaluate_spdx(expr, _allow("MIT")))
        self.assertTrue(evaluate_spdx(expr, _allow("MIT", "GPL-3.0")))

    def test_with_exception_satisfied_by_license(self):
        expr = "GPL-2.0-only WITH Classpath-exception-2.0"
        self.assertTrue(evaluate_spdx(expr, _allow("GPL-2.0-only")))
        self.assertFalse(evaluate_spdx(expr, _allow("Classpath-exception-2.0")))

    def test_accepts_parsed_node(self):
        node = parse_spdx("MIT AND BSD-3-Clause")
        self.assertTrue(evaluate_spdx(node, _allow("MIT", "BSD-3-Clause")))
        self.assertFalse(evaluate_spdx(node, _allow("MIT")))


class TestSyntaxErrors(unittest.TestCase):
    def assertSyntaxError(self, expr):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx(expr)

    def test_empty_and_blank(self):
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_none_and_non_string(self):
        self.assertSyntaxError(None)
        self.assertSyntaxError(123)

    def test_dangling_operator(self):
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("MIT OR")
        self.assertSyntaxError("AND MIT")

    def test_unbalanced_parentheses(self):
        self.assertSyntaxError("(MIT")
        self.assertSyntaxError("MIT)")
        self.assertSyntaxError("()")

    def test_with_without_exception(self):
        self.assertSyntaxError("MIT WITH")
        self.assertSyntaxError("MIT WITH AND")
        self.assertSyntaxError("MIT WITH (X)")

    def test_with_after_parentheses(self):
        self.assertSyntaxError("(MIT) WITH X")

    def test_chained_with(self):
        self.assertSyntaxError("MIT WITH X WITH Y")

    def test_invalid_character(self):
        self.assertSyntaxError("MIT & Apache-2.0")

    def test_excessive_nesting(self):
        expr = "(" * 100 + "MIT" + ")" * 100
        self.assertSyntaxError(expr)


class TestUnknownOperators(unittest.TestCase):
    def assertUnknown(self, expr):
        with self.assertRaises(SpdxUnknownOperatorError):
            parse_spdx(expr)

    def test_unknown_word_operator(self):
        self.assertUnknown("MIT XOR Apache-2.0")

    def test_lowercase_operator(self):
        self.assertUnknown("MIT and Apache-2.0")
        self.assertUnknown("MIT or Apache-2.0")

    def test_missing_operator(self):
        self.assertUnknown("MIT Apache-2.0")

    def test_is_syntax_error_and_spdx_error(self):
        with self.assertRaises(SpdxSyntaxError):
            parse_spdx("MIT XOR Apache-2.0")
        with self.assertRaises(SpdxError):
            parse_spdx("MIT XOR Apache-2.0")


class TestPolicyGate(unittest.TestCase):
    def test_allowlist_pass_and_fail(self):
        report = evaluate_policy(
            {"a": "MIT", "b": "GPL-3.0", "c": "MIT OR GPL-3.0"},
            "allowlist",
            ["MIT"],
        )
        decisions = {d.component: d.status for d in report.decisions}
        self.assertEqual(decisions, {"a": "pass", "b": "fail", "c": "pass"})
        self.assertFalse(report.ok)
        self.assertEqual([d.component for d in report.failures], ["b"])

    def test_allowlist_all_pass(self):
        report = evaluate_policy([("a", "MIT"), ("b", "Apache-2.0")], "allowlist", ["MIT", "Apache-2.0"])
        self.assertTrue(report.ok)
        self.assertEqual(report.failures, ())

    def test_allowlist_empty_fails_closed(self):
        report = evaluate_policy([("a", "MIT")], "allowlist")
        self.assertFalse(report.ok)

    def test_allowlist_is_case_insensitive(self):
        report = evaluate_policy([("a", "mit")], "allowlist", ["MIT"])
        self.assertTrue(report.ok)

    def test_denylist_pass_and_fail(self):
        report = evaluate_policy(
            {"a": "MIT", "b": "GPL-3.0", "c": "GPL-3.0 OR MIT"},
            "denylist",
            ["GPL-3.0"],
        )
        decisions = {d.component: d.status for d in report.decisions}
        self.assertEqual(decisions, {"a": "pass", "b": "fail", "c": "pass"})

    def test_copyleft_review(self):
        report = evaluate_policy(
            {"perm": "MIT", "cl": "LGPL-2.1-only", "choice": "GPL-2.0+ OR MIT"},
            "copyleft",
        )
        decisions = {d.component: d.status for d in report.decisions}
        self.assertEqual(decisions, {"perm": "pass", "cl": "review", "choice": "pass"})
        self.assertFalse(report.ok)

    def test_copyleft_with_exception_still_reviewed(self):
        report = evaluate_policy([("a", "GPL-2.0-only WITH Classpath-exception-2.0")], "copyleft")
        self.assertEqual(report.decisions[0].status, "review")

    def test_malformed_expression_fails_closed(self):
        report = evaluate_policy([("bad", "MIT XOR Apache-2.0"), ("ok", "MIT")], "allowlist", ["MIT"])
        bad = report.decisions[0]
        self.assertEqual(bad.status, "fail")
        self.assertIn("SpdxUnknownOperatorError", bad.reason)
        self.assertEqual(report.decisions[1].status, "pass")
        self.assertFalse(report.ok)

    def test_empty_inventory_passes(self):
        report = evaluate_policy({}, "denylist", ["GPL-3.0"])
        self.assertTrue(report.ok)
        self.assertEqual(report.decisions, ())

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_policy([("a", "MIT")], "strict")

    def test_decision_fields(self):
        report = evaluate_policy([("pkg", "MIT")], "allowlist", ["MIT"])
        decision = report.decisions[0]
        self.assertEqual(decision.component, "pkg")
        self.assertEqual(decision.expression, "MIT")
        self.assertEqual(decision.policy, "allowlist")
        self.assertTrue(decision.reason)


if __name__ == "__main__":
    unittest.main()
