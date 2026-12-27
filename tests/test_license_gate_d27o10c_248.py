import unittest

from repo_ready.license_gate_d27o10c_248 import (
    ALLOW,
    DENY,
    REVIEW,
    LicensePolicy,
    SPDXExpressionError,
    SPDXSyntaxError,
    UnknownOperatorError,
    evaluate_inventory,
    evaluate_spdx_expression,
    gate_passes,
    parse_spdx_expression,
)


def only(*ids):
    accepted = set(ids)
    return lambda lid, exc: lid in accepted


class ParseTests(unittest.TestCase):
    def test_single_id(self):
        self.assertEqual(parse_spdx_expression("MIT"), ("id", "MIT"))

    def test_and_binds_tighter_than_or(self):
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            ("or", ("id", "MIT"), ("and", ("id", "Apache-2.0"), ("id", "BSD-3-Clause"))),
        )

    def test_and_before_or_on_left(self):
        node = parse_spdx_expression("MIT AND ISC OR GPL-2.0-only")
        self.assertEqual(node[0], "or")
        self.assertEqual(node[1], ("and", ("id", "MIT"), ("id", "ISC")))

    def test_parentheses_override_precedence(self):
        node = parse_spdx_expression("(MIT OR ISC) AND BSD-3-Clause")
        self.assertEqual(
            node,
            ("and", ("or", ("id", "MIT"), ("id", "ISC")), ("id", "BSD-3-Clause")),
        )

    def test_nested_parentheses(self):
        node = parse_spdx_expression("((A OR (B AND C)) AND D)")
        self.assertEqual(node[0], "and")
        self.assertEqual(node[1][0], "or")
        self.assertEqual(node[1][2], ("and", ("id", "B"), ("id", "C")))

    def test_with_exception(self):
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, ("with", "GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_binds_tighter_than_and(self):
        node = parse_spdx_expression("GPL-2.0-only WITH GCC-exception-3.1 AND MIT")
        self.assertEqual(node[0], "and")
        self.assertEqual(node[1], ("with", "GPL-2.0-only", "GCC-exception-3.1"))

    def test_license_ref_and_plus_are_ids(self):
        self.assertEqual(parse_spdx_expression("LicenseRef-Foo+"), ("id", "LicenseRef-Foo+"))

    def test_lowercase_ids_are_allowed(self):
        self.assertEqual(parse_spdx_expression("mit"), ("id", "mit"))


class EvaluateTests(unittest.TestCase):
    def test_and_requires_both(self):
        self.assertTrue(evaluate_spdx_expression("MIT AND ISC", only("MIT", "ISC")))
        self.assertFalse(evaluate_spdx_expression("MIT AND ISC", only("MIT")))

    def test_or_requires_one(self):
        self.assertTrue(evaluate_spdx_expression("MIT OR GPL-3.0-only", only("GPL-3.0-only")))
        self.assertFalse(evaluate_spdx_expression("MIT OR GPL-3.0-only", only()))

    def test_nested_precedence_evaluation(self):
        expr = "MIT OR ISC AND BSD-3-Clause"
        # Parsed as MIT OR (ISC AND BSD-3-Clause)
        self.assertTrue(evaluate_spdx_expression(expr, only("MIT")))
        self.assertFalse(evaluate_spdx_expression(expr, only("ISC")))
        self.assertTrue(evaluate_spdx_expression(expr, only("ISC", "BSD-3-Clause")))

    def test_parentheses_change_result(self):
        expr = "(MIT OR ISC) AND BSD-3-Clause"
        self.assertFalse(evaluate_spdx_expression(expr, only("MIT")))
        self.assertTrue(evaluate_spdx_expression(expr, only("MIT", "BSD-3-Clause")))

    def test_with_passes_exception_to_predicate(self):
        seen = []

        def predicate(lid, exc):
            seen.append((lid, exc))
            return True

        self.assertTrue(evaluate_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0", predicate))
        self.assertEqual(seen, [("GPL-2.0-only", "Classpath-exception-2.0")])

    def test_accepts_prebuilt_tree(self):
        node = parse_spdx_expression("MIT")
        self.assertTrue(evaluate_spdx_expression(node, only("MIT")))


class SyntaxErrorTests(unittest.TestCase):
    def assertSyntaxError(self, text, exc_type=SPDXSyntaxError):
        with self.assertRaises(exc_type):
            parse_spdx_expression(text)

    def test_empty_and_blank(self):
        self.assertSyntaxError("")
        self.assertSyntaxError("   ")

    def test_non_string(self):
        self.assertSyntaxError(None)
        self.assertSyntaxError(42)

    def test_trailing_operator(self):
        self.assertSyntaxError("MIT AND")
        self.assertSyntaxError("MIT OR")

    def test_leading_operator(self):
        self.assertSyntaxError("AND MIT")
        self.assertSyntaxError("OR MIT")

    def test_unbalanced_parentheses(self):
        self.assertSyntaxError("(MIT AND ISC")
        self.assertSyntaxError("MIT AND ISC)")
        self.assertSyntaxError("()")

    def test_missing_operator_between_ids(self):
        self.assertSyntaxError("MIT ISC", UnknownOperatorError)

    def test_unknown_operator(self):
        self.assertSyntaxError("MIT XOR ISC", UnknownOperatorError)
        self.assertSyntaxError("(MIT XOR ISC)", UnknownOperatorError)

    def test_lowercase_operator_is_unknown(self):
        self.assertSyntaxError("MIT and ISC", UnknownOperatorError)
        self.assertSyntaxError("MIT or ISC", UnknownOperatorError)

    def test_with_without_exception(self):
        self.assertSyntaxError("GPL-2.0-only WITH")
        self.assertSyntaxError("GPL-2.0-only WITH AND")

    def test_with_on_parenthesised_group(self):
        self.assertSyntaxError("(MIT OR ISC) WITH Classpath-exception-2.0")

    def test_chained_with(self):
        self.assertSyntaxError("GPL-2.0-only WITH A WITH B")

    def test_illegal_character(self):
        self.assertSyntaxError("MIT; ISC")
        self.assertSyntaxError("MIT & ISC")

    def test_errors_are_expression_errors(self):
        self.assertTrue(issubclass(SPDXSyntaxError, SPDXExpressionError))
        self.assertTrue(issubclass(UnknownOperatorError, SPDXSyntaxError))
        self.assertTrue(issubclass(SPDXExpressionError, ValueError))


POLICY_ALLOW = LicensePolicy(allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}))
POLICY_DENY = LicensePolicy(denylist=frozenset({"GPL-3.0-only"}))
POLICY_COPYLEFT = LicensePolicy()


class PolicyTests(unittest.TestCase):
    def test_allowlist_pass_and_fail(self):
        decisions = evaluate_inventory(
            [
                {"name": "a", "version": "1", "license": "MIT"},
                {"name": "b", "version": "1", "license": "MIT OR GPL-3.0-only"},
                {"name": "c", "version": "1", "license": "GPL-3.0-only"},
                {"name": "d", "version": "1", "license": "MIT AND Unknown-1.0"},
            ],
            POLICY_ALLOW,
        )
        self.assertEqual([d.decision for d in decisions], [ALLOW, ALLOW, DENY, DENY])
        self.assertEqual(decisions[2].reasons, ("license not in allowlist",))

    def test_allowlist_with_exception_entry(self):
        policy = LicensePolicy(
            allowlist=frozenset({"GPL-2.0-only WITH Classpath-exception-2.0"}), copyleft=frozenset()
        )
        ok = evaluate_inventory([{"name": "a", "license": "GPL-2.0-only WITH Classpath-exception-2.0"}], policy)
        bad = evaluate_inventory([{"name": "a", "license": "GPL-2.0-only WITH GCC-exception-3.1"}], policy)
        self.assertEqual(ok[0].decision, ALLOW)
        self.assertEqual(bad[0].decision, DENY)

    def test_denylist(self):
        decisions = evaluate_inventory(
            [
                {"name": "a", "license": "GPL-3.0-only"},
                {"name": "b", "license": "GPL-3.0-only OR MIT"},
                {"name": "c", "license": "GPL-3.0-only AND MIT"},
                {"name": "d", "license": "Apache-2.0"},
            ],
            POLICY_DENY,
        )
        self.assertEqual([d.decision for d in decisions], [DENY, ALLOW, DENY, ALLOW])
        self.assertEqual(decisions[0].reasons, ("license is denylisted",))

    def test_copyleft_review(self):
        decisions = evaluate_inventory(
            [
                {"name": "a", "license": "MPL-2.0"},
                {"name": "b", "license": "MIT OR MPL-2.0"},
                {"name": "c", "license": "MIT"},
            ],
            POLICY_COPYLEFT,
        )
        self.assertEqual([d.decision for d in decisions], [REVIEW, ALLOW, ALLOW])
        self.assertEqual(decisions[0].reasons, ("copyleft license requires review",))

    def test_deny_takes_precedence_over_review(self):
        policy = LicensePolicy(allowlist=frozenset({"MIT"}), copyleft=frozenset({"MPL-2.0"}))
        decisions = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], policy)
        self.assertEqual(decisions[0].decision, DENY)
        self.assertEqual(decisions[0].reasons, ("license not in allowlist",))

    def test_empty_policy_allows_everything_valid(self):
        decisions = evaluate_inventory([{"name": "a", "license": "GPL-3.0-only"}], LicensePolicy(copyleft=frozenset()))
        self.assertEqual(decisions[0].decision, ALLOW)

    def test_missing_or_non_string_license_is_denied(self):
        decisions = evaluate_inventory(
            [
                {"name": "a"},
                {"name": "b", "license": None},
                {"name": "c", "license": ""},
                {"name": "d", "license": "   "},
                {"name": "e", "license": ["MIT"]},
            ],
            POLICY_COPYLEFT,
        )
        self.assertEqual([d.decision for d in decisions], [DENY] * 5)
        self.assertTrue(all(d.reasons == ("missing or non-string license",) for d in decisions))

    def test_malformed_expression_is_denied_not_raised(self):
        decisions = evaluate_inventory([{"name": "a", "license": "MIT XOR ISC"}], POLICY_ALLOW)
        self.assertEqual(decisions[0].decision, DENY)
        self.assertTrue(decisions[0].reasons[0].startswith("invalid SPDX expression"))

    def test_name_and_version_defaults(self):
        decisions = evaluate_inventory([{"license": "MIT", "version": 3}], POLICY_ALLOW)
        self.assertEqual(decisions[0].name, "")
        self.assertEqual(decisions[0].version, "")
        self.assertEqual(decisions[0].license, "MIT")

    def test_decisions_keep_input_order(self):
        decisions = evaluate_inventory(
            [{"name": "z", "license": "MIT"}, {"name": "a", "license": "GPL-3.0-only"}],
            POLICY_DENY,
        )
        self.assertEqual([d.name for d in decisions], ["z", "a"])

    def test_empty_inventory(self):
        self.assertEqual(evaluate_inventory([], POLICY_ALLOW), [])
        self.assertTrue(gate_passes([]))

    def test_gate_passes_only_when_all_allow(self):
        allow = evaluate_inventory([{"name": "a", "license": "MIT"}], POLICY_ALLOW)
        review = evaluate_inventory([{"name": "a", "license": "MPL-2.0"}], POLICY_COPYLEFT)
        self.assertTrue(gate_passes(allow))
        self.assertFalse(gate_passes(review))
        self.assertFalse(gate_passes(allow + review))


if __name__ == "__main__":
    unittest.main()
