import unittest

from repo_ready.license_gate_d26o7a_046 import (
    LicensePolicy,
    SpdxCompound,
    SpdxLicense,
    SpdxSyntaxError,
    evaluate_component,
    evaluate_inventory,
    evaluate_spdx_expression,
    parse_spdx_expression,
)


def only(leaf: SpdxLicense) -> bool:
    return leaf.license_id == "MIT"


class ParseTests(unittest.TestCase):
    def test_single_license(self):
        self.assertEqual(parse_spdx_expression("MIT"), SpdxLicense("MIT"))

    def test_and_binds_tighter_than_or(self):
        node = parse_spdx_expression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.operands[0], SpdxLicense("MIT"))
        self.assertEqual(
            node.operands[1],
            SpdxCompound("AND", (SpdxLicense("Apache-2.0"), SpdxLicense("BSD-3-Clause"))),
        )

    def test_parentheses_override_precedence(self):
        node = parse_spdx_expression("(MIT OR ISC) AND BSD-3-Clause")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.operands[0].operator, "OR")
        self.assertEqual(node.operands[1], SpdxLicense("BSD-3-Clause"))

    def test_nested_parentheses(self):
        node = parse_spdx_expression("((MIT)) OR (ISC AND (BSD-2-Clause OR Zlib))")
        self.assertEqual(node.operator, "OR")
        self.assertEqual(node.operands[0], SpdxLicense("MIT"))
        self.assertEqual(node.operands[1].operator, "AND")

    def test_with_exception(self):
        node = parse_spdx_expression("GPL-2.0-only WITH Classpath-exception-2.0")
        self.assertEqual(node, SpdxLicense("GPL-2.0-only", "Classpath-exception-2.0"))

    def test_with_exception_inside_and(self):
        node = parse_spdx_expression("GPL-2.0-or-later WITH GCC-exception-3.1 AND MIT")
        self.assertEqual(node.operator, "AND")
        self.assertEqual(node.operands[0].exception, "GCC-exception-3.1")

    def test_or_later_suffix_and_licenseref_are_identifiers(self):
        self.assertEqual(parse_spdx_expression("GPL-2.0+"), SpdxLicense("GPL-2.0+"))
        self.assertEqual(
            parse_spdx_expression("LicenseRef-Acme OR DocumentRef-x:LicenseRef-y"),
            SpdxCompound(
                "OR", (SpdxLicense("LicenseRef-Acme"), SpdxLicense("DocumentRef-x:LicenseRef-y"))
            ),
        )

    def test_syntax_errors_raise_dedicated_error(self):
        malformed = [
            "",
            "   ",
            None,
            42,
            "MIT AND",
            "OR MIT",
            "MIT OR",
            "(MIT",
            "MIT)",
            "()",
            "(MIT OR) AND ISC",
            "MIT Apache-2.0",
            "MIT WITH",
            "MIT WITH AND ISC",
            "MIT WITH Foo WITH Bar",
            "(MIT) WITH Foo",
            "MIT WITH (Foo)",
            "MIT && ISC",
            "MIT & ISC",
            "MIT | ISC",
            "MIT, ISC",
            "AND",
        ]
        for text in malformed:
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx_expression(text)

    def test_unknown_operators_raise_dedicated_error(self):
        for text in ["MIT XOR ISC", "MIT NOT ISC", "MIT and ISC", "MIT or ISC", "NOT MIT", "MIT NAND ISC"]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(SpdxSyntaxError, "unknown operator|expected|unexpected"):
                    parse_spdx_expression(text)
        with self.assertRaisesRegex(SpdxSyntaxError, "unknown operator 'XOR'"):
            parse_spdx_expression("MIT XOR ISC")

    def test_syntax_error_is_value_error(self):
        self.assertTrue(issubclass(SpdxSyntaxError, ValueError))


class EvaluateExpressionTests(unittest.TestCase):
    def test_and_requires_all_operands(self):
        self.assertFalse(evaluate_spdx_expression("MIT AND GPL-2.0", only))
        self.assertTrue(evaluate_spdx_expression("MIT AND MIT", only))

    def test_or_requires_any_operand(self):
        self.assertTrue(evaluate_spdx_expression("GPL-2.0 OR MIT", only))
        self.assertFalse(evaluate_spdx_expression("GPL-2.0 OR ISC", only))

    def test_nested_precedence(self):
        # MIT OR (GPL AND ISC) -> True because MIT is acceptable.
        self.assertTrue(evaluate_spdx_expression("MIT OR GPL-2.0 AND ISC", only))
        # (GPL OR MIT) AND ISC -> False because ISC is not acceptable.
        self.assertFalse(evaluate_spdx_expression("(GPL-2.0 OR MIT) AND ISC", only))

    def test_accepts_parsed_node(self):
        node = parse_spdx_expression("MIT OR ISC")
        self.assertTrue(evaluate_spdx_expression(node, only))

    def test_leaf_receives_exception(self):
        seen = []
        evaluate_spdx_expression("GPL-2.0 WITH Foo", lambda leaf: seen.append(leaf) or True)
        self.assertEqual(seen, [SpdxLicense("GPL-2.0", "Foo")])

    def test_malformed_expression_raises(self):
        with self.assertRaises(SpdxSyntaxError):
            evaluate_spdx_expression("MIT AND", only)


class PolicyTests(unittest.TestCase):
    def test_allowlist_pass_and_fail(self):
        policy = LicensePolicy(allowlist=["MIT", "Apache-2.0"])
        self.assertEqual(evaluate_component({"name": "a", "license": "MIT"}, policy)["decision"], "pass")
        result = evaluate_component({"name": "a", "license": "ISC"}, policy)
        self.assertEqual(result["decision"], "fail")
        self.assertIn("not in allowlist", result["reasons"][0])

    def test_allowlist_or_needs_one_allowed_alternative(self):
        policy = LicensePolicy(allowlist=["MIT"])
        self.assertEqual(evaluate_component({"name": "a", "license": "GPL-2.0-only OR MIT"}, policy)["decision"], "pass")
        self.assertEqual(evaluate_component({"name": "a", "license": "GPL-2.0-only AND MIT"}, policy)["decision"], "fail")

    def test_empty_allowlist_rejects_everything(self):
        policy = LicensePolicy(allowlist=[])
        self.assertEqual(evaluate_component({"name": "a", "license": "MIT"}, policy)["decision"], "fail")

    def test_allowlist_with_exception_entry(self):
        policy = LicensePolicy(allowlist=["GPL-2.0-only WITH Classpath-exception-2.0"])
        ok = evaluate_component({"name": "a", "license": "GPL-2.0-only WITH classpath-exception-2.0"}, policy)
        self.assertNotIn("not in allowlist", ok["reasons"])
        bad = evaluate_component({"name": "a", "license": "GPL-2.0-only"}, policy)
        self.assertEqual(bad["decision"], "fail")

    def test_denylist_fails_component(self):
        policy = LicensePolicy(denylist=["AGPL-3.0-only"])
        result = evaluate_component({"name": "a", "license": "AGPL-3.0-only"}, policy)
        self.assertEqual(result["decision"], "fail")
        self.assertIn("denylist", result["reasons"][0])

    def test_denylist_is_case_insensitive_and_or_alternative_saves(self):
        policy = LicensePolicy(denylist=["agpl-3.0-only"])
        self.assertEqual(evaluate_component({"name": "a", "license": "AGPL-3.0-ONLY"}, policy)["decision"], "fail")
        self.assertEqual(evaluate_component({"name": "a", "license": "AGPL-3.0-only OR MIT"}, policy)["decision"], "pass")

    def test_copyleft_requires_review(self):
        policy = LicensePolicy()
        result = evaluate_component({"name": "a", "license": "LGPL-2.1-only"}, policy)
        self.assertEqual(result["decision"], "review")
        self.assertIn("copyleft", result["reasons"][0])

    def test_copyleft_alternative_with_permissive_passes(self):
        result = evaluate_component({"name": "a", "license": "MPL-2.0 OR MIT"}, LicensePolicy())
        self.assertEqual(result["decision"], "pass")

    def test_copyleft_with_custom_list(self):
        policy = LicensePolicy(copyleft=["EPL-2.0"])
        self.assertEqual(evaluate_component({"name": "a", "license": "EPL-2.0"}, policy)["decision"], "review")
        self.assertEqual(evaluate_component({"name": "a", "license": "GPL-3.0-only"}, policy)["decision"], "pass")

    def test_fail_takes_precedence_over_review(self):
        policy = LicensePolicy(denylist=["GPL-3.0-only"])
        result = evaluate_component({"name": "a", "license": "GPL-3.0-only"}, policy)
        self.assertEqual(result["decision"], "fail")
        self.assertEqual(len(result["reasons"]), 2)

    def test_malformed_expression_fails_closed(self):
        result = evaluate_component({"name": "a", "license": "MIT XOR ISC"}, LicensePolicy())
        self.assertEqual(result["decision"], "fail")
        self.assertIn("malformed license expression", result["reasons"][0])

    def test_missing_or_non_string_license_fails_closed(self):
        for record in [{"name": "a"}, {"name": "a", "license": None}, {"name": "a", "license": "  "}, {"name": "a", "license": 3}]:
            with self.subTest(record=record):
                self.assertEqual(evaluate_component(record, LicensePolicy())["decision"], "fail")

    def test_license_expression_key_is_accepted(self):
        result = evaluate_component({"name": "a", "license_expression": "MIT"}, LicensePolicy())
        self.assertEqual(result["decision"], "pass")

    def test_invalid_policy_entries_rejected(self):
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist=[""])
        with self.assertRaises(ValueError):
            LicensePolicy(denylist=[None])


class InventoryTests(unittest.TestCase):
    def test_report_passes_and_counts_decisions(self):
        report = evaluate_inventory(
            [
                {"name": "b", "version": "1", "license": "MIT"},
                {"name": "a", "version": "1", "license": "LGPL-2.1-only"},
            ]
        )
        self.assertFalse(report["passed"])
        self.assertEqual(report["summary"], {"pass": 1, "review": 1, "fail": 0})
        self.assertEqual([c["name"] for c in report["components"]], ["a", "b"])

    def test_all_pass(self):
        report = evaluate_inventory({"dependencies": [{"name": "x", "license": "MIT"}]}, LicensePolicy(allowlist=["MIT"]))
        self.assertTrue(report["passed"])
        self.assertEqual(report["summary"], {"pass": 1, "review": 0, "fail": 0})

    def test_fail_blocks_gate(self):
        report = evaluate_inventory([{"name": "x", "license": "ISC"}], LicensePolicy(allowlist=["MIT"]))
        self.assertFalse(report["passed"])
        self.assertEqual(report["summary"]["fail"], 1)

    def test_empty_inventory_passes(self):
        report = evaluate_inventory([])
        self.assertTrue(report["passed"])
        self.assertEqual(report["components"], [])

    def test_invalid_inventory_type_raises(self):
        with self.assertRaises(TypeError):
            evaluate_inventory("MIT")
        with self.assertRaises(TypeError):
            evaluate_inventory(None)


if __name__ == "__main__":
    unittest.main()
