import unittest

from repo_ready.license_gate_d26o8b_185 import (
    AllOf,
    AnyOf,
    Component,
    DecisionStatus,
    LicensePolicy,
    LicenseTerm,
    SPDXExpressionError,
    evaluate_expression,
    evaluate_inventory,
    parse_spdx_expression,
)

class TestSpdxParser(unittest.TestCase):
    def test_nested_precedence(self) -> None:
        self.assertEqual(
            parse_spdx_expression("MIT OR Apache-2.0 AND (BSD-3-Clause OR (ISC AND Zlib))"),
            AnyOf((
                LicenseTerm("MIT"),
                AllOf((
                    LicenseTerm("Apache-2.0"),
                    AnyOf((
                        LicenseTerm("BSD-3-Clause"),
                        AllOf((LicenseTerm("ISC"), LicenseTerm("Zlib"))),
                    )),
                )),
            )),
        )

    def test_with_binds_to_the_license(self) -> None:
        self.assertEqual(
            parse_spdx_expression("GPL-2.0+ WITH Classpath-exception-2.0 AND MIT"),
            AllOf((
                LicenseTerm("GPL-2.0+", "Classpath-exception-2.0"),
                LicenseTerm("MIT"),
            )),
        )

    def test_document_license_reference(self) -> None:
        self.assertEqual(
            parse_spdx_expression("DocumentRef-vendor:LicenseRef-internal"),
            LicenseTerm("DocumentRef-vendor:LicenseRef-internal"),
        )

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT Apache-2.0",
            "MIT && Apache-2.0",
            "MIT OR",
            "OR MIT",
            "MIT AND ()",
            "(MIT",
            "MIT)",
            "MIT WITH",
            "(MIT OR ISC) WITH Classpath-exception-2.0",
            "(MIT) WITH Classpath-exception-2.0",
            "MIT WITH Classpath-exception-2.0 WITH LLVM-exception",
            "MIT OR NONE",
            "NOASSERTION",
            "MIT +",
            "MIT++",
            "LicenseRef-private+",
            "DocumentRef-vendor:MIT",
            "MIT OR(ISC)",
        ):
            with self.subTest(expression=expression):
                with self.assertRaises(SPDXExpressionError):
                    parse_spdx_expression(expression)

    def test_unknown_operator_error_location(self) -> None:
        with self.assertRaisesRegex(SPDXExpressionError, r"'XOR'.*column 5") as caught:
            parse_spdx_expression("MIT XOR ISC")
        self.assertEqual(caught.exception.position, 4)

    def test_excessive_nesting_raises_dedicated_error(self) -> None:
        with self.assertRaisesRegex(SPDXExpressionError, "nesting limit"):
            parse_spdx_expression("(" * 500 + "MIT" + ")" * 500)

class TestLicensePolicy(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = LicensePolicy(
            allowlist={"MIT", "Apache-2.0", "AGPL-3.0-only"},
            denylist={"AGPL-3.0-only"},
            copyleft_review={"GPL-3.0-only"},
        )

    def test_and_or_policy_precedence(self) -> None:
        cases = (
            ("MIT OR Apache-2.0 AND AGPL-3.0-only", DecisionStatus.ALLOW),
            ("(MIT OR Apache-2.0) AND AGPL-3.0-only", DecisionStatus.DENY),
            ("MIT AND (Unknown-License OR GPL-3.0-only)", DecisionStatus.REVIEW),
            ("GPL-3.0-only OR (AGPL-3.0-only OR MIT)", DecisionStatus.ALLOW),
            ("GPL-3.0-only AND Unknown-License", DecisionStatus.DENY),
            ("Unknown-License", DecisionStatus.DENY),
            ("mit", DecisionStatus.ALLOW),
        )
        for expression, expected in cases:
            with self.subTest(expression=expression):
                self.assertEqual(evaluate_expression(expression, self.policy).status, expected)

    def test_exception_requires_exact_approval(self) -> None:
        qualified = "GPL-2.0-only WITH Classpath-exception-2.0"
        base_only = LicensePolicy(allowlist={"GPL-2.0-only"})
        exact_only = LicensePolicy(allowlist={qualified})
        self.assertEqual(evaluate_expression(qualified, base_only).status, DecisionStatus.DENY)
        self.assertEqual(evaluate_expression(qualified, exact_only).status, DecisionStatus.ALLOW)
        self.assertEqual(
            evaluate_expression("GPL-2.0-only", exact_only).status, DecisionStatus.DENY
        )
        self.assertEqual(
            evaluate_expression("GPL-2.0-only WITH LLVM-exception", exact_only).status,
            DecisionStatus.DENY,
        )

    def test_exception_does_not_escape_base_restrictions(self) -> None:
        base = "GPL-2.0-only"
        qualified = f"{base} WITH Classpath-exception-2.0"
        policy = LicensePolicy(allowlist={qualified}, copyleft_review={base})
        self.assertEqual(evaluate_expression(qualified, policy).status, DecisionStatus.REVIEW)
        policy = LicensePolicy(
            allowlist={qualified}, denylist={base}, copyleft_review={qualified}
        )
        decision = evaluate_expression(qualified, policy)
        self.assertEqual(decision.status, DecisionStatus.DENY)
        self.assertIn("base license GPL-2.0-only explicitly denied", decision.reasons[0])

    def test_explicit_exception_denial_does_not_deny_base(self) -> None:
        qualified = "Apache-2.0 WITH LLVM-exception"
        policy = LicensePolicy(allowlist={"Apache-2.0", qualified}, denylist={qualified})
        self.assertTrue(evaluate_expression("Apache-2.0", policy).passed)
        self.assertFalse(evaluate_expression(qualified, policy).passed)

    def test_allowed_or_branch_does_not_hide_syntax_error(self) -> None:
        with self.assertRaises(SPDXExpressionError):
            evaluate_expression("MIT OR (ISC XOR Zlib)", self.policy)

    def test_inventory_reports_each_component_and_blocks_pending_review(self) -> None:
        components = (
            Component("library", "MIT", "1.0"),
            Component("library", "GPL-3.0-only", "2.0"),
            Component("restricted", "AGPL-3.0-only"),
            Component("broken", "MIT OR"),
            Component("later", "Apache-2.0"),
        )
        report = evaluate_inventory(iter(components), self.policy)
        self.assertFalse(report.passed)
        self.assertEqual(tuple(entry.component for entry in report.decisions), components)
        self.assertEqual(
            tuple(entry.status for entry in report.decisions),
            (
                DecisionStatus.ALLOW, DecisionStatus.REVIEW, DecisionStatus.DENY,
                DecisionStatus.DENY, DecisionStatus.ALLOW,
            ),
        )
        for entry, reason in zip(
            report.decisions,
            ("allowlisted", "requires copyleft review", "explicitly denied",
             "Invalid SPDX expression", "allowlisted"),
            strict=True,
        ):
            self.assertIn(reason, entry.reasons[0])
        self.assertTrue(evaluate_inventory((components[0], components[4]), self.policy).passed)
        self.assertFalse(evaluate_inventory((components[1],), self.policy).passed)

    def test_empty_policy_does_not_approve_declared_licenses(self) -> None:
        self.assertFalse(evaluate_expression("MIT", LicensePolicy()).passed)

    def test_policy_does_not_accept_boolean_rules_as_terms(self) -> None:
        with self.assertRaisesRegex(ValueError, "single license terms"):
            LicensePolicy(allowlist={"MIT OR ISC"})

if __name__ == "__main__":
    unittest.main()
