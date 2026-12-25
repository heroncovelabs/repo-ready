import unittest

from repo_ready.license_gate_d24e1_304 import (
    ALLOW,
    DENY,
    REVIEW,
    And,
    Component,
    License,
    LicenseExpressionError,
    LicensePolicy,
    Or,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

POLICY = LicensePolicy(
    allowlist=frozenset(
        {"MIT", "Apache-2.0", "BSD-3-Clause", "GPL-2.0-only WITH Classpath-exception-2.0"}
    ),
    denylist=frozenset({"AGPL-3.0-only", "SSPL-1.0"}),
    copyleft_review=frozenset({"GPL-2.0-only", "LGPL-2.1-only", "MPL-2.0"}),
)


def decide(expression: str) -> str:
    return evaluate_expression(parse_expression(expression), POLICY).decision


class TestParser(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT "), License("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR Apache-2.0 AND BSD-3-Clause"),
            Or((License("MIT"), And((License("Apache-2.0"), License("BSD-3-Clause"))))),
        )

    def test_nested_parentheses_override_precedence(self) -> None:
        node = parse_expression("((MIT OR Apache-2.0)) AND (BSD-3-Clause OR (ISC AND Zlib))")
        self.assertEqual(
            node,
            And(
                (
                    Or((License("MIT"), License("Apache-2.0"))),
                    Or((License("BSD-3-Clause"), And((License("ISC"), License("Zlib"))))),
                )
            ),
        )
        self.assertEqual(
            str(node), "(MIT OR Apache-2.0) AND (BSD-3-Clause OR ISC AND Zlib)"
        )

    def test_with_exception(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0-or-later WITH Bison-exception-2.2 OR MIT"),
            Or((License("GPL-2.0-or-later", "Bison-exception-2.2"), License("MIT"))),
        )

    def test_plus_and_license_refs(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ AND DocumentRef-spdx:LicenseRef-Custom"),
            And((License("GPL-2.0+"), License("DocumentRef-spdx:LicenseRef-Custom"))),
        )


class TestSyntaxErrors(unittest.TestCase):
    def assertRejected(self, expression: str) -> LicenseExpressionError:
        with self.assertRaises(LicenseExpressionError) as caught:
            parse_expression(expression)
        return caught.exception

    def test_malformed_expressions(self) -> None:
        for expression in (
            "",
            "   ",
            "MIT AND",
            "OR MIT",
            "(MIT OR Apache-2.0",
            "MIT OR Apache-2.0)",
            "()",
            "MIT WITH",
            "MIT WITH (Classpath-exception-2.0)",
            "MIT WITH A WITH B",
            "MIT Apache-2.0",
        ):
            with self.subTest(expression=expression):
                self.assertRejected(expression)

    def test_unknown_operators(self) -> None:
        for expression in (
            "MIT XOR Apache-2.0",
            "MIT and Apache-2.0",
            "MIT / Apache-2.0",
            "MIT & ISC",
            "MIT,ISC",
        ):
            with self.subTest(expression=expression):
                self.assertRejected(expression)

    def test_error_reports_position(self) -> None:
        error = self.assertRejected("MIT or ISC")
        self.assertEqual(error.position, 4)
        self.assertIn("unknown operator", str(error))
        self.assertIsInstance(error, ValueError)


class TestEvaluation(unittest.TestCase):
    def test_single_terms(self) -> None:
        self.assertEqual(decide("mit"), ALLOW)
        self.assertEqual(decide("MPL-2.0"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only"), DENY)
        self.assertEqual(decide("LicenseRef-Unknown"), DENY)

    def test_or_picks_best_and_picks_worst(self) -> None:
        self.assertEqual(decide("AGPL-3.0-only OR MIT"), ALLOW)
        self.assertEqual(decide("MIT AND MPL-2.0"), REVIEW)
        self.assertEqual(decide("MIT AND AGPL-3.0-only"), DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        # MIT OR (Apache-2.0 AND SSPL-1.0) -> allowed through MIT.
        self.assertEqual(decide("MIT OR Apache-2.0 AND SSPL-1.0"), ALLOW)
        # (MIT OR Apache-2.0) AND SSPL-1.0 -> denied.
        self.assertEqual(decide("(MIT OR Apache-2.0) AND SSPL-1.0"), DENY)
        self.assertEqual(decide("(SSPL-1.0 OR (MPL-2.0 AND (MIT OR ISC)))"), REVIEW)

    def test_with_exception_overrides_base_license(self) -> None:
        self.assertEqual(decide("GPL-2.0-only"), REVIEW)
        self.assertEqual(decide("GPL-2.0-only WITH Classpath-exception-2.0"), ALLOW)
        self.assertEqual(decide("GPL-2.0-only WITH LLVM-exception"), REVIEW)
        self.assertEqual(decide("AGPL-3.0-only WITH Classpath-exception-2.0"), DENY)

    def test_and_collects_reasons_of_worst_terms(self) -> None:
        verdict = evaluate_expression(
            parse_expression("MIT AND SSPL-1.0 AND AGPL-3.0-only"), POLICY
        )
        self.assertEqual(
            verdict.reasons,
            ("SSPL-1.0 is on the denylist", "AGPL-3.0-only is on the denylist"),
        )

    def test_policy_rejects_compound_entries(self) -> None:
        with self.assertRaises(ValueError):
            LicensePolicy(allowlist=frozenset({"MIT OR ISC"}))


class TestInventoryGate(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [
                Component("requests", "2.32.0", "Apache-2.0"),
                Component("click", "8.1.7", "BSD-3-Clause OR MIT"),
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.status, ALLOW)
        self.assertEqual([d.decision for d in report.decisions], [ALLOW, ALLOW])
        self.assertEqual(report.summary(), "license gate allow: 2 allow, 0 review, 0 deny")

    def test_review_inventory_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("certifi", "2024.2.2", "MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertEqual(report.status, REVIEW)
        self.assertEqual(report.decisions[0].reasons, ("MPL-2.0 requires copyleft review",))

    def test_failing_inventory_has_per_component_decisions(self) -> None:
        report = evaluate_inventory(
            [
                Component("ok", "1.0", "MIT"),
                Component("lgpl", "2.0", "LGPL-2.1-only"),
                Component("agpl", "3.0", "AGPL-3.0-only"),
                Component("broken", "0.1", "MIT XOR ISC"),
                Component("missing", "0.0", None),
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, DENY)
        decisions = {d.name: d for d in report.decisions}
        self.assertEqual(decisions["ok"].decision, ALLOW)
        self.assertEqual(decisions["lgpl"].decision, REVIEW)
        self.assertEqual(decisions["agpl"].decision, DENY)
        self.assertEqual(decisions["broken"].decision, DENY)
        self.assertTrue(decisions["broken"].reasons[0].startswith("invalid license expression"))
        self.assertEqual(decisions["missing"].reasons, ("no license declared",))
        self.assertEqual(report.summary(), "license gate deny: 1 allow, 1 review, 3 deny")

    def test_empty_inventory_passes(self) -> None:
        self.assertTrue(evaluate_inventory([], POLICY).passed)


if __name__ == "__main__":
    unittest.main()
