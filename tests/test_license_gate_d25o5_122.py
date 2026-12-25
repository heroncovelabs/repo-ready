import unittest

from repo_ready.license_gate_d25o5_122 import (
    ALLOW,
    DENY,
    REVIEW,
    ComponentDecision,
    LicenseAnd,
    LicenseLeaf,
    LicenseOr,
    LicenseWith,
    SpdxSyntaxError,
    evaluate_component,
    evaluate_inventory,
    license_ids,
    parse_spdx,
)

ALLOWLIST = ["MIT", "Apache-2.0", "BSD-3-Clause"]
DENYLIST = ["AGPL-3.0-only"]
COPYLEFT = ["GPL-2.0-only", "GPL-3.0-only"]


def _decide(expression):
    return evaluate_component("pkg", expression, ALLOWLIST, DENYLIST, COPYLEFT)


class TestParsing(unittest.TestCase):
    def test_single_id(self) -> None:
        self.assertEqual(parse_spdx("MIT"), LicenseLeaf("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        tree = parse_spdx("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            tree,
            LicenseOr(
                (
                    LicenseLeaf("MIT"),
                    LicenseAnd((LicenseLeaf("Apache-2.0"), LicenseLeaf("BSD-3-Clause"))),
                )
            ),
        )

    def test_parentheses_override_precedence(self) -> None:
        tree = parse_spdx("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            tree,
            LicenseAnd(
                (
                    LicenseOr((LicenseLeaf("MIT"), LicenseLeaf("Apache-2.0"))),
                    LicenseLeaf("BSD-3-Clause"),
                )
            ),
        )

    def test_nested_parentheses(self) -> None:
        tree = parse_spdx("((MIT))")
        self.assertEqual(tree, LicenseLeaf("MIT"))

    def test_with_exception_binds_to_its_license(self) -> None:
        tree = parse_spdx("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            tree,
            LicenseOr(
                (
                    LicenseWith(LicenseLeaf("GPL-2.0-only"), "Classpath-exception-2.0"),
                    LicenseLeaf("MIT"),
                )
            ),
        )

    def test_with_inside_and(self) -> None:
        tree = parse_spdx("MIT AND GPL-2.0-only WITH GCC-exception-3.1")
        self.assertEqual(
            tree,
            LicenseAnd(
                (
                    LicenseLeaf("MIT"),
                    LicenseWith(LicenseLeaf("GPL-2.0-only"), "GCC-exception-3.1"),
                )
            ),
        )

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parse_spdx("  MIT  "), LicenseLeaf("MIT"))

    def test_license_ids_in_order_without_duplicates(self) -> None:
        tree = parse_spdx("MIT AND (GPL-2.0-only WITH X-exception OR MIT)")
        self.assertEqual(license_ids(tree), ("MIT", "GPL-2.0-only"))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_and_blank_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)

    def test_non_string_rejected(self) -> None:
        for value in (None, 3, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(value)

    def test_unbalanced_parentheses(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD-3-Clause)", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)

    def test_dangling_operators(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND", "MIT AND OR BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR BSD-3-Clause", "MIT and BSD-3-Clause", "MIT NOT Apache-2.0"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)

    def test_with_without_exception_rejected(self) -> None:
        for text in ("GPL-2.0-only WITH", "GPL-2.0-only WITH (X)", "GPL-2.0-only WITH AND MIT"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)

    def test_stray_characters_rejected(self) -> None:
        for text in ("MIT; BSD", "MIT & BSD", "MIT,BSD"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parse_spdx(text)


class TestPolicyDecisions(unittest.TestCase):
    def test_allowed_license_passes(self) -> None:
        result = _decide("MIT")
        self.assertEqual(result, ComponentDecision("pkg", "MIT", ALLOW, ()))

    def test_or_with_one_allowed_branch_passes(self) -> None:
        result = _decide("GPL-3.0-only OR MIT")
        self.assertEqual(result.decision, ALLOW)
        self.assertEqual(result.reasons, ("GPL-3.0-only",))

    def test_and_with_copyleft_needs_review(self) -> None:
        result = _decide("MIT AND GPL-2.0-only")
        self.assertEqual(result.decision, REVIEW)
        self.assertEqual(result.reasons, ("GPL-2.0-only",))

    def test_and_with_denied_branch_is_denied(self) -> None:
        result = _decide("MIT AND AGPL-3.0-only")
        self.assertEqual(result, ComponentDecision("pkg", "MIT AND AGPL-3.0-only", DENY, ("AGPL-3.0-only",)))

    def test_or_of_only_denied_branches_is_denied(self) -> None:
        self.assertEqual(_decide("AGPL-3.0-only OR AGPL-3.0-only").decision, DENY)

    def test_or_prefers_allowed_over_denied(self) -> None:
        result = _decide("AGPL-3.0-only OR GPL-2.0-only")
        self.assertEqual(result.decision, REVIEW)

    def test_unlisted_license_needs_review(self) -> None:
        result = _decide("WTFPL")
        self.assertEqual(result, ComponentDecision("pkg", "WTFPL", REVIEW, ("WTFPL",)))

    def test_deny_wins_when_listed_in_both(self) -> None:
        result = evaluate_component("pkg", "MIT", ["MIT"], ["MIT"], [])
        self.assertEqual(result.decision, DENY)

    def test_with_exception_judged_by_base_license(self) -> None:
        self.assertEqual(_decide("MIT WITH Some-exception").decision, ALLOW)
        self.assertEqual(_decide("AGPL-3.0-only WITH Some-exception").decision, DENY)

    def test_nested_precedence_changes_outcome(self) -> None:
        # (MIT OR GPL) AND AGPL: the AND forces the denied branch in.
        self.assertEqual(_decide("(MIT OR GPL-2.0-only) AND AGPL-3.0-only").decision, DENY)
        # MIT OR (GPL AND AGPL): the OR keeps the allowed MIT branch.
        self.assertEqual(_decide("MIT OR GPL-2.0-only AND AGPL-3.0-only").decision, ALLOW)

    def test_syntax_error_propagates(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            _decide("MIT AND")

    def test_invalid_policy_entries_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_component("pkg", "MIT", ["  "], [], [])
        with self.assertRaises(TypeError):
            evaluate_component("pkg", "MIT", "MIT", [], [])

    def test_blank_name_rejected(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_component(" ", "MIT", ALLOWLIST, DENYLIST, COPYLEFT)


class TestInventory(unittest.TestCase):
    def test_inventory_keeps_order_and_decisions(self) -> None:
        components = [
            {"name": "a", "expression": "MIT"},
            {"name": "b", "expression": "AGPL-3.0-only"},
            {"name": "c", "expression": "MIT AND GPL-2.0-only"},
        ]
        results = evaluate_inventory(components, ALLOWLIST, DENYLIST, COPYLEFT)
        self.assertEqual([r.name for r in results], ["a", "b", "c"])
        self.assertEqual([r.decision for r in results], [ALLOW, DENY, REVIEW])

    def test_empty_inventory(self) -> None:
        self.assertEqual(evaluate_inventory([], ALLOWLIST, DENYLIST, COPYLEFT), [])

    def test_inventory_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_inventory({"name": "a"}, ALLOWLIST, DENYLIST, COPYLEFT)

    def test_inventory_rejects_bad_component(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_inventory(["MIT"], ALLOWLIST, DENYLIST, COPYLEFT)
        with self.assertRaises(ValueError):
            evaluate_inventory([{"name": "", "expression": "MIT"}], ALLOWLIST, DENYLIST, COPYLEFT)

    def test_inventory_syntax_error_propagates(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            evaluate_inventory([{"name": "a", "expression": "MIT OR"}], ALLOWLIST, DENYLIST, COPYLEFT)

    def test_decision_to_dict(self) -> None:
        result = _decide("MIT AND GPL-2.0-only")
        self.assertEqual(
            result.to_dict(),
            {"name": "pkg", "expression": "MIT AND GPL-2.0-only", "decision": REVIEW, "reasons": ["GPL-2.0-only"]},
        )


if __name__ == "__main__":
    unittest.main()
