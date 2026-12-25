import itertools
import json
import unittest

from repo_ready.license_gate_d25o5_034 import (
    DEFAULT_POLICY,
    MAX_NESTING_DEPTH,
    Component,
    CompoundExpression,
    Decision,
    LicenseExpressionError,
    LicenseGateError,
    LicenseInventoryError,
    LicensePolicy,
    LicensePolicyError,
    LicenseTerm,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")

POLICY = LicensePolicy(
    allowlist=("MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"),
    denylist=("SSPL-1.0", "GPL-2.0-only"),
    copyleft_review=("MPL-2.0", "LGPL-3.0-only"),
)


def decide(expression: str, policy: LicensePolicy = POLICY) -> Decision:
    return evaluate_expression(expression, policy).decision


class TestParseExpression(unittest.TestCase):
    def test_single_license(self) -> None:
        self.assertEqual(parse_expression("  MIT\t"), MIT)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            CompoundExpression("OR", (MIT, CompoundExpression("AND", (ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            CompoundExpression("OR", (CompoundExpression("AND", (MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC)AND(Zlib)"),
            CompoundExpression("AND", (CompoundExpression("OR", (MIT, ISC)), ZLIB)),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR Zlib)))"),
            CompoundExpression("AND", (MIT, CompoundExpression("OR", (ISC, ZLIB)))),
        )

    def test_with_binds_tightest(self) -> None:
        self.assertEqual(
            parse_expression("MIT AND Apache-2.0 WITH LLVM-exception"),
            CompoundExpression(
                "AND", (MIT, LicenseTerm("Apache-2.0", exception="LLVM-exception"))
            ),
        )

    def test_lowercase_operators(self) -> None:
        self.assertEqual(
            parse_expression("MIT or ISC and Zlib with foo"),
            parse_expression("MIT OR ISC AND Zlib WITH foo"),
        )

    def test_or_later_and_license_refs(self) -> None:
        self.assertEqual(parse_expression("MPL-2.0+"), LicenseTerm("MPL-2.0", or_later=True))
        for text in ("LicenseRef-Acme.1", "DocumentRef-tool:LicenseRef-Acme"):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), LicenseTerm(text))

    def test_deprecated_gnu_ids_are_normalised(self) -> None:
        for text, expected in (
            ("GPL-2.0", "GPL-2.0-only"),
            ("gpl-2.0+", "GPL-2.0-or-later"),
            ("LGPL-3.0-ONLY", "LGPL-3.0-only"),
            ("AGPL-3.0-or-later", "AGPL-3.0-or-later"),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), LicenseTerm(expected))

    def test_str_round_trips_with_minimal_parentheses(self) -> None:
        for text, expected in (
            ("((MIT))", "MIT"),
            ("(MIT AND ISC) OR Zlib", "MIT AND ISC OR Zlib"),
            ("(MIT OR ISC) AND MPL-2.0+ with foo", "(MIT OR ISC) AND MPL-2.0+ WITH foo"),
        ):
            with self.subTest(text=text):
                node = parse_expression(text)
                self.assertEqual(str(node), expected)
                self.assertEqual(parse_expression(expected), node)

    def test_long_flat_expression(self) -> None:
        node = parse_expression(" OR ".join(["MIT"] * 5000))
        self.assertEqual(len(node.operands), 5000)

    def test_nesting_limit(self) -> None:
        depth = MAX_NESTING_DEPTH
        self.assertEqual(parse_expression("(" * depth + "MIT" + ")" * depth), MIT)
        for levels in (depth + 1, 100_000):
            with self.subTest(levels=levels):
                with self.assertRaisesRegex(LicenseExpressionError, "nested deeper"):
                    parse_expression("(" * levels + "MIT" + ")" * levels)

    def test_sibling_groups_do_not_accumulate_depth(self) -> None:
        text = " AND ".join(["(MIT)"] * (MAX_NESTING_DEPTH + 1))
        self.assertEqual(len(parse_expression(text).operands), MAX_NESTING_DEPTH + 1)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions(self) -> None:
        for text, message, position in (
            ("", "empty license expression", 0),
            (" \t", "empty license expression", 2),
            ("MIT AND", "found end of expression", 7),
            ("OR MIT", "expected a license identifier, found 'OR'", 0),
            ("MIT AND OR ISC", "found 'OR'", 8),
            ("()", r"found '\)'", 1),
            ("(MIT", r"missing '\)'", 4),
            ("(MIT ISC)", "expected an operator or", 5),
            ("MIT)", r"unbalanced '\)'", 3),
            ("MIT (ISC)", r"expected an operator before '\('", 4),
            ("MIT WITH", "expected an exception identifier", 8),
            ("MIT WITH (foo)", "expected an exception identifier", 9),
            ("MIT WITH AND", "expected an exception identifier", 9),
            ("MIT WITH foo+", "invalid exception identifier", 9),
            ("MIT WITH foo WITH bar", "'WITH' must directly follow", 13),
            ("(MIT OR ISC) WITH foo", "'WITH' must directly follow", 13),
            ("((MIT) WITH foo)", "'WITH' must directly follow", 7),
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, message) as caught:
                    parse_expression(text)
                self.assertEqual(caught.exception.expression, text)
                self.assertEqual(caught.exception.position, position)

    def test_unknown_operators(self) -> None:
        for operator in ("XOR", "NOT", "And", "&&", "|", "/", ",", "ISC"):
            with self.subTest(operator=operator):
                with self.assertRaisesRegex(LicenseExpressionError, "unknown operator") as caught:
                    parse_expression(f"MIT {operator} ISC")
                self.assertEqual(caught.exception.position, 4)

    def test_invalid_identifiers(self) -> None:
        for text in (
            "MIT/ISC",
            "MIT,",
            "+",
            "MIT++",
            "-MIT",
            "MÎT",
            "MIT\u00a0OR\u00a0ISC",
            "GPL-2.0-only+",
            "GPL-2.0-or-later+",
            "LicenseRef-",
            "LicenseRef-Acme+",
            "DocumentRef-tool",
            "DocumentRef-tool:MIT",
        ):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "invalid license identifier"):
                    parse_expression(text)

    def test_reserved_words_are_not_licenses(self) -> None:
        for text in ("NONE", "noassertion", "MIT OR NOASSERTION"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "does not declare a license"):
                    parse_expression(text)
        with self.assertRaisesRegex(LicenseExpressionError, "found 'And'"):
            parse_expression("MIT AND And")

    def test_non_string_expression(self) -> None:
        for value in (None, 1, ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaisesRegex(TypeError, "expression must be a string"):
                    parse_expression(value)

    def test_evaluation_raises_even_if_another_operand_is_allowed(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR (ISC", POLICY)

    def test_errors_share_a_base_class(self) -> None:
        for error in (LicenseExpressionError, LicensePolicyError, LicenseInventoryError):
            with self.subTest(error=error):
                self.assertTrue(issubclass(error, LicenseGateError))
        self.assertTrue(issubclass(LicenseGateError, ValueError))


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_per_list(self) -> None:
        for text, expected in (
            ("MIT", (Decision.ALLOW, "MIT is on the allowlist")),
            ("mpl-2.0", (Decision.REVIEW, "MPL-2.0 is on the copyleft-review list")),
            ("SSPL-1.0", (Decision.DENY, "SSPL-1.0 is on the denylist")),
            ("Unheard-1.0", (Decision.DENY, "Unheard-1.0 is not covered by the policy")),
        ):
            with self.subTest(text=text):
                result = evaluate_expression(text, POLICY)
                self.assertEqual((result.decision, *result.reasons), expected)

    def test_operator_truth_table(self) -> None:
        licenses = {
            "MIT": Decision.ALLOW,
            "MPL-2.0": Decision.REVIEW,
            "SSPL-1.0": Decision.DENY,
        }
        for left, right in itertools.product(licenses, repeat=2):
            severities = (licenses[left].severity, licenses[right].severity)
            with self.subTest(left=left, right=right):
                self.assertEqual(decide(f"{left} OR {right}").severity, min(severities))
                self.assertEqual(decide(f"{left} AND {right}").severity, max(severities))

    def test_precedence_changes_the_decision(self) -> None:
        self.assertIs(decide("MIT OR ISC AND SSPL-1.0"), Decision.ALLOW)
        self.assertIs(decide("(MIT OR ISC) AND SSPL-1.0"), Decision.DENY)
        self.assertIs(decide("SSPL-1.0 AND ISC OR MIT"), Decision.ALLOW)
        self.assertIs(decide("SSPL-1.0 AND (ISC OR MIT)"), Decision.DENY)

    def test_deeply_nested_groups(self) -> None:
        self.assertIs(
            decide("(MIT AND (SSPL-1.0 OR (MPL-2.0 AND (ISC OR SSPL-1.0))))"), Decision.REVIEW
        )

    def test_reasons_name_only_the_deciding_licenses(self) -> None:
        for text, expected in (
            ("SSPL-1.0 OR MIT OR ISC", ("MIT is on the allowlist",)),
            ("MIT AND MPL-2.0 AND MPL-2.0", ("MPL-2.0 is on the copyleft-review list",)),
            (
                "SSPL-1.0 OR Foo",
                ("SSPL-1.0 is on the denylist", "Foo is not covered by the policy"),
            ),
        ):
            with self.subTest(text=text):
                self.assertEqual(evaluate_expression(text, POLICY).reasons, expected)

    def test_accepts_a_parsed_expression(self) -> None:
        text = "MIT AND MPL-2.0"
        self.assertEqual(
            evaluate_expression(parse_expression(text), POLICY), evaluate_expression(text, POLICY)
        )
        self.assertEqual(evaluate_expression(MIT, POLICY), evaluate_expression("MIT", POLICY))

    def test_exact_exception_entry_beats_bare_license(self) -> None:
        self.assertIs(decide("GPL-2.0-only"), Decision.DENY)
        self.assertIs(decide("GPL-2.0-only WITH Classpath-exception-2.0"), Decision.ALLOW)
        self.assertIs(decide("GPL-2.0 with classpath-EXCEPTION-2.0"), Decision.ALLOW)

    def test_exact_exception_entry_can_be_stricter(self) -> None:
        policy = LicensePolicy(allowlist=["MIT"], denylist=["MIT WITH foo"])
        self.assertIs(decide("MIT", policy), Decision.ALLOW)
        self.assertIs(decide("MIT WITH foo", policy), Decision.DENY)

    def test_unlisted_exception_never_loosens_the_decision(self) -> None:
        self.assertIs(decide("GPL-2.0-only WITH GCC-exception-3.1"), Decision.DENY)
        self.assertIs(decide("LGPL-3.0-only WITH foo"), Decision.REVIEW)
        self.assertIs(decide("Unheard-1.0 WITH foo"), Decision.DENY)
        result = evaluate_expression("Apache-2.0 WITH foo", POLICY)
        self.assertIs(result.decision, Decision.REVIEW)
        self.assertEqual(
            result.reasons,
            ("Apache-2.0 is on the allowlist, but exception foo is not covered by the policy",),
        )

    def test_exception_entry_does_not_cover_the_bare_license(self) -> None:
        policy = LicensePolicy(allowlist=["MIT WITH foo"])
        self.assertIs(decide("MIT", policy), Decision.DENY)

    def test_or_later_falls_back_to_the_bare_entry(self) -> None:
        self.assertIs(decide("MPL-2.0+"), Decision.REVIEW)
        self.assertIs(decide("SSPL-1.0+"), Decision.DENY)
        self.assertIs(decide("MPL-2.0+", LicensePolicy(allowlist=["MPL-2.0+"])), Decision.ALLOW)
        self.assertIs(decide("MPL-2.0", LicensePolicy(allowlist=["MPL-2.0+"])), Decision.DENY)


class TestLicensePolicy(unittest.TestCase):
    def test_most_restrictive_list_wins(self) -> None:
        self.assertIs(
            decide("MIT", LicensePolicy(["MIT"], ["mit"], ["MIT"])), Decision.DENY
        )
        self.assertIs(
            decide("MIT", LicensePolicy(["MIT"], copyleft_review=["MIT"])), Decision.REVIEW
        )

    def test_empty_policy_denies_everything(self) -> None:
        self.assertIs(decide("MIT", LicensePolicy()), Decision.DENY)

    def test_default_policy(self) -> None:
        for text, expected in (
            ("MIT", Decision.ALLOW),
            ("Apache-2.0 WITH LLVM-exception", Decision.ALLOW),
            ("GPL-3.0+", Decision.REVIEW),
            ("SSPL-1.0", Decision.DENY),
            ("LicenseRef-Proprietary", Decision.DENY),
        ):
            with self.subTest(text=text):
                self.assertIs(evaluate_expression(text).decision, expected)

    def test_entries_are_normalised(self) -> None:
        policy = LicensePolicy(allowlist=iter(["MIT", "GPL-2.0", "ISC", "mit"]))
        self.assertEqual(policy.allowlist, ("GPL-2.0-only", "ISC", "MIT"))
        self.assertEqual(policy, LicensePolicy(["ISC", "GPL-2.0-only", "MIT"]))

    def test_from_mapping(self) -> None:
        policy = LicensePolicy.from_mapping(
            {"allowlist": ["MIT"], "denylist": ["ISC"], "copyleft_review": ["MPL-2.0"]}
        )
        self.assertEqual(policy, LicensePolicy(["MIT"], ["ISC"], ["MPL-2.0"]))
        self.assertEqual(LicensePolicy.from_mapping({}), LicensePolicy())

    def test_from_mapping_errors(self) -> None:
        with self.assertRaisesRegex(LicensePolicyError, "policy must be a mapping, got list"):
            LicensePolicy.from_mapping(["MIT"])
        with self.assertRaisesRegex(LicensePolicyError, "unknown policy keys: 'denylst', 1"):
            LicensePolicy.from_mapping({"denylst": ["MIT"], 1: []})

    def test_invalid_lists(self) -> None:
        for value in ("MIT", b"MIT", {"MIT": True}, None, 3):
            for name in ("allowlist", "denylist", "copyleft_review"):
                with self.subTest(value=value, name=name):
                    with self.assertRaisesRegex(LicensePolicyError, f"{name} must be a collection"):
                        LicensePolicy(**{name: value})

    def test_invalid_entries(self) -> None:
        for entry, message in (
            (1, "denylist entries must be strings, got int"),
            ("", "invalid denylist entry: empty license expression"),
            ("MIT &", "invalid denylist entry: unknown operator '&'"),
            ("MIT OR ISC", "denylist entry must name a single license: 'MIT OR ISC'"),
        ):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(LicensePolicyError, message):
                    LicensePolicy(denylist=[entry])


class TestEvaluateInventory(unittest.TestCase):
    def test_passing_inventory(self) -> None:
        report = evaluate_inventory(
            [{"name": "a", "version": "1", "license": "MIT"}, Component("b", "2", "GPL-2.0 OR ISC")],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertIs(report.decision, Decision.ALLOW)

    def test_denied_component_fails_the_gate(self) -> None:
        report = evaluate_inventory(
            [Component("a", "1", "MIT"), Component("b", "1", "SSPL-1.0"), Component("c", "1", "MPL-2.0")],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.DENY)
        self.assertEqual(
            [(item.component.name, item.decision) for item in report.decisions],
            [("a", Decision.ALLOW), ("b", Decision.DENY), ("c", Decision.REVIEW)],
        )
        self.assertEqual([d.component.name for d in report.with_decision(Decision.DENY)], ["b"])

    def test_copyleft_review_does_not_pass(self) -> None:
        report = evaluate_inventory([Component("a", "1", "MIT AND MPL-2.0")], POLICY)
        self.assertFalse(report.passed)
        self.assertIs(report.decision, Decision.REVIEW)

    def test_missing_license_is_denied(self) -> None:
        for record in ({"name": "a"}, {"name": "a", "license": None}, {"name": "a", "license": " "}):
            with self.subTest(record=record):
                (item,) = evaluate_inventory([record], POLICY).decisions
                self.assertIs(item.decision, Decision.DENY)
                self.assertEqual(item.reasons, ("no license declared",))

    def test_malformed_license_is_denied_without_hiding_others(self) -> None:
        report = evaluate_inventory(
            [Component("bad", "1", "MIT XOR ISC"), Component("good", "1", "MIT")], POLICY
        )
        bad, good = report.decisions
        self.assertFalse(report.passed)
        self.assertIs(bad.decision, Decision.DENY)
        self.assertEqual(
            bad.reasons,
            (
                "malformed license expression: unknown operator 'XOR' "
                "at position 4 in 'MIT XOR ISC'",
            ),
        )
        self.assertIs(good.decision, Decision.ALLOW)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([])
        self.assertTrue(report.passed)
        self.assertEqual(
            report.to_dict(),
            {
                "passed": True,
                "decision": "allow",
                "totals": {"allow": 0, "review": 0, "deny": 0},
                "components": [],
            },
        )

    def test_report_is_independent_of_input_order(self) -> None:
        components = [
            Component("b", "1", "MIT"),
            Component("B", "1", "MIT"),
            Component("a", "2", "MIT"),
            Component("a", "1", "MIT"),
            Component("a", "1", None),
            Component("é", "1", "MIT"),
        ]
        expected = evaluate_inventory(components, POLICY)
        self.assertEqual(
            [(d.component.name, d.component.version, d.component.license) for d in expected.decisions],
            [
                ("a", "1", None),
                ("a", "1", "MIT"),
                ("a", "2", "MIT"),
                ("B", "1", "MIT"),
                ("b", "1", "MIT"),
                ("é", "1", "MIT"),
            ],
        )
        self.assertEqual(evaluate_inventory(reversed(components), POLICY), expected)

    def test_to_dict_is_json_ready(self) -> None:
        report = evaluate_inventory([{"name": "a", "license": "MPL-2.0", "purl": "pkg:a"}], POLICY)
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "passed": False,
                "decision": "review",
                "totals": {"allow": 0, "review": 1, "deny": 0},
                "components": [
                    {
                        "name": "a",
                        "version": "",
                        "license": "MPL-2.0",
                        "decision": "review",
                        "reasons": ["MPL-2.0 is on the copyleft-review list"],
                    }
                ],
            },
        )

    def test_large_inventory_uses_the_default_policy(self) -> None:
        report = evaluate_inventory(Component(f"p{i}", "1", "MIT") for i in range(2000))
        self.assertTrue(report.passed)
        self.assertEqual(report, evaluate_inventory([d.component for d in report.decisions], DEFAULT_POLICY))
        self.assertEqual(report.to_dict()["totals"]["allow"], 2000)

    def test_invalid_inventories(self) -> None:
        for value in ("MIT", b"MIT", {"name": "a"}, None, 3):
            with self.subTest(value=value):
                with self.assertRaisesRegex(LicenseInventoryError, "inventory must be a collection"):
                    evaluate_inventory(value)

    def test_invalid_components(self) -> None:
        for record, message in (
            ("a", "component must be a mapping, got str"),
            ({}, "'name' must be a non-empty string"),
            ({"name": "  "}, "'name' must be a non-empty string"),
            ({"name": 1}, "'name' must be a non-empty string"),
            ({"name": "a", "version": 1}, "a: 'version' must be a string"),
            ({"name": "a", "license": ["MIT"]}, "a: 'license' must be a string or null"),
        ):
            with self.subTest(record=record):
                with self.assertRaisesRegex(LicenseInventoryError, message):
                    evaluate_inventory([record])


if __name__ == "__main__":
    unittest.main()
