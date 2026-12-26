import json
import unittest

from repo_ready.license_gate_d26o7c_173 import (
    DEFAULT_COPYLEFT_REVIEW,
    MAX_NESTING_DEPTH,
    AndExpression,
    Decision,
    GateReport,
    LicenseExpressionError,
    LicensePolicy,
    LicensePolicyError,
    LicenseTerm,
    OrExpression,
    evaluate_expression,
    evaluate_inventory,
    parse_expression,
)

MIT = LicenseTerm("MIT")
ISC = LicenseTerm("ISC")
ZLIB = LicenseTerm("Zlib")

POLICY = LicensePolicy(
    allowlist=["MIT", "ISC", "Apache-2.0", "GPL-2.0-only WITH Classpath-exception-2.0"],
    denylist=["AGPL-3.0-only", "SSPL-1.0"],
)


def _decide(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).decision.value


class TestParseExpression(unittest.TestCase):
    def test_single_licenses(self) -> None:
        cases = {
            "MIT": MIT,
            " \tMIT\n": MIT,
            "GPL-2.0+": LicenseTerm("GPL-2.0", or_later=True),
            "LicenseRef-Acme.1": LicenseTerm("LicenseRef-Acme.1"),
            "DocumentRef-spdx:LicenseRef-Acme": LicenseTerm("DocumentRef-spdx:LicenseRef-Acme"),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_expression(text), expected)

    def test_and_binds_tighter_than_or(self) -> None:
        self.assertEqual(
            parse_expression("MIT OR ISC AND Zlib"),
            OrExpression((MIT, AndExpression((ISC, ZLIB)))),
        )
        self.assertEqual(
            parse_expression("MIT AND ISC OR Zlib"),
            OrExpression((AndExpression((MIT, ISC)), ZLIB)),
        )

    def test_parentheses_override_precedence(self) -> None:
        self.assertEqual(
            parse_expression("(MIT OR ISC)AND(Zlib)"),
            AndExpression((OrExpression((MIT, ISC)), ZLIB)),
        )

    def test_nested_parentheses(self) -> None:
        self.assertEqual(
            parse_expression("((MIT AND (ISC OR (Zlib))) OR ISC)"),
            OrExpression((AndExpression((MIT, OrExpression((ISC, ZLIB)))), ISC)),
        )

    def test_with_binds_to_its_license_only(self) -> None:
        gpl = LicenseTerm("GPL-2.0", or_later=True, exception="Classpath-exception-2.0")
        self.assertEqual(
            parse_expression("MIT AND GPL-2.0+ WITH Classpath-exception-2.0 OR ISC"),
            OrExpression((AndExpression((MIT, gpl)), ISC)),
        )

    def test_with_addition_ref(self) -> None:
        self.assertEqual(
            parse_expression("MIT WITH DocumentRef-x:AdditionRef-y"),
            LicenseTerm("MIT", exception="DocumentRef-x:AdditionRef-y"),
        )

    def test_lower_case_operators(self) -> None:
        self.assertEqual(
            parse_expression("MIT and ISC or Apache-2.0 with LLVM-exception"),
            parse_expression("MIT AND ISC OR Apache-2.0 WITH LLVM-exception"),
        )

    def test_str_round_trips(self) -> None:
        for text in (
            "MIT",
            "(MIT OR ISC) AND GPL-2.0+ WITH Classpath-exception-2.0",
            "MIT OR ISC AND Zlib",
        ):
            with self.subTest(text=text):
                self.assertEqual(str(parse_expression(text)), text)
        self.assertEqual(str(parse_expression("((MIT) OR (ISC AND Zlib))")), "MIT OR ISC AND Zlib")

    def test_long_chain(self) -> None:
        expression = parse_expression(" OR ".join(["MIT"] * 5000))
        self.assertIsInstance(expression, OrExpression)
        self.assertEqual(len(expression.operands), 5000)

    def test_nesting_limit(self) -> None:
        def nested(depth: int) -> str:
            return "(" * depth + "MIT" + ")" * depth

        self.assertEqual(parse_expression(nested(MAX_NESTING_DEPTH)), MIT)
        for depth in (MAX_NESTING_DEPTH + 1, 100_000):
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(LicenseExpressionError, "nested deeper") as caught:
                    parse_expression(nested(depth))
                self.assertEqual(caught.exception.position, MAX_NESTING_DEPTH)

    def test_sibling_groups_do_not_count_as_nesting(self) -> None:
        text = " AND ".join(["(MIT)"] * (MAX_NESTING_DEPTH + 1))
        self.assertIsInstance(parse_expression(text), AndExpression)


class TestSyntaxErrors(unittest.TestCase):
    def test_malformed_expressions(self) -> None:
        cases = {
            "": ("empty", 0),
            "  ": ("empty", 0),
            "()": ("expected license identifier", 1),
            "AND": ("expected license identifier", 0),
            "OR MIT": ("expected license identifier", 0),
            "MIT OR": ("expression ended", 6),
            "MIT AND OR ISC": ("expected license identifier", 8),
            "(MIT": ("missing '\\)'", 4),
            "MIT)": ("unbalanced", 3),
            "MIT (ISC)": ("expected an operator", 4),
            "MIT ISC": ("expected an operator", 4),
            "MIT WITH": ("expected exception identifier", 8),
            "MIT WITH (LLVM-exception)": ("expected exception identifier", 9),
            "MIT WITH AND": ("expected exception identifier", 9),
            "MIT WITH LLVM-exception+": ("invalid exception identifier", 9),
            "MIT WITH LicenseRef-x": ("invalid exception identifier", 9),
            "MIT WITH A WITH B": ("WITH must directly follow", 11),
            "(MIT) WITH LLVM-exception": ("WITH must directly follow", 6),
            "MIT +": ("expected an operator", 4),
            "MIT++": ("invalid license identifier", 0),
            "MIT+AND ISC": ("invalid license identifier", 0),
            "LicenseRef-": ("invalid license identifier", 0),
            "LicenseRef-x+": ("invalid license identifier", 0),
            "DocumentRef-x": ("invalid license identifier", 0),
            "AdditionRef-x": ("invalid license identifier", 0),
            "M\u0406T": ("invalid license identifier", 0),
            "MIT\u00a0OR\u00a0ISC": ("invalid license identifier", 0),
        }
        for text, (message, position) in cases.items():
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, message) as caught:
                    parse_expression(text)
                self.assertEqual(caught.exception.position, position)
                self.assertEqual(caught.exception.expression, text)

    def test_unknown_operators(self) -> None:
        for text in (
            "MIT XOR ISC",
            "(MIT XOR ISC)",
            "NOT MIT",
            "MIT && ISC",
            "MIT | ISC",
            "MIT, ISC",
            "MIT And ISC",
        ):
            with self.subTest(text=text), self.assertRaises(LicenseExpressionError):
                parse_expression(text)
        with self.assertRaisesRegex(LicenseExpressionError, "expected an operator .* 'XOR'"):
            parse_expression("MIT XOR ISC")
        with self.assertRaisesRegex(LicenseExpressionError, "invalid license identifier"):
            parse_expression("MIT/ISC")

    def test_mixed_case_operator_is_not_an_identifier(self) -> None:
        with self.assertRaisesRegex(LicenseExpressionError, "found 'And'"):
            parse_expression("MIT OR And")

    def test_placeholders_do_not_name_a_license(self) -> None:
        for text in ("NONE", "NOASSERTION", "MIT OR noassertion"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, "does not name a license"):
                    parse_expression(text)

    def test_non_string(self) -> None:
        for value in (None, 3, b"MIT"):
            with self.subTest(value=value), self.assertRaises(TypeError):
                parse_expression(value)


class TestLicensePolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for value in ("MIT", b"MIT", None, 3, {"MIT": True}, ["MIT", 3]):
            for field in ("allowlist", "denylist", "copyleft_review"):
                with self.subTest(value=value, field=field):
                    with self.assertRaisesRegex(TypeError, field):
                        LicensePolicy(**{field: value})

    def test_invalid_entries(self) -> None:
        for entry in ("", "MIT OR ISC", "MIT AND ISC", "MIT/ISC"):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(LicensePolicyError, "denylist entry"):
                    LicensePolicy(denylist=[entry])

    def test_accepts_one_shot_iterables(self) -> None:
        policy = LicensePolicy(allowlist=(item for item in ("MIT", "ISC")))
        self.assertEqual(_decide("MIT AND ISC", policy), "allow")
        self.assertEqual(_decide("MIT AND ISC", policy), "allow")


class TestEvaluateExpression(unittest.TestCase):
    def test_single_license_decisions(self) -> None:
        cases = {
            "MIT": ("allow", "MIT is on the allowlist"),
            "SSPL-1.0": ("deny", "SSPL-1.0 is on the denylist"),
            "MPL-2.0": ("review", "MPL-2.0 requires copyleft review"),
            "Made-Up-1.0": ("deny", "Made-Up-1.0 is not on any policy list"),
        }
        for text, (decision, reason) in cases.items():
            with self.subTest(text=text):
                evaluation = evaluate_expression(text, POLICY)
                self.assertEqual(evaluation.decision, decision)
                self.assertEqual(evaluation.reasons, (reason,))

    def test_operator_truth_table(self) -> None:
        licenses = {"allow": "MIT", "review": "MPL-2.0", "deny": "SSPL-1.0"}
        order = list(licenses)
        for left in order:
            for right in order:
                with self.subTest(left=left, right=right):
                    pair = (licenses[left], licenses[right])
                    ranks = (order.index(left), order.index(right))
                    self.assertEqual(_decide(" OR ".join(pair)), order[min(ranks)])
                    self.assertEqual(_decide(" AND ".join(pair)), order[max(ranks)])

    def test_nested_precedence_changes_decision(self) -> None:
        self.assertEqual(_decide("MIT OR ISC AND SSPL-1.0"), "allow")
        self.assertEqual(_decide("(MIT OR ISC) AND SSPL-1.0"), "deny")
        self.assertEqual(_decide("(MIT AND (SSPL-1.0 OR (MPL-2.0 AND ISC)))"), "review")

    def test_reasons_name_only_deciding_licenses_once(self) -> None:
        evaluation = evaluate_expression("SSPL-1.0 AND MIT AND (Foo OR SSPL-1.0)", POLICY)
        self.assertEqual(
            evaluation.reasons,
            ("SSPL-1.0 is on the denylist", "Foo is not on any policy list"),
        )

    def test_listed_exception_wins_over_base_license(self) -> None:
        self.assertEqual(_decide("GPL-2.0-only"), "review")
        self.assertEqual(_decide("GPL-2.0-only WITH Classpath-exception-2.0"), "allow")
        self.assertEqual(_decide("gpl-2.0 with classpath-EXCEPTION-2.0"), "allow")
        policy = LicensePolicy(allowlist=["MIT"], denylist=["MIT WITH AdditionRef-no-sale"])
        self.assertEqual(_decide("MIT", policy), "allow")
        self.assertEqual(_decide("MIT WITH AdditionRef-no-sale", policy), "deny")

    def test_unlisted_exception_never_relaxes_the_base_license(self) -> None:
        cases = {
            "Apache-2.0 WITH LLVM-exception": ("review", "exception is not on the allowlist"),
            "GPL-3.0-only WITH GCC-exception-3.1": ("review", "requires copyleft review"),
            "SSPL-1.0 WITH LLVM-exception": ("deny", "is on the denylist"),
            "Foo WITH LLVM-exception": ("deny", "is not on any policy list"),
        }
        for text, (decision, reason) in cases.items():
            with self.subTest(text=text):
                evaluation = evaluate_expression(text, POLICY)
                self.assertEqual(evaluation.decision, decision)
                self.assertIn(reason, evaluation.reasons[0])

    def test_strictest_list_wins(self) -> None:
        everything = LicensePolicy(["MIT"], ["MIT"], ["MIT"])
        self.assertEqual(_decide("MIT", everything), "deny")
        self.assertEqual(_decide("MIT", LicensePolicy(["MIT"], (), ["MIT"])), "review")

    def test_gnu_spellings_are_equivalent(self) -> None:
        policy = LicensePolicy(
            allowlist=["GPL-2.0+"], denylist=["GPL-3.0"], copyleft_review=()
        )
        for text in ("GPL-2.0-or-later", "GPL-2.0+", "gpl-2.0-OR-later"):
            with self.subTest(text=text):
                self.assertEqual(_decide(text, policy), "allow")
        self.assertIn("not on any", evaluate_expression("GPL-2.0", policy).reasons[0])
        self.assertIn("denylist", evaluate_expression("GPL-3.0-only", policy).reasons[0])
        self.assertEqual(_decide("AGPL-3.0"), "deny")

    def test_plus_matches_base_entry(self) -> None:
        self.assertEqual(_decide("Apache-2.0+"), "allow")
        self.assertEqual(_decide("SSPL-1.0+"), "deny")
        self.assertEqual(_decide("Zlib", LicensePolicy(allowlist=["Zlib+"])), "deny")

    def test_default_copyleft_review(self) -> None:
        for spdx in DEFAULT_COPYLEFT_REVIEW:
            with self.subTest(spdx=spdx):
                self.assertEqual(_decide(spdx, LicensePolicy()), "review")
        self.assertEqual(_decide("MPL-2.0", LicensePolicy(copyleft_review=())), "deny")

    def test_errors(self) -> None:
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)
        with self.assertRaisesRegex(TypeError, "policy must be a LicensePolicy"):
            evaluate_expression("MIT", {"allowlist": ["MIT"]})


class TestEvaluateInventory(unittest.TestCase):
    def test_all_allowed_passes(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "b", "version": "1.0", "license": "MIT OR SSPL-1.0"},
                {"name": "a", "version": "2.0", "license": "Apache-2.0"},
            ],
            POLICY,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.decision, Decision.ALLOW)
        self.assertEqual([item.name for item in report.components], ["a", "b"])

    def test_denied_component_fails(self) -> None:
        report = evaluate_inventory(
            [
                {"name": "bad", "license": "MIT AND SSPL-1.0"},
                {"name": "copyleft", "license": "MPL-2.0"},
                {"name": "good", "license": "MIT"},
            ],
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.decision, Decision.DENY)
        self.assertEqual(
            [(item.name, item.decision.value) for item in report.components],
            [("bad", "deny"), ("copyleft", "review"), ("good", "allow")],
        )

    def test_pending_review_does_not_pass(self) -> None:
        report = evaluate_inventory([{"name": "x", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.decision, Decision.REVIEW)
        self.assertFalse(report.passed)

    def test_missing_or_malformed_license_is_denied(self) -> None:
        cases = (
            ({}, "no license declared"),
            ({"license": None}, "no license declared"),
            ({"license": "  "}, "no license declared"),
            ({"license": "MIT XOR ISC"}, "invalid license expression: expected an operator"),
            ({"license": "NOASSERTION"}, "invalid license expression"),
        )
        for fields, reason in cases:
            with self.subTest(fields=fields):
                report = evaluate_inventory(
                    [{"name": "x", **fields}, {"name": "y", "license": "MIT"}], POLICY
                )
                self.assertFalse(report.passed)
                self.assertEqual(report.components[0].decision, Decision.DENY)
                self.assertIn(reason, report.components[0].reasons[0])
                self.assertEqual(report.components[1].decision, Decision.ALLOW)

    def test_empty_inventory_passes(self) -> None:
        report = evaluate_inventory([], POLICY)
        self.assertEqual(report, GateReport(()))
        self.assertTrue(report.passed)
        self.assertEqual(report.to_dict()["counts"], {"allow": 0, "review": 0, "deny": 0})

    def test_to_dict_is_json_ready_and_order_independent(self) -> None:
        inventory = [
            {"name": " caf\u00e9 ", "version": "1", "license": " MIT ", "purl": "ignored"},
            {"name": "app", "version": "2", "license": "MPL-2.0"},
            {"name": "app", "version": "1", "license": "Foo"},
        ]
        data = evaluate_inventory(inventory, POLICY).to_dict()
        self.assertEqual(data, evaluate_inventory(reversed(inventory), POLICY).to_dict())
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(
            data,
            {
                "passed": False,
                "decision": "deny",
                "counts": {"allow": 1, "review": 1, "deny": 1},
                "components": [
                    {
                        "name": "app",
                        "version": "1",
                        "license": "Foo",
                        "decision": "deny",
                        "reasons": ["Foo is not on any policy list"],
                    },
                    {
                        "name": "app",
                        "version": "2",
                        "license": "MPL-2.0",
                        "decision": "review",
                        "reasons": ["MPL-2.0 requires copyleft review"],
                    },
                    {
                        "name": "caf\u00e9",
                        "version": "1",
                        "license": "MIT",
                        "decision": "allow",
                        "reasons": ["MIT is on the allowlist"],
                    },
                ],
            },
        )

    def test_invalid_arguments(self) -> None:
        for components in ("MIT", b"MIT", None, {"name": "x"}, ["x"]):
            with self.subTest(components=components), self.assertRaises(TypeError):
                evaluate_inventory(components, POLICY)
        with self.assertRaisesRegex(TypeError, "policy must be a LicensePolicy"):
            evaluate_inventory([], None)

    def test_invalid_component_fields(self) -> None:
        for record in ({}, {"name": " "}, {"name": 3}):
            with self.subTest(record=record), self.assertRaises(ValueError):
                evaluate_inventory([record], POLICY)
        for field in ("version", "license"):
            with self.subTest(field=field), self.assertRaisesRegex(TypeError, f"x: {field}"):
                evaluate_inventory([{"name": "x", field: 3}], POLICY)


if __name__ == "__main__":
    unittest.main()
