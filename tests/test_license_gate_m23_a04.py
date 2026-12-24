import json
import unittest

from repo_ready.license_gate_m23_a04 import (
    MAX_DEPTH,
    MAX_EXPRESSION_LENGTH,
    And,
    ComponentError,
    License,
    LicenseExpressionError,
    LicensePolicy,
    LicensePolicyError,
    Or,
    evaluate_components,
    evaluate_expression,
    parse_expression,
)

CLASSPATH = "GPL-2.0-only WITH Classpath-exception-2.0"
POLICY = LicensePolicy(
    allow=["MIT", "Apache-2.0", CLASSPATH],
    deny=["AGPL-3.0-only", "GPL-2.0-only"],
    copyleft_review=["LGPL-3.0-only", "MPL-2.0"],
)
A, B, C = License("A"), License("B"), License("C")


def status(expression: str, policy: LicensePolicy = POLICY) -> str:
    return evaluate_expression(expression, policy).status


class TestParse(unittest.TestCase):
    def test_precedence_and_parentheses(self) -> None:
        self.assertEqual(parse_expression("A OR B AND C"), Or((A, And((B, C)))))
        self.assertEqual(parse_expression("A AND B OR C"), Or((And((A, B)), C)))
        self.assertEqual(parse_expression("(A OR B) AND C"), And((Or((A, B)), C)))
        self.assertEqual(parse_expression("((A))"), A)
        self.assertEqual(
            parse_expression("A and(B or(C AND A))"),
            And((A, Or((B, And((C, A)))))),
        )

    def test_terms(self) -> None:
        self.assertEqual(
            parse_expression("GPL-2.0+ WITH Bison-exception-2.2"),
            License("GPL-2.0", True, "Bison-exception-2.2"),
        )
        for text in (
            "LicenseRef-x",
            "DocumentRef-d:LicenseRef-x",
            "MIT with AdditionRef-y",
            "MIT WITH DocumentRef-d:AdditionRef-y",
            "NOASSERTION",
            "\tMIT\r\n",
        ):
            with self.subTest(text=text):
                self.assertIsInstance(parse_expression(text), License)

    def test_with_binds_tighter_than_and(self) -> None:
        self.assertEqual(
            parse_expression("A AND B WITH e"), And((A, License("B", False, "e")))
        )

    def test_syntax_errors(self) -> None:
        for text in (
            "", "   ", "AND", "or", "And", "MIT AND", "OR MIT", "MIT MIT",
            "MIT XOR ISC", "MIT And ISC", "MIT && ISC", "MIT/ISC", "MIT, ISC",
            "()", "(MIT", "MIT)", "(MIT ISC)", "MIT WITH", "MIT WITH (x)",
            "(MIT) WITH x", "MIT WITH x WITH y", "MIT WITH x+", "MIT WITH AND",
            "MIT +", "MIT++", "+", "a:b", "LicenseRef-", "LicenseRef-x+",
            "licenseref-x", "DocumentRef-d", "DocumentRef-d:MIT",
            "AdditionRef-y", "MIT WITH LicenseRef-x", "MIT\u00a0OR ISC", "MÏT",
        ):
            with self.subTest(text=text):
                with self.assertRaises(LicenseExpressionError):
                    parse_expression(text)

    def test_wrong_type(self) -> None:
        for value in (None, 1, b"MIT", ["MIT"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_expression(value)  # type: ignore[arg-type]

    def test_length_limit(self) -> None:
        parse_expression("A" * MAX_EXPRESSION_LENGTH)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("A" * (MAX_EXPRESSION_LENGTH + 1))

    def test_depth_limit(self) -> None:
        parse_expression("(" * MAX_DEPTH + "MIT" + ")" * MAX_DEPTH)
        with self.assertRaises(LicenseExpressionError):
            parse_expression("(" * (MAX_DEPTH + 1) + "MIT" + ")" * (MAX_DEPTH + 1))

    def test_depth_counts_nesting_not_groups(self) -> None:
        parse_expression(" AND ".join(["(MIT)"] * (MAX_DEPTH + 1)))


class TestEvaluate(unittest.TestCase):
    def test_leaf_statuses(self) -> None:
        self.assertEqual(status("mit"), "allow")
        self.assertEqual(status("MPL-2.0"), "review")
        self.assertEqual(status("AGPL-3.0-only"), "deny")
        self.assertEqual(status("Unheard-1.0"), "deny")

    def test_and_takes_worst_or_takes_best(self) -> None:
        self.assertEqual(status("MIT AND MPL-2.0"), "review")
        self.assertEqual(status("MPL-2.0 AND AGPL-3.0-only"), "deny")
        self.assertEqual(status("MPL-2.0 OR AGPL-3.0-only"), "review")
        self.assertEqual(status("AGPL-3.0-only OR MIT"), "allow")

    def test_nested_precedence(self) -> None:
        self.assertEqual(status("MIT OR MPL-2.0 AND AGPL-3.0-only"), "allow")
        self.assertEqual(status("(MIT OR MPL-2.0) AND AGPL-3.0-only"), "deny")
        self.assertEqual(status("MIT AND (AGPL-3.0-only OR (MPL-2.0 AND MIT))"), "review")

    def test_with_exceptions(self) -> None:
        self.assertEqual(status(CLASSPATH), "allow")
        self.assertEqual(status("GPL-2.0-only"), "deny")
        self.assertEqual(status("GPL-2.0-only WITH Other-exception"), "deny")
        self.assertEqual(status("MPL-2.0 WITH Other-exception"), "review")
        self.assertEqual(status("MIT WITH Other-exception"), "deny")

    def test_specific_deny_beats_base_allow(self) -> None:
        policy = LicensePolicy(allow=["MIT"], deny=["MIT WITH bad"])
        self.assertEqual(status("MIT+ WITH bad", policy), "deny")
        self.assertEqual(status("MIT", policy), "allow")

    def test_or_later_matching(self) -> None:
        self.assertEqual(status("MIT+"), "deny")
        self.assertEqual(status("AGPL-3.0-only+"), "deny")
        self.assertEqual(status("MPL-2.0+"), "review")
        policy = LicensePolicy(allow=["X", "Y+"], deny=["X+"])
        self.assertEqual(status("X", policy), "deny")
        self.assertEqual(status("Y+", policy), "allow")
        self.assertEqual(status("Y", policy), "deny")

    def test_list_precedence(self) -> None:
        self.assertEqual(status("X", LicensePolicy(["X"], ["X"], ["X"])), "deny")
        self.assertEqual(status("X", LicensePolicy(["X"], [], ["X"])), "review")

    def test_findings(self) -> None:
        chosen = evaluate_expression("AGPL-3.0-only OR MIT", POLICY)
        self.assertEqual([f.license for f in chosen.findings], ["MIT"])

    def test_empty_policy_denies(self) -> None:
        self.assertEqual(status("MIT", LicensePolicy()), "deny")

    def test_argument_errors(self) -> None:
        with self.assertRaises(TypeError):
            evaluate_expression("MIT", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            evaluate_expression(None, POLICY)  # type: ignore[arg-type]
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("", POLICY)
        with self.assertRaises(LicenseExpressionError):
            evaluate_expression("MIT OR", POLICY)


class TestPolicy(unittest.TestCase):
    def test_wrong_types(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            for value in ("MIT", None, {"MIT": 1}, [1], ["MIT", None]):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(TypeError):
                        LicensePolicy(**{name: value})

    def test_bad_entries(self) -> None:
        for name in ("allow", "deny", "copyleft_review"):
            for entry in ("", " ", "MIT OR ISC", "MIT AND ISC", "MIT WITH", "a b"):
                with self.subTest(name=name, entry=entry):
                    with self.assertRaises(LicensePolicyError):
                        LicensePolicy(**{name: [entry]})


class TestComponents(unittest.TestCase):
    def test_pass(self) -> None:
        report = evaluate_components(
            [{"name": "a", "version": "1.0", "license": "MIT", "extra": 1}], POLICY
        )
        self.assertTrue(report.passed)
        self.assertEqual(
            json.loads(json.dumps(report.to_dict())),
            {
                "passed": True,
                "status": "allow",
                "components": [
                    {
                        "name": "a",
                        "version": "1.0",
                        "license": "MIT",
                        "status": "allow",
                        "reason": "MIT is on the allowlist",
                    }
                ],
            },
        )

    def test_fail_keeps_order_and_explains(self) -> None:
        report = evaluate_components(
            (
                {"name": "z", "license": "AGPL-3.0-only AND MIT"},
                {"name": "m", "license": "MPL-2.0", "version": None},
                {"name": "a", "license": "MIT"},
            ),
            POLICY,
        )
        self.assertFalse(report.passed)
        self.assertEqual(report.status, "deny")
        self.assertEqual([d.name for d in report.decisions], ["z", "m", "a"])
        self.assertEqual([d.status for d in report.decisions], ["deny", "review", "allow"])
        self.assertEqual(report.decisions[0].reason, "AGPL-3.0-only is on the denylist")
        self.assertEqual(report.decisions[1].reason, "MPL-2.0 requires copyleft review")

    def test_review_does_not_pass(self) -> None:
        report = evaluate_components([{"name": "m", "license": "MPL-2.0"}], POLICY)
        self.assertEqual(report.status, "review")
        self.assertFalse(report.passed)

    def test_wrong_types(self) -> None:
        good = {"name": "a", "license": "MIT"}
        for components in (
            None,
            "MIT",
            good,
            ["MIT"],
            [{**good, "name": 1}],
            [{**good, "license": None}],
            [{**good, "version": 1}],
        ):
            with self.subTest(components=components):
                with self.assertRaises(TypeError):
                    evaluate_components(components, POLICY)
        with self.assertRaises(TypeError):
            evaluate_components([good], {})  # type: ignore[arg-type]

    def test_malformed_records(self) -> None:
        good = {"name": "a", "license": "MIT"}
        for components in (
            [],
            (),
            [{}],
            [{"name": "a"}],
            [{"license": "MIT"}],
            [{**good, "name": ""}],
            [{**good, "name": "  "}],
            [{**good, "name": "a\nb"}],
            [{**good, "version": ""}],
            [{**good, "version": "1\x00"}],
        ):
            with self.subTest(components=components):
                with self.assertRaises(ComponentError):
                    evaluate_components(components, POLICY)

    def test_bad_license_names_component_and_fails_closed(self) -> None:
        for text in ("", "MIT XOR ISC"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(LicenseExpressionError, r"component 1 \(b\)"):
                    evaluate_components(
                        [{"name": "a", "license": "MIT"}, {"name": "b", "license": text}],
                        POLICY,
                    )


if __name__ == "__main__":
    unittest.main()
