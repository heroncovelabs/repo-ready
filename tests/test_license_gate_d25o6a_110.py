import unittest

from repo_ready.license_gate_d25o6a_110 import (
    ALLOWED,
    DENIED,
    MALFORMED,
    REVIEW,
    AndExpr,
    ComponentDecision,
    LicenseRef,
    OrExpr,
    Policy,
    SpdxSyntaxError,
    WithException,
    evaluateComponents,
    evaluateLicense,
    parseSpdxExpression,
)


def _ref(identifier):
    return LicenseRef(identifier)


class TestParsing(unittest.TestCase):
    def test_single_identifier(self) -> None:
        self.assertEqual(parseSpdxExpression("MIT"), _ref("MIT"))

    def test_and_binds_tighter_than_or(self) -> None:
        # "MIT OR Apache-2.0 AND BSD-3-Clause" == MIT OR (Apache-2.0 AND BSD-3-Clause)
        node = parseSpdxExpression("MIT OR Apache-2.0 AND BSD-3-Clause")
        self.assertEqual(
            node,
            OrExpr((_ref("MIT"), AndExpr((_ref("Apache-2.0"), _ref("BSD-3-Clause"))))),
        )

    def test_parentheses_override_precedence(self) -> None:
        node = parseSpdxExpression("(MIT OR Apache-2.0) AND BSD-3-Clause")
        self.assertEqual(
            node,
            AndExpr((OrExpr((_ref("MIT"), _ref("Apache-2.0"))), _ref("BSD-3-Clause"))),
        )

    def test_nested_parentheses(self) -> None:
        node = parseSpdxExpression("((MIT))")
        self.assertEqual(node, _ref("MIT"))

    def test_with_exception_binds_to_license(self) -> None:
        node = parseSpdxExpression("GPL-2.0-only WITH Classpath-exception-2.0 OR MIT")
        self.assertEqual(
            node,
            OrExpr((WithException(_ref("GPL-2.0-only"), "Classpath-exception-2.0"), _ref("MIT"))),
        )

    def test_with_inside_parentheses(self) -> None:
        node = parseSpdxExpression("(GPL-2.0-only WITH GCC-exception-2.0) AND MIT")
        self.assertEqual(
            node,
            AndExpr((WithException(_ref("GPL-2.0-only"), "GCC-exception-2.0"), _ref("MIT"))),
        )

    def test_same_operator_chains_flatten(self) -> None:
        self.assertEqual(
            parseSpdxExpression("A AND B AND C"),
            AndExpr((_ref("A"), _ref("B"), _ref("C"))),
        )

    def test_surrounding_whitespace_is_ignored(self) -> None:
        self.assertEqual(parseSpdxExpression("  MIT  "), _ref("MIT"))


class TestSyntaxErrors(unittest.TestCase):
    def test_empty_expression_rejected(self) -> None:
        for text in ("", "   "):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parseSpdxExpression(None)  # type: ignore[arg-type]

    def test_unknown_operator_rejected(self) -> None:
        for text in ("MIT XOR GPL-2.0-only", "MIT and BSD-3-Clause", "MIT NOT BSD-3-Clause"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_dangling_operator_rejected(self) -> None:
        for text in ("MIT AND", "OR MIT", "MIT OR", "AND"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_unbalanced_parentheses_rejected(self) -> None:
        for text in ("(MIT", "MIT)", "((MIT OR BSD) AND GPL", "()"):
            with self.subTest(text=text):
                with self.assertRaises(SpdxSyntaxError):
                    parseSpdxExpression(text)

    def test_with_without_exception_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("GPL-2.0-only WITH")

    def test_with_on_compound_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("(MIT AND BSD) WITH Classpath-exception-2.0")

    def test_illegal_character_rejected(self) -> None:
        with self.assertRaises(SpdxSyntaxError):
            parseSpdxExpression("MIT; GPL")


class TestEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy(
            allowlist=frozenset({"MIT", "Apache-2.0", "BSD-3-Clause"}),
            denylist=frozenset({"AGPL-3.0-only"}),
            review=frozenset({"GPL-2.0-only"}),
        )

    def _status(self, text, policy=None):
        return evaluateLicense(parseSpdxExpression(text), policy or self.policy)

    def test_allowed_license(self) -> None:
        self.assertEqual(self._status("MIT"), ALLOWED)

    def test_denied_by_denylist(self) -> None:
        self.assertEqual(self._status("AGPL-3.0-only"), DENIED)

    def test_unlisted_license_is_denied_when_allowlist_set(self) -> None:
        self.assertEqual(self._status("WTFPL"), DENIED)

    def test_review_license(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only"), REVIEW)

    def test_empty_allowlist_allows_unlisted(self) -> None:
        open_policy = Policy()
        self.assertEqual(self._status("WTFPL", open_policy), ALLOWED)

    def test_and_needs_every_operand(self) -> None:
        self.assertEqual(self._status("MIT AND Apache-2.0"), ALLOWED)
        self.assertEqual(self._status("MIT AND AGPL-3.0-only"), DENIED)
        self.assertEqual(self._status("MIT AND GPL-2.0-only"), REVIEW)

    def test_or_needs_one_operand(self) -> None:
        self.assertEqual(self._status("AGPL-3.0-only OR MIT"), ALLOWED)
        self.assertEqual(self._status("AGPL-3.0-only OR GPL-2.0-only"), REVIEW)
        self.assertEqual(self._status("AGPL-3.0-only OR WTFPL"), DENIED)

    def test_nested_precedence_decides_result(self) -> None:
        # MIT OR (AGPL AND MIT): the OR is satisfied by MIT alone.
        self.assertEqual(self._status("MIT OR AGPL-3.0-only AND MIT"), ALLOWED)
        # (MIT OR AGPL) AND AGPL: the AND needs AGPL, which is denied.
        self.assertEqual(self._status("(MIT OR AGPL-3.0-only) AND AGPL-3.0-only"), DENIED)

    def test_with_exception_judged_by_license(self) -> None:
        self.assertEqual(self._status("GPL-2.0-only WITH Classpath-exception-2.0"), REVIEW)
        self.assertEqual(self._status("AGPL-3.0-only WITH Classpath-exception-2.0"), DENIED)

    def test_policy_lists_are_normalised(self) -> None:
        policy = Policy(allowlist=[" MIT "])
        self.assertEqual(policy.allowlist, frozenset({"MIT"}))

    def test_invalid_policy_entries_rejected(self) -> None:
        with self.assertRaises(TypeError):
            Policy(allowlist="MIT")
        with self.assertRaises(TypeError):
            Policy(denylist=[3])
        with self.assertRaises(ValueError):
            Policy(review=["  "])


class TestComponents(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = Policy(
            allowlist=frozenset({"MIT", "Apache-2.0"}),
            denylist=frozenset({"AGPL-3.0-only"}),
            review=frozenset({"GPL-2.0-only"}),
        )

    def test_one_decision_per_component_in_order(self) -> None:
        components = [
            {"name": "alpha", "license": "MIT"},
            {"name": "beta", "license": "AGPL-3.0-only"},
            {"name": "gamma", "license": "GPL-2.0-only"},
        ]
        decisions = evaluateComponents(components, self.policy)
        self.assertEqual([d.name for d in decisions], ["alpha", "beta", "gamma"])
        self.assertEqual([d.status for d in decisions], [ALLOWED, DENIED, REVIEW])

    def test_decision_fields(self) -> None:
        decisions = evaluateComponents([{"name": "beta", "license": "AGPL-3.0-only"}], self.policy)
        self.assertEqual(
            decisions,
            [
                ComponentDecision(
                    "beta",
                    "AGPL-3.0-only",
                    DENIED,
                    "license 'AGPL-3.0-only' is denied",
                )
            ],
        )

    def test_empty_inventory_gives_no_decisions(self) -> None:
        self.assertEqual(evaluateComponents([], self.policy), [])

    def test_malformed_components_are_reported(self) -> None:
        components = [
            "not-a-mapping",
            {"name": "", "license": "MIT"},
            {"name": "x", "license": None},
            {"name": "y", "license": "MIT OR"},
        ]
        decisions = evaluateComponents(components, self.policy)
        self.assertEqual([d.status for d in decisions], [MALFORMED] * 4)
        self.assertEqual(decisions[0].name, "components[0]")
        self.assertEqual(decisions[3].name, "y")
        self.assertIn("unexpected end", decisions[3].message)

    def test_non_sequence_inventory_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponents({"name": "x", "license": "MIT"}, self.policy)

    def test_non_policy_raises(self) -> None:
        with self.assertRaises(TypeError):
            evaluateComponents([], {"allowlist": ["MIT"]})  # type: ignore[arg-type]


class TestComponentDecisionDict(unittest.TestCase):
    def test_to_dict_has_every_field(self) -> None:
        decision = ComponentDecision("alpha", "MIT", ALLOWED, "license 'MIT' is allowed")
        self.assertEqual(
            decision.to_dict(),
            {
                "name": "alpha",
                "license": "MIT",
                "status": ALLOWED,
                "message": "license 'MIT' is allowed",
            },
        )


if __name__ == "__main__":
    unittest.main()
