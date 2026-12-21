import math
import unittest

from repo_ready.ontology_decision_decay_scorer import (
    DecisionRule,
    ScoredRule,
    decayed_confidence,
    override_rate,
    render_ranking_markdown,
    score_rules,
)


def rule(**overrides: object) -> DecisionRule:
    values: dict[str, object] = {
        "rule_id": "layering.no-ui-to-db",
        "repo_kind": "public repo",
        "confidence": 0.8,
        "decided_day": 0,
        "applications": 10,
        "overrides": 0,
    }
    values.update(overrides)
    return DecisionRule(**values)


class TestDecayedConfidence(unittest.TestCase):
    def test_no_decay_at_age_zero(self) -> None:
        self.assertEqual(decayed_confidence(0.9, 0, 30), 0.9)

    def test_halves_each_half_life(self) -> None:
        self.assertAlmostEqual(decayed_confidence(0.8, 30, 30), 0.4)
        self.assertAlmostEqual(decayed_confidence(0.8, 60, 30), 0.2)

    def test_matches_exponential_formula(self) -> None:
        expected = 0.7 * math.exp(-math.log(2) * 45 / 90)
        self.assertAlmostEqual(decayed_confidence(0.7, 45, 90), expected)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            decayed_confidence(1.5, 0, 30)
        with self.assertRaises(ValueError):
            decayed_confidence(0.5, -1, 30)
        with self.assertRaises(ValueError):
            decayed_confidence(0.5, 1, 0)
        with self.assertRaises(ValueError):
            decayed_confidence(float("nan"), 1, 30)
        with self.assertRaises(TypeError):
            decayed_confidence(0.5, 1.5, 30)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decayed_confidence(True, 1, 30)  # type: ignore[arg-type]


class TestOverrideRate(unittest.TestCase):
    def test_zero_when_never_applied(self) -> None:
        self.assertEqual(override_rate(0, 0), 0.0)

    def test_fraction_of_applications(self) -> None:
        self.assertEqual(override_rate(8, 2), 0.25)

    def test_rejects_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            override_rate(2, 3)
        with self.assertRaises(ValueError):
            override_rate(-1, 0)
        with self.assertRaises(TypeError):
            override_rate("4", 1)  # type: ignore[arg-type]


class TestDecisionRule(unittest.TestCase):
    def test_accepts_both_repo_kinds(self) -> None:
        self.assertEqual(rule(repo_kind="private repo").repo_kind, "private repo")

    def test_rejects_invalid_fields(self) -> None:
        bad_values: list[dict[str, object]] = [
            {"rule_id": ""},
            {"rule_id": "   "},
            {"repo_kind": "internal"},
            {"confidence": -0.1},
            {"confidence": float("inf")},
            {"decided_day": -1},
            {"applications": 1, "overrides": 2},
        ]
        for values in bad_values:
            with self.subTest(values=values), self.assertRaises(ValueError):
                rule(**values)

    def test_rejects_wrong_types(self) -> None:
        bad_values: list[dict[str, object]] = [
            {"confidence": "0.5"},
            {"decided_day": 1.0},
            {"applications": None},
            {"active": 1},
        ]
        for values in bad_values:
            with self.subTest(values=values), self.assertRaises(TypeError):
                rule(**values)


class TestScoreRules(unittest.TestCase):
    def test_scores_single_rule(self) -> None:
        [scored] = score_rules(
            [rule(confidence=0.8, decided_day=10, applications=4, overrides=1)],
            as_of_day=40,
            half_life_days=30,
        )
        self.assertEqual(
            scored,
            ScoredRule(
                rank=1,
                rule_id="layering.no-ui-to-db",
                repo_kind="public repo",
                age_days=30,
                decayed_confidence=0.4,
                override_rate=0.25,
                score=0.3,
                needs_review=False,
            ),
        )

    def test_ranks_by_score_then_rule_id(self) -> None:
        rules = [
            rule(rule_id="c", confidence=0.5),
            rule(rule_id="b", confidence=0.9),
            rule(rule_id="a", confidence=0.5, repo_kind="private repo"),
        ]
        scored = score_rules(rules, as_of_day=0)
        self.assertEqual([s.rule_id for s in scored], ["b", "a", "c"])
        self.assertEqual([s.rank for s in scored], [1, 2, 3])

    def test_override_rate_lowers_rank(self) -> None:
        rules = [
            rule(rule_id="often-overridden", confidence=0.9, applications=10, overrides=8),
            rule(rule_id="trusted", confidence=0.6, applications=10, overrides=0),
        ]
        scored = score_rules(rules, as_of_day=0)
        self.assertEqual([s.rule_id for s in scored], ["trusted", "often-overridden"])

    def test_older_decision_decays_below_newer(self) -> None:
        rules = [
            rule(rule_id="old", decided_day=0),
            rule(rule_id="new", decided_day=300),
        ]
        scored = score_rules(rules, as_of_day=360, half_life_days=60)
        self.assertEqual([s.rule_id for s in scored], ["new", "old"])
        self.assertAlmostEqual(scored[1].decayed_confidence, 0.8 / 64, places=6)

    def test_skips_inactive_rules(self) -> None:
        rules = [rule(rule_id="retired", active=False), rule(rule_id="live")]
        self.assertEqual([s.rule_id for s in score_rules(rules, as_of_day=0)], ["live"])

    def test_flags_rules_below_review_threshold(self) -> None:
        rules = [
            rule(rule_id="weak", confidence=0.2),
            rule(rule_id="strong", confidence=0.9),
        ]
        scored = {s.rule_id: s for s in score_rules(rules, as_of_day=0, review_threshold=0.5)}
        self.assertTrue(scored["weak"].needs_review)
        self.assertFalse(scored["strong"].needs_review)

    def test_empty_input(self) -> None:
        self.assertEqual(score_rules([], as_of_day=0), [])

    def test_is_deterministic(self) -> None:
        rules = [rule(rule_id=f"r{i}", confidence=0.5, decided_day=i) for i in range(5)]
        first = score_rules(rules, as_of_day=10)
        second = score_rules(list(reversed(rules)), as_of_day=10)
        self.assertEqual(first, second)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            score_rules([rule(decided_day=5)], as_of_day=4)
        with self.assertRaises(ValueError):
            score_rules([rule(), rule()], as_of_day=0)
        with self.assertRaises(ValueError):
            score_rules([rule()], as_of_day=0, half_life_days=-1)
        with self.assertRaises(ValueError):
            score_rules([], as_of_day=0, half_life_days=0)
        with self.assertRaises(ValueError):
            score_rules([rule()], as_of_day=0, review_threshold=1.5)
        with self.assertRaises(ValueError):
            score_rules([rule()], as_of_day=-1)
        with self.assertRaises(TypeError):
            score_rules(["not a rule"], as_of_day=0)  # type: ignore[list-item]


class TestRenderRankingMarkdown(unittest.TestCase):
    def test_renders_table_signed_by_team(self) -> None:
        scored = score_rules(
            [
                rule(rule_id="layering", confidence=0.9),
                rule(rule_id="naming", confidence=0.1, repo_kind="private repo"),
            ],
            as_of_day=0,
        )
        text = render_ranking_markdown(scored)
        self.assertIn("# Graded architectural rule ranking", text)
        self.assertIn("| 1 | layering | public repo | 0 | 0.9000 | 0.0000 | 0.9000 | no |", text)
        self.assertIn("| 2 | naming | private repo | 0 | 0.1000 | 0.0000 | 0.1000 | yes |", text)
        self.assertTrue(text.endswith("The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
