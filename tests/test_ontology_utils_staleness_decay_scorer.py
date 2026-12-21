import math
import unittest

from repo_ready.ontology_utils_staleness_decay_scorer import (
    DecayConfig,
    KnowledgeNode,
    score_node,
    score_nodes,
)


class TestScoreNode(unittest.TestCase):
    def test_fresh_node_keeps_base_confidence(self) -> None:
        score = score_node(KnowledgeNode("svc.auth", 0.9, 0, 0))
        self.assertEqual(score.recency_factor, 1.0)
        self.assertEqual(score.churn_factor, 1.0)
        self.assertAlmostEqual(score.confidence, 0.9)
        self.assertEqual(score.grade, "fresh")

    def test_confidence_halves_each_half_life(self) -> None:
        config = DecayConfig(half_life_days=30)
        one = score_node(KnowledgeNode("n", 1.0, 30, 0), config)
        two = score_node(KnowledgeNode("n", 1.0, 60, 0), config)
        self.assertAlmostEqual(one.confidence, 0.5)
        self.assertAlmostEqual(two.confidence, 0.25)

    def test_churn_erodes_confidence(self) -> None:
        config = DecayConfig(churn_weight=0.1)
        score = score_node(KnowledgeNode("n", 0.8, 0, 10), config)
        self.assertAlmostEqual(score.churn_factor, 0.5)
        self.assertAlmostEqual(score.confidence, 0.4)

    def test_recency_and_churn_combine(self) -> None:
        config = DecayConfig(half_life_days=10, churn_weight=0.25)
        score = score_node(KnowledgeNode("n", 1.0, 10, 4), config)
        self.assertAlmostEqual(score.confidence, 0.25)
        self.assertEqual(score.grade, "stale")

    def test_negative_age_is_clamped_to_zero(self) -> None:
        score = score_node(KnowledgeNode("n", 0.6, -5, 0))
        self.assertEqual(score.recency_factor, 1.0)

    def test_grade_boundaries_are_inclusive(self) -> None:
        config = DecayConfig(fresh_threshold=0.7, stale_threshold=0.4)
        self.assertEqual(score_node(KnowledgeNode("a", 0.7, 0, 0), config).grade, "fresh")
        self.assertEqual(score_node(KnowledgeNode("b", 0.4, 0, 0), config).grade, "aging")
        self.assertEqual(score_node(KnowledgeNode("c", 0.39, 0, 0), config).grade, "stale")

    def test_rejects_non_node(self) -> None:
        with self.assertRaises(TypeError):
            score_node("svc.auth")  # type: ignore[arg-type]

    def test_rejects_non_config(self) -> None:
        with self.assertRaises(TypeError):
            score_node(KnowledgeNode("n", 1.0, 0, 0), {"half_life_days": 1})  # type: ignore[arg-type]


class TestKnowledgeNodeValidation(unittest.TestCase):
    def test_strips_id_and_defaults_to_public_repo(self) -> None:
        node = KnowledgeNode("  svc.billing ", 0.5, 1, 1)
        self.assertEqual(node.id, "svc.billing")
        self.assertEqual(node.repo_visibility, "public repo")

    def test_invalid_values(self) -> None:
        cases = [
            ((" ", 0.5, 1, 1), ValueError),
            ((None, 0.5, 1, 1), ValueError),
            (("n", 1.5, 1, 1), ValueError),
            (("n", -0.1, 1, 1), ValueError),
            (("n", "high", 1, 1), TypeError),
            (("n", True, 1, 1), TypeError),
            (("n", 0.5, math.nan, 1), ValueError),
            (("n", 0.5, math.inf, 1), ValueError),
            (("n", 0.5, 1, -1), ValueError),
            (("n", 0.5, 1, 1.5), TypeError),
            (("n", 0.5, 1, False), TypeError),
        ]
        for args, error in cases:
            with self.subTest(args=args), self.assertRaises(error):
                KnowledgeNode(*args)  # type: ignore[arg-type]

    def test_rejects_unknown_visibility(self) -> None:
        with self.assertRaises(ValueError):
            KnowledgeNode("n", 0.5, 1, 1, repo_visibility="internal")


class TestDecayConfigValidation(unittest.TestCase):
    def test_invalid_values(self) -> None:
        cases = [
            ({"half_life_days": 0}, ValueError),
            ({"half_life_days": -1}, ValueError),
            ({"half_life_days": "90"}, TypeError),
            ({"churn_weight": -0.1}, ValueError),
            ({"churn_weight": math.nan}, ValueError),
            ({"fresh_threshold": 0.3, "stale_threshold": 0.5}, ValueError),
            ({"fresh_threshold": 1.2}, ValueError),
            ({"stale_threshold": -0.1}, ValueError),
        ]
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                DecayConfig(**kwargs)  # type: ignore[arg-type]


class TestScoreNodes(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = [
            KnowledgeNode("svc.auth", 0.9, 0, 0, "public repo"),
            KnowledgeNode("edge.billing->ledger", 1.0, 90, 0, "private repo"),
            KnowledgeNode("owner.search", 0.8, 180, 20, "private repo"),
            KnowledgeNode("svc.gateway", 0.9, 0, 0, "public repo"),
        ]

    def test_orders_least_confident_first_with_id_tiebreak(self) -> None:
        report = score_nodes(self.nodes)
        self.assertEqual(
            [s.node_id for s in report.scores],
            ["owner.search", "edge.billing->ledger", "svc.auth", "svc.gateway"],
        )

    def test_grade_counts_and_mean(self) -> None:
        report = score_nodes(self.nodes)
        self.assertEqual(report.grade_counts, {"fresh": 2, "aging": 1, "stale": 1})
        expected = (0.9 + 0.5 + 0.8 * 0.25 * 0.5 + 0.9) / 4
        self.assertAlmostEqual(report.mean_confidence, expected)

    def test_is_deterministic_regardless_of_input_order(self) -> None:
        forward = score_nodes(self.nodes).to_dict()
        backward = score_nodes(list(reversed(self.nodes))).to_dict()
        self.assertEqual(forward, backward)

    def test_empty_input(self) -> None:
        report = score_nodes([])
        self.assertEqual(report.scores, ())
        self.assertEqual(report.mean_confidence, 0.0)
        self.assertEqual(report.grade_counts, {"fresh": 0, "aging": 0, "stale": 0})

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            score_nodes([KnowledgeNode("n", 1, 0, 0), KnowledgeNode("n", 0.5, 0, 0)])

    def test_rejects_bad_iterables(self) -> None:
        with self.assertRaises(TypeError):
            score_nodes("svc.auth")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            score_nodes(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            score_nodes([KnowledgeNode("n", 1, 0, 0), {"id": "m"}])  # type: ignore[list-item]

    def test_to_dict_keeps_repo_visibility(self) -> None:
        data = score_nodes(self.nodes).to_dict()
        first = data["scores"][0]  # type: ignore[index]
        self.assertEqual(first["node_id"], "owner.search")
        self.assertEqual(first["repo_visibility"], "private repo")
        self.assertEqual(first["grade"], "stale")

    def test_markdown_rendering(self) -> None:
        text = score_nodes(self.nodes).to_markdown()
        self.assertTrue(text.startswith("## Graded knowledge staleness\n"))
        self.assertIn("fresh: 2, aging: 1, stale: 1", text)
        self.assertIn("| owner.search | private repo | 0.100 | stale |", text)
        self.assertIn("| svc.auth | public repo | 0.900 | fresh |", text)
        self.assertTrue(text.endswith("The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
