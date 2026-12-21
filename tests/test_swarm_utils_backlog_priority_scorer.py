import unittest

from repo_ready.swarm_utils_backlog_priority_scorer import (
    BacklogCard,
    ScoredCard,
    ScoringWeights,
    render_priority_markdown,
    score_backlog,
)


def _ids(scored: list[ScoredCard]) -> list[str]:
    return [row.card_id for row in scored]


class TestBacklogCard(unittest.TestCase):
    def test_blocks_normalized_to_tuple(self) -> None:
        card = BacklogCard("a", 3, blocks=["b", "c"])
        self.assertEqual(card.blocks, ("b", "c"))

    def test_rejects_invalid_fields(self) -> None:
        with self.assertRaises(TypeError):
            BacklogCard(1, 3)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BacklogCard("  ", 3)
        with self.assertRaises(ValueError):
            BacklogCard("a", 0)
        with self.assertRaises(TypeError):
            BacklogCard("a", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BacklogCard("a", 2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BacklogCard("a", 1, milestone="")
        with self.assertRaises(TypeError):
            BacklogCard("a", 1, blocks="b")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BacklogCard("a", 1, blocks=(2,))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            BacklogCard("a", 1, blocks=("b", "b"))
        with self.assertRaises(ValueError):
            BacklogCard("a", 1, blocks=("a",))


class TestScoringWeights(unittest.TestCase):
    def test_rejects_negative_and_non_int(self) -> None:
        with self.assertRaises(ValueError):
            ScoringWeights(milestone_weight=-1)
        with self.assertRaises(TypeError):
            ScoringWeights(unlock_weight=1.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            ScoringWeights(scope_weight=False)  # type: ignore[arg-type]

    def test_zero_weights_allowed(self) -> None:
        weights = ScoringWeights(0, 0, 0)
        scored = score_backlog([BacklogCard("b", 5), BacklogCard("a", 5)], weights=weights)
        self.assertEqual(_ids(scored), ["a", "b"])
        self.assertEqual([row.score for row in scored], [0, 0])


class TestScoreBacklog(unittest.TestCase):
    def test_empty_backlog(self) -> None:
        self.assertEqual(score_backlog([]), [])

    def test_milestone_alignment_follows_target_order(self) -> None:
        cards = [
            BacklogCard("later", 2, milestone="private repo launch"),
            BacklogCard("first", 2, milestone="public repo launch"),
            BacklogCard("none", 2),
            BacklogCard("other", 2, milestone="unplanned"),
        ]
        scored = score_backlog(cards, ["public repo launch", "private repo launch"])
        by_id = {row.card_id: row for row in scored}
        self.assertEqual(by_id["first"].alignment, 2)
        self.assertEqual(by_id["later"].alignment, 1)
        self.assertEqual(by_id["none"].alignment, 0)
        self.assertEqual(by_id["other"].alignment, 0)
        self.assertEqual(_ids(scored), ["first", "later", "none", "other"])

    def test_unlock_count_is_transitive_and_deduplicated(self) -> None:
        cards = [
            BacklogCard("root", 1, blocks=("left", "right")),
            BacklogCard("left", 1, blocks=("leaf",)),
            BacklogCard("right", 1, blocks=("leaf",)),
            BacklogCard("leaf", 1),
        ]
        scored = score_backlog(cards)
        counts = {row.card_id: row.unlock_count for row in scored}
        self.assertEqual(counts, {"root": 3, "left": 1, "right": 1, "leaf": 0})
        self.assertEqual(_ids(scored), ["root", "left", "right", "leaf"])

    def test_score_formula(self) -> None:
        cards = [
            BacklogCard("a", 4, milestone="m1", blocks=("b",)),
            BacklogCard("b", 2),
        ]
        weights = ScoringWeights(milestone_weight=7, unlock_weight=3, scope_weight=2)
        scored = score_backlog(cards, ["m1"], weights)
        by_id = {row.card_id: row for row in scored}
        self.assertEqual(by_id["a"].score, 7 * 1 + 3 * 1 - 2 * 4)
        self.assertEqual(by_id["b"].score, -4)

    def test_smaller_scope_ranks_higher(self) -> None:
        scored = score_backlog([BacklogCard("big", 8), BacklogCard("small", 1)])
        self.assertEqual(_ids(scored), ["small", "big"])
        self.assertEqual([row.rank for row in scored], [1, 2])

    def test_tie_breaks_are_deterministic(self) -> None:
        # Equal scores: higher alignment wins, then more unlocks, then id.
        weights = ScoringWeights(milestone_weight=1, unlock_weight=1, scope_weight=0)
        cards = [
            BacklogCard("z_unlock", 1, blocks=("x",)),
            BacklogCard("y_aligned", 1, milestone="m"),
            BacklogCard("x", 1),
            BacklogCard("w", 1),
        ]
        scored = score_backlog(cards, ["m"], weights)
        self.assertEqual(_ids(scored), ["y_aligned", "z_unlock", "w", "x"])

    def test_scope_tie_break_before_id(self) -> None:
        weights = ScoringWeights(milestone_weight=0, unlock_weight=0, scope_weight=0)
        scored = score_backlog([BacklogCard("a", 5), BacklogCard("b", 1)], weights=weights)
        self.assertEqual(_ids(scored), ["b", "a"])

    def test_result_independent_of_input_order(self) -> None:
        cards = [
            BacklogCard("a", 3, milestone="m2", blocks=("c",)),
            BacklogCard("b", 1, milestone="m1"),
            BacklogCard("c", 2, blocks=("d",)),
            BacklogCard("d", 5),
        ]
        forward = score_backlog(cards, ["m1", "m2"])
        backward = score_backlog(list(reversed(cards)), ["m1", "m2"])
        self.assertEqual(forward, backward)

    def test_accepts_generator_input(self) -> None:
        scored = score_backlog(BacklogCard(name, 1) for name in ("b", "a"))
        self.assertEqual(_ids(scored), ["a", "b"])

    def test_rejects_duplicate_card_ids(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate card id"):
            score_backlog([BacklogCard("a", 1), BacklogCard("a", 2)])

    def test_rejects_unknown_blocked_card(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown card 'ghost'"):
            score_backlog([BacklogCard("a", 1, blocks=("ghost",))])

    def test_rejects_cycles(self) -> None:
        cards = [
            BacklogCard("a", 1, blocks=("b",)),
            BacklogCard("b", 1, blocks=("c",)),
            BacklogCard("c", 1, blocks=("a",)),
        ]
        with self.assertRaisesRegex(ValueError, "blocker cycle detected: a -> b -> c -> a"):
            score_backlog(cards)

    def test_rejects_non_card_items(self) -> None:
        with self.assertRaises(TypeError):
            score_backlog([{"card_id": "a"}])  # type: ignore[list-item]

    def test_rejects_invalid_milestones(self) -> None:
        cards = [BacklogCard("a", 1)]
        with self.assertRaises(TypeError):
            score_backlog(cards, "m1")
        with self.assertRaises(ValueError):
            score_backlog(cards, ["m1", "m1"])
        with self.assertRaises(ValueError):
            score_backlog(cards, [""])
        with self.assertRaises(TypeError):
            score_backlog(cards, [1])  # type: ignore[list-item]

    def test_rejects_invalid_weights(self) -> None:
        with self.assertRaises(TypeError):
            score_backlog([BacklogCard("a", 1)], weights={"scope_weight": 1})  # type: ignore[arg-type]

    def test_to_dict(self) -> None:
        (row,) = score_backlog([BacklogCard("a", 2, milestone="m")], ["m"])
        self.assertEqual(
            row.to_dict(),
            {
                "rank": 1,
                "card_id": "a",
                "milestone": "m",
                "alignment": 1,
                "unlock_count": 0,
                "scope_points": 2,
                "score": 8,
            },
        )


class TestRenderPriorityMarkdown(unittest.TestCase):
    def test_renders_table_and_signature(self) -> None:
        cards = [
            BacklogCard("graded-gate", 2, milestone="public repo", blocks=("docs",)),
            BacklogCard("docs", 1),
        ]
        text = render_priority_markdown(score_backlog(cards, ["public repo"]))
        self.assertEqual(
            text,
            "# Backlog priority\n"
            "\n"
            "| Rank | Card | Milestone | Alignment | Unlocks | Scope | Score |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | graded-gate | public repo | 1 | 1 | 2 | 13 |\n"
            "| 2 | docs | - | 0 | 0 | 1 | -1 |\n"
            "\n"
            "_The Ormas team_\n",
        )

    def test_renders_empty_backlog(self) -> None:
        text = render_priority_markdown([])
        self.assertIn("| - | (no cards) | - | - | - | - | - |", text)
        self.assertTrue(text.endswith("_The Ormas team_\n"))


if __name__ == "__main__":
    unittest.main()
