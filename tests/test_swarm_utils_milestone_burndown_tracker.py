import unittest
from decimal import Decimal

from repo_ready.swarm_utils_milestone_burndown_tracker import (
    CardSnapshot,
    overall_burndown,
    render_burndown_markdown,
    track_burndown,
)


def card(card_id: str, milestone: str, status: str, spend: object = "10") -> CardSnapshot:
    return CardSnapshot(card_id, milestone, status, spend)  # type: ignore[arg-type]


CARDS = [
    card("c1", "m2", "done", "5.50"),
    card("c2", "m1", "done", "10"),
    card("c3", "m1", "todo", "20.005"),
    card("c4", "m1", "in_progress", 30),
    card("c5", "m1", "cancelled", "99"),
    card("c6", "m2", "blocked", "4.25"),
]


class TestBurndown(unittest.TestCase):
    def test_sorted_and_counts(self) -> None:
        rows = track_burndown(CARDS)
        self.assertEqual([r.milestone for r in rows], ["m1", "m2"])
        m1 = rows[0]
        self.assertEqual((m1.total_cards, m1.done_cards, m1.open_cards), (3, 1, 2))
        self.assertEqual(m1.completion_percent, Decimal("33.33"))
        self.assertEqual(m1.remaining_spend, Decimal("50.01"))
        self.assertEqual(m1.total_spend, Decimal("60.01"))

    def test_second_milestone(self) -> None:
        m2 = track_burndown(CARDS)[1]
        self.assertEqual(m2.completion_percent, Decimal("50.00"))
        self.assertEqual(m2.remaining_spend, Decimal("4.25"))

    def test_deterministic_order_independent(self) -> None:
        self.assertEqual(track_burndown(CARDS), track_burndown(list(reversed(CARDS))))

    def test_empty(self) -> None:
        self.assertEqual(track_burndown([]), [])
        total = overall_burndown([])
        self.assertIsNone(total.completion_percent)
        self.assertEqual(total.remaining_spend, Decimal("0.00"))

    def test_all_cancelled_has_no_percent(self) -> None:
        row = track_burndown([card("a", "m", "cancelled")])[0]
        self.assertIsNone(row.completion_percent)
        self.assertEqual(row.total_cards, 0)

    def test_overall(self) -> None:
        total = overall_burndown(CARDS)
        self.assertEqual((total.total_cards, total.done_cards), (5, 2))
        self.assertEqual(total.completion_percent, Decimal("40.00"))
        self.assertEqual(total.remaining_spend, Decimal("54.26"))

    def test_invalid_inputs(self) -> None:
        bad = [
            card("a", "m", "weird"),
            card("a", "", "todo"),
            card("", "m", "todo"),
            card("a", "m", "todo", -1),
            card("a", "m", "todo", 1.5),
            card("a", "m", "todo", True),
            card("a", "m", "todo", "abc"),
            card("a", "m", "todo", "NaN"),
            card("a", "m", "todo", None),
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                track_burndown([item])
        with self.assertRaises(ValueError):
            track_burndown(["nope"])  # type: ignore[list-item]

    def test_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            track_burndown([card("a", "m", "todo"), card("a", "m", "done")])

    def test_markdown(self) -> None:
        text = render_burndown_markdown(CARDS)
        self.assertIn("| m1 | 1 | 3 | 33.33% | 50.01 |", text)
        self.assertIn("| all | 2 | 5 | 40.00% | 54.26 |", text)
        self.assertIn("n/a", render_burndown_markdown([card("a", "m", "cancelled")]))
        self.assertTrue(text.rstrip().endswith("The Ormas team"))
        self.assertEqual(text, render_burndown_markdown(CARDS))


if __name__ == "__main__":
    unittest.main()
