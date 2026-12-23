import unittest
from collections import Counter

from repo_ready.weighted_round_robin_picker_c23p1 import SmoothWeightedRoundRobin


class TestSmoothSequence(unittest.TestCase):
    def test_spreads_heavy_item_across_cycle(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        self.assertEqual(picker.pick(7), ["a", "a", "b", "a", "c", "a", "a"])

    def test_sequence_repeats_every_cycle(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        self.assertEqual(
            picker.pick(14),
            ["a", "a", "b", "a", "c", "a", "a"] * 2,
        )

    def test_two_items_alternate_by_weight(self) -> None:
        picker = SmoothWeightedRoundRobin({"x": 2, "y": 1})
        self.assertEqual(picker.pick(6), ["x", "y", "x", "x", "y", "x"])

    def test_each_item_appears_weight_times_per_cycle(self) -> None:
        weights = {"a": 3, "b": 2, "c": 1}
        picker = SmoothWeightedRoundRobin(weights)
        counts = Counter(picker.pick(picker.total_weight * 4))
        self.assertEqual(counts, Counter({"a": 12, "b": 8, "c": 4}))

    def test_single_item_always_selected(self) -> None:
        picker = SmoothWeightedRoundRobin({"only": 7})
        self.assertEqual(picker.pick(4), ["only"] * 4)
        self.assertEqual(picker.total_weight, 7)

    def test_next_item_matches_pick(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 2, "b": 1})
        self.assertEqual(
            [picker.next_item() for _ in range(3)],
            ["a", "b", "a"],
        )


class TestTieBreaking(unittest.TestCase):
    def test_equal_weights_break_ties_by_name(self) -> None:
        picker = SmoothWeightedRoundRobin({"b": 1, "a": 1, "c": 1})
        self.assertEqual(picker.pick(6), ["a", "b", "c", "a", "b", "c"])

    def test_tie_between_two_equal_items_picks_smaller_name_first(self) -> None:
        picker = SmoothWeightedRoundRobin({"c": 2, "a": 2})
        self.assertEqual(picker.pick(4), ["a", "c", "a", "c"])

    def test_insertion_order_does_not_matter(self) -> None:
        forward = SmoothWeightedRoundRobin({"a": 3, "b": 2, "c": 1})
        backward = SmoothWeightedRoundRobin({"c": 1, "b": 2, "a": 3})
        self.assertEqual(forward.pick(12), backward.pick(12))

    def test_names_are_sorted(self) -> None:
        picker = SmoothWeightedRoundRobin({"z": 1, "m": 1, "a": 1})
        self.assertEqual(picker.names, ("a", "m", "z"))


class TestStateAndReset(unittest.TestCase):
    def test_reset_restarts_rotation(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        first = picker.pick(3)
        picker.reset()
        self.assertEqual(picker.pick(3), first)

    def test_state_carries_across_calls(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        self.assertEqual(picker.pick(3) + picker.pick(4), ["a", "a", "b", "a", "c", "a", "a"])

    def test_pick_zero_returns_empty_and_keeps_state(self) -> None:
        picker = SmoothWeightedRoundRobin({"x": 2, "y": 1})
        self.assertEqual(picker.pick(0), [])
        self.assertEqual(picker.pick(3), ["x", "y", "x"])

    def test_input_mapping_changes_do_not_affect_picker(self) -> None:
        weights = {"a": 1, "b": 1}
        picker = SmoothWeightedRoundRobin(weights)
        weights["a"] = 100
        self.assertEqual(picker.pick(2), ["a", "b"])
        self.assertEqual(picker.total_weight, 2)


class TestInvalidInput(unittest.TestCase):
    def test_empty_mapping_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedRoundRobin({})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SmoothWeightedRoundRobin([("a", 1)])  # type: ignore[arg-type]

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero"):
            SmoothWeightedRoundRobin({"a": 1, "b": 0})

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            SmoothWeightedRoundRobin({"a": -1})

    def test_non_integer_weight_rejected(self) -> None:
        for bad in (1.5, "2", None, True):
            with self.subTest(weight=bad), self.assertRaises(TypeError):
                SmoothWeightedRoundRobin({"a": bad})  # type: ignore[dict-item]

    def test_blank_or_non_string_name_rejected(self) -> None:
        for bad in ("", "   ", 3, None):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                SmoothWeightedRoundRobin({bad: 1})  # type: ignore[dict-item]

    def test_pick_rejects_negative_count(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 1})
        with self.assertRaises(ValueError):
            picker.pick(-1)

    def test_pick_rejects_non_int_count(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 1})
        for bad in (2.0, "2", True):
            with self.subTest(count=bad), self.assertRaises(TypeError):
                picker.pick(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
