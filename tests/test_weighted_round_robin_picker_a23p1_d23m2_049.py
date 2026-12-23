import unittest
from collections import Counter

from repo_ready.weighted_round_robin_picker_a23p1_d23m2_049 import (
    SmoothWeightedRoundRobin,
    pick_sequence,
)


class TestSchedule(unittest.TestCase):
    def test_classic_smooth_interleaving(self) -> None:
        self.assertEqual(
            pick_sequence({"a": 5, "b": 1, "c": 1}, 7),
            ["a", "a", "b", "a", "c", "a", "a"],
        )

    def test_cycle_repeats(self) -> None:
        weights = {"a": 3, "b": 2}
        cycle = pick_sequence(weights, 5)
        self.assertEqual(pick_sequence(weights, 15), cycle * 3)

    def test_each_cycle_matches_weights(self) -> None:
        weights = {"a": 7, "b": 4, "c": 2, "d": 1}
        total = sum(weights.values())
        picks = pick_sequence(weights, total * 3)
        for start in range(0, len(picks), total):
            self.assertEqual(Counter(picks[start : start + total]), weights)

    def test_single_item(self) -> None:
        self.assertEqual(pick_sequence({"only": 4}, 3), ["only"] * 3)

    def test_very_large_weights(self) -> None:
        big = 10**30
        self.assertEqual(pick_sequence({"a": big, "b": big}, 4), ["a", "b", "a", "b"])

    def test_zero_count(self) -> None:
        self.assertEqual(pick_sequence({"a": 1}, 0), [])


class TestTieBreaking(unittest.TestCase):
    def test_equal_weights_follow_name_order(self) -> None:
        self.assertEqual(
            pick_sequence({"c": 1, "a": 1, "b": 1}, 6),
            ["a", "b", "c", "a", "b", "c"],
        )

    def test_insertion_order_is_irrelevant(self) -> None:
        self.assertEqual(
            pick_sequence({"x": 2, "y": 3, "z": 2}, 14),
            pick_sequence({"z": 2, "y": 3, "x": 2}, 14),
        )


class TestPickerState(unittest.TestCase):
    def test_pick_matches_pick_sequence(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 2, "b": 1})
        self.assertEqual(
            [picker.pick() for _ in range(6)],
            pick_sequence({"a": 2, "b": 1}, 6),
        )

    def test_reset_restarts_schedule(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 2, "b": 1})
        self.assertEqual(picker.pick(), "a")
        picker.reset()
        self.assertEqual([picker.pick() for _ in range(3)], ["a", "b", "a"])

    def test_weights_are_copied(self) -> None:
        weights = {"a": 1, "b": 1}
        picker = SmoothWeightedRoundRobin(weights)
        weights["b"] = 100
        weights["c"] = 100
        self.assertEqual([picker.pick() for _ in range(4)], ["a", "b", "a", "b"])


class TestInvalidInput(unittest.TestCase):
    def test_zero_weight_rejected(self) -> None:
        for weights in ({"a": 0}, {"a": 1, "b": 0}):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    SmoothWeightedRoundRobin(weights)
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    pick_sequence(weights, 0)

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            SmoothWeightedRoundRobin({"a": -1})

    def test_empty_weights_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            SmoothWeightedRoundRobin({})

    def test_non_int_weight_rejected(self) -> None:
        for bad in (1.0, 0.0, True, False, "1", None):
            with self.subTest(weight=bad):
                with self.assertRaisesRegex(TypeError, "must be an int"):
                    SmoothWeightedRoundRobin({"a": bad})

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a str"):
            SmoothWeightedRoundRobin({"a": 1, 2: 1})

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a mapping"):
            SmoothWeightedRoundRobin([("a", 1)])

    def test_bad_count_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            pick_sequence({"a": 1}, -1)
        for bad in (1.5, True, "2"):
            with self.subTest(count=bad):
                with self.assertRaisesRegex(TypeError, "count must be an int"):
                    pick_sequence({"a": 1}, bad)


if __name__ == "__main__":
    unittest.main()
