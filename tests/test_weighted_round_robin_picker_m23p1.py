import unittest
from collections import Counter

from repo_ready.weighted_round_robin_picker_m23p1 import (
    SmoothWeightedRoundRobin,
    smooth_weighted_sequence,
)


class TestSequence(unittest.TestCase):
    def test_nginx_reference_sequence(self) -> None:
        picks = smooth_weighted_sequence({"a": 5, "b": 1, "c": 1}, 7)
        self.assertEqual(picks, ["a", "a", "b", "a", "c", "a", "a"])

    def test_equal_weights_cycle_in_name_order(self) -> None:
        picks = smooth_weighted_sequence({"c": 1, "a": 1, "b": 1}, 6)
        self.assertEqual(picks, ["a", "b", "c", "a", "b", "c"])

    def test_two_items_alternate_on_tie(self) -> None:
        picks = smooth_weighted_sequence({"b": 1, "a": 1}, 4)
        self.assertEqual(picks, ["a", "b", "a", "b"])

    def test_single_item_always_selected(self) -> None:
        self.assertEqual(smooth_weighted_sequence({"only": 9}, 3), ["only"] * 3)

    def test_sequence_is_periodic_with_total_weight(self) -> None:
        weights = {"x": 3, "y": 2, "z": 1}
        picks = smooth_weighted_sequence(weights, 12)
        self.assertEqual(picks[:6], picks[6:])
        self.assertEqual(Counter(picks[:6]), {"x": 3, "y": 2, "z": 1})

    def test_each_full_cycle_matches_weights_exactly(self) -> None:
        weights = {"alpha": 4, "beta": 2, "gamma": 2}
        picks = smooth_weighted_sequence(weights, 80)
        self.assertEqual(Counter(picks), {"alpha": 40, "beta": 20, "gamma": 20})

    def test_zero_count_returns_empty_list(self) -> None:
        self.assertEqual(smooth_weighted_sequence({"a": 1}, 0), [])

    def test_large_weight_gap_spreads_small_item(self) -> None:
        picks = smooth_weighted_sequence({"big": 3, "small": 1}, 4)
        self.assertEqual(picks, ["big", "big", "small", "big"])


class TestPickerState(unittest.TestCase):
    def test_next_matches_take(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 2, "b": 1})
        self.assertEqual([picker.next() for _ in range(6)], ["a", "b", "a", "a", "b", "a"])

    def test_take_continues_from_previous_state(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        self.assertEqual(picker.take(3), ["a", "a", "b"])
        self.assertEqual(picker.take(4), ["a", "c", "a", "a"])

    def test_reset_restarts_sequence(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 5, "b": 1, "c": 1})
        first = picker.take(5)
        picker.reset()
        self.assertEqual(picker.take(5), first)

    def test_fresh_instances_are_independent(self) -> None:
        weights = {"a": 1, "b": 2}
        one = SmoothWeightedRoundRobin(weights)
        two = SmoothWeightedRoundRobin(weights)
        one.take(5)
        self.assertEqual(two.take(3), smooth_weighted_sequence(weights, 3))

    def test_items_and_total_weight(self) -> None:
        picker = SmoothWeightedRoundRobin({"zeta": 2, "alpha": 5, "mid": 1})
        self.assertEqual(picker.items, ("alpha", "mid", "zeta"))
        self.assertEqual(picker.total_weight, 8)

    def test_input_mapping_mutation_does_not_affect_picker(self) -> None:
        weights = {"a": 1, "b": 1}
        picker = SmoothWeightedRoundRobin(weights)
        weights["a"] = 100
        self.assertEqual(picker.total_weight, 2)
        self.assertEqual(picker.take(2), ["a", "b"])

    def test_take_rejects_bad_counts(self) -> None:
        picker = SmoothWeightedRoundRobin({"a": 1})
        with self.assertRaises(ValueError):
            picker.take(-1)
        with self.assertRaises(TypeError):
            picker.take(2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            picker.take(True)  # type: ignore[arg-type]


class TestValidation(unittest.TestCase):
    def test_zero_weight_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedRoundRobin({"a": 1, "b": 0})

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedRoundRobin({"a": -2})

    def test_empty_mapping_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SmoothWeightedRoundRobin({})

    def test_non_integer_weight_rejected(self) -> None:
        for bad in (1.5, "2", None, True):
            with self.subTest(weight=bad), self.assertRaises(TypeError):
                SmoothWeightedRoundRobin({"a": bad})  # type: ignore[dict-item]

    def test_blank_or_non_string_name_rejected(self) -> None:
        for bad in ("", "   ", 7):
            with self.subTest(name=bad), self.assertRaises(ValueError):
                SmoothWeightedRoundRobin({bad: 1})  # type: ignore[dict-item]

    def test_non_mapping_rejected(self) -> None:
        with self.assertRaises(TypeError):
            SmoothWeightedRoundRobin([("a", 1)])  # type: ignore[arg-type]

    def test_sequence_helper_validates_weights(self) -> None:
        with self.assertRaises(ValueError):
            smooth_weighted_sequence({"a": 0}, 1)


if __name__ == "__main__":
    unittest.main()
