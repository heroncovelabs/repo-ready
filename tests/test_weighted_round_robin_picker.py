import unittest
from collections import Counter

from repo_ready.weighted_round_robin_picker import WeightedRoundRobinPicker


class TestSelection(unittest.TestCase):
    def test_smooth_sequence(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 5, "b": 1, "c": 1})
        self.assertEqual(picker.pick_many(7), ("a", "a", "b", "a", "c", "a", "a"))

    def test_cycle_repeats(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 3, "b": 2})
        first = picker.pick_many(picker.total_weight)
        self.assertEqual(first, ("a", "b", "a", "b", "a"))
        self.assertEqual(picker.pick_many(picker.total_weight), first)

    def test_each_cycle_matches_weights(self) -> None:
        weights = {"a": 7, "b": 3, "c": 5, "d": 1}
        picker = WeightedRoundRobinPicker(weights)
        self.assertEqual(picker.total_weight, 16)
        for _ in range(3):
            self.assertEqual(Counter(picker.pick_many(16)), Counter(weights))

    def test_single_item(self) -> None:
        picker = WeightedRoundRobinPicker({"only": 4})
        self.assertEqual(picker.pick_many(6), ("only",) * 6)

    def test_pick_and_pick_many_share_state(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 2, "b": 1})
        self.assertEqual(picker.pick(), "a")
        self.assertEqual(picker.pick_many(2), ("b", "a"))

    def test_reset_restarts_rotation(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 2, "b": 1})
        first = picker.pick_many(2)
        picker.reset()
        self.assertEqual(picker.pick_many(2), first)


class TestTieBreaking(unittest.TestCase):
    def test_equal_weights_follow_declaration_order(self) -> None:
        picker = WeightedRoundRobinPicker({"z": 1, "a": 1, "m": 1})
        self.assertEqual(picker.pick_many(6), ("z", "a", "m", "z", "a", "m"))

    def test_reversed_declaration_reverses_tie(self) -> None:
        self.assertEqual(WeightedRoundRobinPicker({"a": 1, "b": 1}).pick(), "a")
        self.assertEqual(WeightedRoundRobinPicker({"b": 1, "a": 1}).pick(), "b")

    def test_pairs_and_generators_match_mapping(self) -> None:
        weights = {"a": 4, "b": 2, "c": 1}
        expected = WeightedRoundRobinPicker(weights).pick_many(14)
        pairs = WeightedRoundRobinPicker(list(weights.items()))
        generated = WeightedRoundRobinPicker(pair for pair in weights.items())
        self.assertEqual(pairs.pick_many(14), expected)
        self.assertEqual(generated.pick_many(14), expected)

    def test_caller_mutation_has_no_effect(self) -> None:
        weights = {"a": 1, "b": 1}
        picker = WeightedRoundRobinPicker(weights)
        weights["a"] = 100
        self.assertEqual(picker.pick_many(4), ("a", "b", "a", "b"))


class TestValidation(unittest.TestCase):
    def test_zero_weight_rejected(self) -> None:
        for weights in ({"a": 0}, {"a": 1, "b": 0}):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "must be positive, got 0"):
                    WeightedRoundRobinPicker(weights)

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "must be positive"):
            WeightedRoundRobinPicker({"a": 2, "b": -1})

    def test_non_int_weight_rejected(self) -> None:
        for weight in (0.0, 1.5, "2", None, True, False):
            with self.subTest(weight=weight):
                with self.assertRaises(TypeError):
                    WeightedRoundRobinPicker({"a": weight})

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaises(TypeError):
            WeightedRoundRobinPicker([(1, 1)])

    def test_empty_rejected(self) -> None:
        for weights in ({}, []):
            with self.subTest(weights=weights):
                with self.assertRaisesRegex(ValueError, "at least one item"):
                    WeightedRoundRobinPicker(weights)

    def test_duplicate_name_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate item name"):
            WeightedRoundRobinPicker([("a", 1), ("a", 2)])

    def test_zero_count_does_not_advance(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 1, "b": 1})
        self.assertEqual(picker.pick_many(0), ())
        self.assertEqual(picker.pick(), "a")

    def test_invalid_count_does_not_advance(self) -> None:
        picker = WeightedRoundRobinPicker({"a": 1, "b": 1})
        with self.assertRaises(ValueError):
            picker.pick_many(-1)
        for count in (1.0, True):
            with self.subTest(count=count):
                with self.assertRaises(TypeError):
                    picker.pick_many(count)
        self.assertEqual(picker.pick(), "a")


if __name__ == "__main__":
    unittest.main()
