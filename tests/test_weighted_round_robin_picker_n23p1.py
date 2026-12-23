import unittest

from repo_ready.weighted_round_robin_picker_n23p1 import (
    SmoothWeightedPicker,
    WeightedPickerError,
    pick_sequence,
)


class TestPicker(unittest.TestCase):
    def test_classic_sequence(self) -> None:
        got = pick_sequence([("a", 5), ("b", 1), ("c", 1)], 7)
        self.assertEqual(got, ["a", "a", "b", "a", "c", "a", "a"])

    def test_equal_weights_tie_break_by_order(self) -> None:
        self.assertEqual(pick_sequence([("x", 1), ("y", 1)], 4), ["x", "y", "x", "y"])

    def test_proportions_over_cycle(self) -> None:
        got = pick_sequence([("a", 3), ("b", 2)], 10)
        self.assertEqual(got.count("a"), 6)
        self.assertEqual(got.count("b"), 4)

    def test_single_item(self) -> None:
        self.assertEqual(pick_sequence([("only", 4)], 3), ["only"] * 3)

    def test_zero_count(self) -> None:
        self.assertEqual(pick_sequence([("a", 1)], 0), [])

    def test_deterministic_and_stateful(self) -> None:
        entries = [("a", 2), ("b", 1)]
        p = SmoothWeightedPicker(entries)
        seq = [p.next() for _ in range(6)]
        self.assertEqual(seq, pick_sequence(entries, 6))
        self.assertEqual(seq, ["a", "b", "a", "a", "b", "a"])

    def test_zero_weight_rejected(self) -> None:
        with self.assertRaises(WeightedPickerError):
            pick_sequence([("a", 1), ("b", 0)], 1)

    def test_negative_weight_rejected(self) -> None:
        with self.assertRaises(WeightedPickerError):
            SmoothWeightedPicker([("a", -1)])

    def test_bad_weight_types_rejected(self) -> None:
        for bad in (True, 1.5, "2", None):
            with self.assertRaises(WeightedPickerError):
                SmoothWeightedPicker([("a", bad)])  # type: ignore[list-item]

    def test_empty_and_malformed_entries(self) -> None:
        for bad in ([], "ab", [("a",)], [["a", 1]], None):
            with self.assertRaises(WeightedPickerError):
                SmoothWeightedPicker(bad)  # type: ignore[arg-type]

    def test_bad_count(self) -> None:
        for bad in (-1, 1.0, True, "1"):
            with self.assertRaises(WeightedPickerError):
                pick_sequence([("a", 1)], bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
