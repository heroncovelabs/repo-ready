import unittest

from repo_ready.weighted_round_robin_picker_a23p1 import (
    WeightedPickerError,
    WeightedRoundRobinPicker,
    pick_sequence,
)


class TestPicker(unittest.TestCase):
    def test_classic_smooth(self) -> None:
        self.assertEqual(
            pick_sequence({"a": 5, "b": 1, "c": 1}, 7),
            ["a", "a", "b", "a", "c", "a", "a"],
        )

    def test_tie_break_input_order(self) -> None:
        self.assertEqual(pick_sequence({"x": 1, "y": 1}, 4), ["x", "y", "x", "y"])
        self.assertEqual(pick_sequence({"y": 1, "x": 1}, 2), ["y", "x"])

    def test_single_item(self) -> None:
        self.assertEqual(pick_sequence({"a": 3}, 3), ["a", "a", "a"])

    def test_cycle_proportions(self) -> None:
        seq = pick_sequence({"a": 3, "b": 2, "c": 1}, 12)
        self.assertEqual([seq.count(k) for k in "abc"], [6, 4, 2])
        self.assertEqual(seq[:6], seq[6:])

    def test_zero_count_and_stateful(self) -> None:
        self.assertEqual(pick_sequence({"a": 1}, 0), [])
        p = WeightedRoundRobinPicker({"a": 2, "b": 1})
        self.assertEqual([p.next() for _ in range(3)], ["a", "b", "a"])

    def test_deterministic(self) -> None:
        w = {"a": 4, "b": 3, "c": 2}
        self.assertEqual(pick_sequence(w, 20), pick_sequence(w, 20))

    def test_invalid(self) -> None:
        bad = [
            {},
            {"a": 0},
            {"a": 1, "b": 0},
            {"a": -1},
            {"a": 1.5},
            {"a": True},
            {"a": "1"},
            {"": 1},
            {1: 1},
        ]
        for w in bad:
            with self.assertRaises(WeightedPickerError, msg=repr(w)):
                pick_sequence(w, 1)  # type: ignore[arg-type]
        with self.assertRaises(WeightedPickerError):
            pick_sequence([("a", 1)], 1)  # type: ignore[arg-type]

    def test_invalid_count(self) -> None:
        for c in (-1, 1.0, True, "2"):
            with self.assertRaises(WeightedPickerError):
                pick_sequence({"a": 1}, c)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
