import math
import unittest

from repo_ready.bt_subnet_clearing_tape_analyzer import (
    analyze_tape,
    median,
    parse_row,
)


def row(seq, price=10.0, offered=4.0, filled=2.0, latency=1.0):
    return {
        "seq": seq,
        "price": price,
        "offered": offered,
        "filled": filled,
        "latency_s": latency,
    }


class TestMedian(unittest.TestCase):
    def test_odd_even(self):
        self.assertEqual(median([3, 1, 2]), 2.0)
        self.assertEqual(median([4, 1, 2, 3]), 2.5)

    def test_empty(self):
        with self.assertRaises(ValueError):
            median([])


class TestParseRow(unittest.TestCase):
    def test_valid(self):
        self.assertIsNotNone(parse_row(row(1)))

    def test_invalid(self):
        bad = [
            None,
            "x",
            {},
            row(True),
            row(1.5),
            row(1, price=0),
            row(1, price=float("nan")),
            row(1, price="9"),
            row(1, offered=0),
            row(1, filled=-1),
            row(1, filled=5),
            row(1, latency=-0.1),
            row(1, latency=math.inf),
            row(1, price=True),
        ]
        for item in bad:
            self.assertIsNone(parse_row(item), item)


class TestAnalyze(unittest.TestCase):
    def test_rolling(self):
        rows = [
            row(1, 10, 4, 4, 1),
            row(2, 20, 4, 2, 3),
            row(3, 30, 4, 0, 2),
            row(4, 40, 4, 4, 4),
        ]
        rep = analyze_tape(rows, window=3)
        self.assertEqual(rep.accepted, 4)
        self.assertEqual(rep.skipped, 0)
        self.assertEqual([p.window_size for p in rep.points], [1, 2, 3, 3])
        self.assertEqual([p.median_price for p in rep.points], [10, 15, 20, 30])
        self.assertEqual([p.fill_rate for p in rep.points], [1.0, 0.75, 0.5, 0.5])
        self.assertEqual([p.median_latency_s for p in rep.points], [1, 2, 2, 3])

    def test_order_independent(self):
        rows = [row(3, 30), row(1, 10), row(2, 20)]
        self.assertEqual(analyze_tape(rows), analyze_tape(rows[::-1]))
        self.assertEqual([p.seq for p in analyze_tape(rows).points], [1, 2, 3])

    def test_skips_invalid(self):
        rep = analyze_tape([row(1), {"seq": 2}, None])
        self.assertEqual((rep.accepted, rep.skipped), (1, 2))

    def test_empty(self):
        rep = analyze_tape([])
        self.assertEqual(rep.points, ())
        self.assertEqual((rep.accepted, rep.skipped), (0, 0))

    def test_bad_window(self):
        for w in (0, -1, True, 2.0):
            with self.assertRaises(ValueError):
                analyze_tape([row(1)], window=w)

    def test_window_one(self):
        rep = analyze_tape([row(1, 5), row(2, 7)], window=1)
        self.assertEqual([p.median_price for p in rep.points], [5, 7])


if __name__ == "__main__":
    unittest.main()
