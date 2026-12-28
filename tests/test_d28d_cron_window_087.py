import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.d28d_cron_window_087 import (
    compare_schedules,
    firings,
    parse_cron,
)

UTC = timezone.utc
START = datetime(2024, 1, 1, tzinfo=UTC)  # Monday


class TestParse(unittest.TestCase):
    def test_fields(self) -> None:
        s = parse_cron("*/15 1-3 * * 7")
        self.assertEqual(s.minutes, frozenset({0, 15, 30, 45}))
        self.assertEqual(s.hours, frozenset({1, 2, 3}))
        self.assertEqual(s.weekdays, frozenset({0}))

    def test_invalid(self) -> None:
        for bad in ["", "* * * *", "* * * * * *", "60 * * * *", "a * * * *",
                    "5-1 * * * *", "*/0 * * * *", ", * * * *", "* * 0 * *"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_cron(bad)

    def test_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_cron(None)  # type: ignore[arg-type]


class TestFirings(unittest.TestCase):
    def test_hourly_day(self) -> None:
        r = firings("0 * * * *", START, START + timedelta(days=1))
        self.assertEqual(len(r), 24)
        self.assertEqual(r, sorted(r))

    def test_empty_interval(self) -> None:
        self.assertEqual(firings("* * * * *", START, START), [])

    def test_end_exclusive_start_inclusive(self) -> None:
        r = firings("* * * * *", START, START + timedelta(minutes=3))
        self.assertEqual(len(r), 3)
        self.assertEqual(r[0], START)

    def test_dom_dow_or(self) -> None:
        # 15th OR Monday in Jan 2024: Mondays 1,8,15,22,29 (15 shared)
        r = firings("0 0 15 * 1", START, datetime(2024, 2, 1, tzinfo=UTC))
        self.assertEqual([d.day for d in r], [1, 8, 15, 22, 29])

    def test_bad_bounds(self) -> None:
        with self.assertRaises(ValueError):
            firings("* * * * *", START, START - timedelta(minutes=1))
        with self.assertRaises(ValueError):
            firings("* * * * *", datetime(2024, 1, 1), START)
        with self.assertRaises(ValueError):
            firings("* * * * *", START, START + timedelta(days=400))
        with self.assertRaises(TypeError):
            firings("* * * * *", "x", START)  # type: ignore[arg-type]


class TestCompare(unittest.TestCase):
    def test_overlap(self) -> None:
        end = START + timedelta(hours=2)
        rep = compare_schedules("*/30 * * * *", "0 * * * *", START, end)
        self.assertEqual((rep.count_a, rep.count_b, rep.overlap_count), (4, 2, 2))
        self.assertEqual(len(rep.windows), 2)

    def test_windows_merge(self) -> None:
        end = START + timedelta(hours=1)
        rep = compare_schedules("0-9 * * * *", "5-14 * * * *", START, end)
        self.assertEqual(rep.overlap_count, 5)
        self.assertEqual(
            rep.windows,
            ((START + timedelta(minutes=5), START + timedelta(minutes=10)),),
        )

    def test_disjoint(self) -> None:
        rep = compare_schedules("0 1 * * *", "0 2 * * *", START, START + timedelta(days=1))
        self.assertEqual(rep.overlap_count, 0)
        self.assertEqual(rep.windows, ())


if __name__ == "__main__":
    unittest.main()
