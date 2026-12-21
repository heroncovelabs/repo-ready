import json
import unittest

from repo_ready.ops_tools_uptime_window_calculator import (
    DEFAULT_WINDOWS,
    DowntimeInterval,
    UptimeReport,
    WindowAvailability,
    calculate_uptime,
    merge_intervals,
)

DAY = 24 * 60 * 60
NOW = 100 * DAY


class DowntimeIntervalTest(unittest.TestCase):
    def test_duration(self) -> None:
        self.assertEqual(DowntimeInterval(10, 25).duration, 15)

    def test_allows_zero_length(self) -> None:
        self.assertEqual(DowntimeInterval(5, 5).duration, 0)

    def test_rejects_end_before_start(self) -> None:
        with self.assertRaisesRegex(ValueError, "end must not be earlier"):
            DowntimeInterval(10, 5)

    def test_rejects_invalid_numbers(self) -> None:
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                DowntimeInterval(value, 10)
        for value in ("1", None, True):
            with self.subTest(value=value), self.assertRaises(TypeError):
                DowntimeInterval(0, value)  # type: ignore[arg-type]


class MergeIntervalsTest(unittest.TestCase):
    def test_merges_overlapping_and_touching(self) -> None:
        merged = merge_intervals(
            [
                DowntimeInterval(50, 60),
                DowntimeInterval(0, 10),
                DowntimeInterval(5, 20),
                DowntimeInterval(20, 30),
                DowntimeInterval(55, 58),
            ]
        )
        self.assertEqual(merged, [DowntimeInterval(0, 30), DowntimeInterval(50, 60)])

    def test_drops_zero_length(self) -> None:
        self.assertEqual(merge_intervals([DowntimeInterval(3, 3)]), [])

    def test_empty(self) -> None:
        self.assertEqual(merge_intervals([]), [])

    def test_rejects_non_interval_items(self) -> None:
        with self.assertRaises(TypeError):
            merge_intervals([(0, 10)])  # type: ignore[list-item]


class CalculateUptimeTest(unittest.TestCase):
    def test_no_downtime_is_full_availability(self) -> None:
        report = calculate_uptime([], NOW)
        self.assertEqual([w.label for w in report.windows], ["24h", "7d", "30d"])
        for window in report.windows:
            self.assertEqual(window.downtime_seconds, 0)
            self.assertEqual(window.availability_percent, 100.0)

    def test_default_window_lengths(self) -> None:
        self.assertEqual(DEFAULT_WINDOWS, (("24h", 86400), ("7d", 604800), ("30d", 2592000)))

    def test_recent_outage_counts_in_every_window(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - 3600, NOW - 2736)], NOW)
        self.assertEqual(report.get("24h").downtime_seconds, 864)
        self.assertEqual(report.get("24h").availability_percent, 99.0)
        self.assertEqual(report.get("7d").availability_percent, round(100 * (1 - 864 / (7 * DAY)), 4))
        self.assertEqual(report.get("30d").availability_percent, round(100 * (1 - 864 / (30 * DAY)), 4))

    def test_old_outage_only_in_longer_windows(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - 3 * DAY, NOW - 3 * DAY + 6048)], NOW)
        self.assertEqual(report.get("24h").availability_percent, 100.0)
        self.assertEqual(report.get("7d").availability_percent, 99.0)
        self.assertEqual(report.get("30d").downtime_seconds, 6048)

    def test_outage_outside_all_windows_is_ignored(self) -> None:
        report = calculate_uptime([DowntimeInterval(0, DAY)], NOW)
        self.assertEqual(report.get("30d").availability_percent, 100.0)

    def test_interval_straddling_window_start_is_clipped(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - DAY - 1000, NOW - DAY + 4320)], NOW)
        self.assertEqual(report.get("24h").downtime_seconds, 4320)
        self.assertEqual(report.get("24h").availability_percent, 95.0)
        self.assertEqual(report.get("7d").downtime_seconds, 5320)

    def test_ongoing_outage_is_clipped_at_now(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - DAY / 2, NOW + DAY)], NOW)
        self.assertEqual(report.get("24h").downtime_seconds, DAY / 2)
        self.assertEqual(report.get("24h").availability_percent, 50.0)

    def test_future_outage_is_ignored(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW + 10, NOW + 20)], NOW)
        self.assertEqual(report.get("24h").availability_percent, 100.0)

    def test_overlaps_are_not_double_counted(self) -> None:
        intervals = [
            DowntimeInterval(NOW - 1000, NOW - 400),
            DowntimeInterval(NOW - 800, NOW - 136),
        ]
        self.assertEqual(calculate_uptime(intervals, NOW).get("24h").downtime_seconds, 864)

    def test_full_window_outage_is_zero_availability(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - 2 * DAY, NOW)], NOW)
        self.assertEqual(report.get("24h").availability_percent, 0.0)

    def test_window_longer_than_history(self) -> None:
        report = calculate_uptime([DowntimeInterval(0, 864)], DAY)
        self.assertEqual(report.get("24h").availability_percent, 99.0)
        self.assertEqual(report.get("30d").downtime_seconds, 864)

    def test_custom_windows_and_precision(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - 1, NOW)], NOW, [("1h", 3600)], precision=2)
        self.assertEqual(report.windows, (WindowAvailability("1h", 3600, 1, 99.97),))

    def test_input_order_does_not_matter(self) -> None:
        intervals = [
            DowntimeInterval(NOW - 5000, NOW - 4000),
            DowntimeInterval(NOW - 9 * DAY, NOW - 8 * DAY),
            DowntimeInterval(NOW - 4500, NOW - 100),
        ]
        self.assertEqual(calculate_uptime(intervals, NOW), calculate_uptime(reversed(intervals), NOW))

    def test_accepts_generator(self) -> None:
        report = calculate_uptime((DowntimeInterval(NOW - 864, NOW) for _ in range(2)), NOW)
        self.assertEqual(report.get("24h").availability_percent, 99.0)

    def test_get_unknown_label(self) -> None:
        with self.assertRaises(KeyError):
            calculate_uptime([], NOW).get("1y")

    def test_to_dict_is_json_serialisable(self) -> None:
        report = calculate_uptime([DowntimeInterval(NOW - 864, NOW)], NOW)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["now"], NOW)
        self.assertEqual(
            data["windows"][0],
            {"label": "24h", "window_seconds": DAY, "downtime_seconds": 864, "availability_percent": 99.0},
        )

    def test_report_type(self) -> None:
        self.assertIsInstance(calculate_uptime([], NOW), UptimeReport)


class CalculateUptimeValidationTest(unittest.TestCase):
    def test_rejects_invalid_now(self) -> None:
        for now in (-1, float("nan"), float("inf")):
            with self.subTest(now=now), self.assertRaises(ValueError):
                calculate_uptime([], now)
        for now in ("0", None, False):
            with self.subTest(now=now), self.assertRaises(TypeError):
                calculate_uptime([], now)  # type: ignore[arg-type]

    def test_rejects_invalid_precision(self) -> None:
        with self.assertRaises(ValueError):
            calculate_uptime([], NOW, precision=-1)
        for precision in (1.5, True):
            with self.subTest(precision=precision), self.assertRaises(TypeError):
                calculate_uptime([], NOW, precision=precision)  # type: ignore[arg-type]

    def test_rejects_invalid_windows(self) -> None:
        for windows in ([], [("", 10)], [("a", 10), ("a", 20)], [("a", 0)], [("a", -5)]):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                calculate_uptime([], NOW, windows)
        for windows in ([("a", 1.5)], [("a", True)]):
            with self.subTest(windows=windows), self.assertRaises(TypeError):
                calculate_uptime([], NOW, windows)  # type: ignore[arg-type]

    def test_rejects_invalid_intervals(self) -> None:
        with self.assertRaises(TypeError):
            calculate_uptime("abc", NOW)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            calculate_uptime([(0, 10)], NOW)  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
