import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o7a_052 import plan_retention

UTC = timezone.utc


def art(name, when, size=10, pinned=None):
    entry = {"name": name, "created_at": when, "size_bytes": size}
    if pinned is not None:
        entry["pinned"] = pinned
    return entry


class TestPlanRetention(unittest.TestCase):
    def test_zero_counts_keep_only_latest_floor(self) -> None:
        items = [
            art("a", datetime(2024, 1, 1, tzinfo=UTC), 5),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 7),
            art("c", datetime(2024, 1, 3, tzinfo=UTC), 11),
        ]
        result = plan_retention(items)
        self.assertEqual(result["keep"], ["c"])
        self.assertEqual(result["prune"], ["b", "a"])
        self.assertEqual(result["reclaimed_bytes"], 12)
        self.assertEqual(result["kept_bytes"], 11)
        self.assertEqual(result["reasons"], {"c": ["latest"]})

    def test_min_latest_floor_applies_with_zero_counts(self) -> None:
        items = [art(str(i), datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(4)]
        result = plan_retention(items, min_latest=2)
        self.assertEqual(result["keep"], ["3", "2"])
        self.assertEqual(result["prune"], ["1", "0"])

    def test_min_latest_zero_allows_pruning_everything(self) -> None:
        items = [art("a", datetime(2024, 1, 1, tzinfo=UTC), 4)]
        result = plan_retention(items, min_latest=0)
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["a"])
        self.assertEqual(result["reclaimed_bytes"], 4)

    def test_empty_input(self) -> None:
        result = plan_retention([], hourly=3, min_latest=2)
        self.assertEqual(
            result,
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0, "reasons": {}},
        )

    def test_hourly_buckets_keep_newest_per_hour(self) -> None:
        base = datetime(2024, 3, 1, 10, 0, tzinfo=UTC)
        items = [
            art("h10a", base, 1),
            art("h10b", base + timedelta(minutes=30), 2),
            art("h09", base - timedelta(hours=1), 4),
            art("h08", base - timedelta(hours=2), 8),
        ]
        result = plan_retention(items, hourly=2, min_latest=0)
        self.assertEqual(result["keep"], ["h10b", "h09"])
        self.assertEqual(result["reasons"]["h10b"], ["hourly"])
        self.assertEqual(result["prune"], ["h10a", "h08"])
        self.assertEqual(result["reclaimed_bytes"], 9)

    def test_daily_bucket_uses_utc_date_boundary(self) -> None:
        items = [
            art("late", datetime(2024, 3, 1, 23, 59, tzinfo=UTC)),
            art("early", datetime(2024, 3, 1, 0, 1, tzinfo=UTC)),
            art("prev", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
        ]
        result = plan_retention(items, daily=2, min_latest=0)
        self.assertEqual(result["keep"], ["late", "prev"])
        self.assertEqual(result["prune"], ["early"])

    def test_timezone_aware_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-02 01:30 at +02:00 is 2024-03-01 23:30 UTC.
        items = [
            art("offset", datetime(2024, 3, 2, 1, 30, tzinfo=plus_two)),
            art("utc", datetime(2024, 3, 1, 12, 0, tzinfo=UTC)),
        ]
        result = plan_retention(items, daily=1, min_latest=0)
        self.assertEqual(result["keep"], ["offset"])
        self.assertEqual(result["prune"], ["utc"])

    def test_weekly_bucket_is_iso_week_starting_monday(self) -> None:
        # 2024-03-03 is a Sunday (end of ISO week 9); 2024-03-04 starts week 10.
        items = [
            art("mon", datetime(2024, 3, 4, 8, tzinfo=UTC)),
            art("sun", datetime(2024, 3, 3, 20, tzinfo=UTC)),
            art("sat", datetime(2024, 3, 2, 8, tzinfo=UTC)),
        ]
        result = plan_retention(items, weekly=2, min_latest=0)
        self.assertEqual(result["keep"], ["mon", "sun"])
        self.assertEqual(result["reasons"], {"mon": ["weekly"], "sun": ["weekly"]})
        self.assertEqual(result["prune"], ["sat"])

    def test_monthly_bucket_and_year_boundary(self) -> None:
        items = [
            art("jan", datetime(2024, 1, 31, 23, tzinfo=UTC)),
            art("feb", datetime(2024, 2, 1, 0, tzinfo=UTC)),
            art("dec", datetime(2023, 12, 31, 23, tzinfo=UTC)),
        ]
        result = plan_retention(items, monthly=2, min_latest=0)
        self.assertEqual(result["keep"], ["feb", "jan"])
        self.assertEqual(result["prune"], ["dec"])

    def test_multiple_periods_union_with_reasons(self) -> None:
        items = [
            art("d1", datetime(2024, 5, 3, 12, tzinfo=UTC)),
            art("d2", datetime(2024, 5, 2, 12, tzinfo=UTC)),
            art("d3", datetime(2024, 5, 1, 12, tzinfo=UTC)),
        ]
        result = plan_retention(items, hourly=1, daily=2, min_latest=1)
        self.assertEqual(result["keep"], ["d1", "d2"])
        self.assertEqual(result["reasons"], {"d1": ["latest", "hourly", "daily"], "d2": ["daily"]})

    def test_pinned_artifacts_are_always_kept(self) -> None:
        items = [
            art("old-pinned", datetime(2020, 1, 1, tzinfo=UTC), 100, pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), 5),
            art("mid", datetime(2023, 1, 1, tzinfo=UTC), 50),
        ]
        result = plan_retention(items, min_latest=0)
        self.assertEqual(result["keep"], ["old-pinned"])
        self.assertEqual(result["reasons"], {"old-pinned": ["pinned"]})
        self.assertEqual(result["prune"], ["new", "mid"])
        self.assertEqual(result["reclaimed_bytes"], 55)
        self.assertEqual(result["kept_bytes"], 100)

    def test_pinned_defaults_to_false(self) -> None:
        items = [art("a", datetime(2024, 1, 1, tzinfo=UTC), 3), art("b", datetime(2024, 1, 2, tzinfo=UTC), 4)]
        result = plan_retention(items, min_latest=1)
        self.assertEqual(result["prune"], ["a"])

    def test_pinned_artifact_is_not_double_counted_in_reasons(self) -> None:
        items = [art("p", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)]
        result = plan_retention(items, daily=1, min_latest=1)
        self.assertEqual(result["reasons"], {"p": ["pinned", "latest", "daily"]})

    def test_reclaimed_and_kept_bytes_partition_total(self) -> None:
        items = [art(str(i), datetime(2024, 1, i + 1, tzinfo=UTC), size=i * 10) for i in range(6)]
        result = plan_retention(items, daily=2, min_latest=1, hourly=0)
        total = sum(item["size_bytes"] for item in items)
        self.assertEqual(result["reclaimed_bytes"] + result["kept_bytes"], total)
        self.assertEqual(set(result["keep"]) & set(result["prune"]), set())
        for name in result["prune"]:
            self.assertNotIn(name, result["reasons"])

    def test_pinned_and_latest_floor_artifacts_are_never_pruned(self) -> None:
        items = [
            art("a1", datetime(2024, 1, 1, tzinfo=UTC), 1),
            art("a2", datetime(2024, 1, 2, tzinfo=UTC), 2),
            art("a3", datetime(2024, 1, 3, tzinfo=UTC), 4),
            art("p", datetime(2020, 1, 1, tzinfo=UTC), 8, pinned=True),
        ]
        result = plan_retention(items, daily=1, min_latest=2)
        self.assertEqual(result["keep"], ["a3", "a2", "p"])
        self.assertEqual(result["prune"], ["a1"])
        self.assertEqual(result["reclaimed_bytes"], 1)
        self.assertEqual(result["kept_bytes"], 14)
        for protected in ("a3", "a2", "p"):
            self.assertNotIn(protected, result["prune"])

    def test_input_order_does_not_change_result(self) -> None:
        items = [art(str(i), datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(5)]
        forward = plan_retention(items, daily=2)
        backward = plan_retention(list(reversed(items)), daily=2)
        self.assertEqual(forward, backward)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 1, 1))])

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-01-01T00:00:00+00:00")])

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", datetime(2024, 1, 1, tzinfo=UTC))])

    def test_rejects_non_string_name(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art(5, datetime(2024, 1, 1, tzinfo=UTC))])

    def test_rejects_duplicate_names(self) -> None:
        when = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when), art("a", when)])

    def test_rejects_negative_or_bool_size(self) -> None:
        when = datetime(2024, 1, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("a", when, -1)])
        with self.assertRaises(TypeError):
            plan_retention([art("a", when, True)])

    def test_rejects_non_bool_pinned(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", datetime(2024, 1, 1, tzinfo=UTC), pinned="yes")])

    def test_rejects_negative_counts(self) -> None:
        for key in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    plan_retention([], **{key: -1})

    def test_rejects_non_integer_counts(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([], daily=1.5)
        with self.assertRaises(TypeError):
            plan_retention([], weekly=True)

    def test_rejects_non_sequence_and_non_mapping_items(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("abc")
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])


if __name__ == "__main__":
    unittest.main()
