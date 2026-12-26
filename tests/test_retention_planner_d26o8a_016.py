import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_016 import plan_retention

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # Friday


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


class TestRetentionPlanner(unittest.TestCase):
    def test_latest_floor_keeps_newest_when_counts_are_zero(self) -> None:
        arts = [
            art("a", BASE - timedelta(days=3), 5),
            art("b", BASE - timedelta(days=1), 7),
            art("c", BASE, 11),
        ]
        plan = plan_retention(arts)
        self.assertEqual(plan["keep"], ["c"])
        self.assertEqual(plan["prune"], ["b", "a"])
        self.assertEqual(plan["kept_bytes"], 11)
        self.assertEqual(plan["reclaimed_bytes"], 12)

    def test_latest_zero_and_counts_zero_prunes_everything(self) -> None:
        arts = [art("a", BASE, 4), art("b", BASE - timedelta(hours=1), 6)]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], [])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["kept_bytes"], 0)
        self.assertEqual(plan["reclaimed_bytes"], 10)

    def test_latest_floor_larger_than_input(self) -> None:
        plan = plan_retention([art("a", BASE)], latest=5)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], [])

    def test_latest_keeps_n_newest(self) -> None:
        arts = [art(f"x{i}", BASE - timedelta(days=i)) for i in range(4)]
        plan = plan_retention(arts, latest=2)
        self.assertEqual(plan["keep"], ["x0", "x1"])
        self.assertEqual(plan["prune"], ["x2", "x3"])

    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
            art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
            art("h09", datetime(2024, 3, 15, 9, 59, tzinfo=UTC)),
            art("h08", datetime(2024, 3, 15, 8, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(plan["keep"], ["h10b", "h09"])
        self.assertEqual(plan["prune"], ["h10a", "h08"])

    def test_hour_boundary_splits_buckets(self) -> None:
        arts = [
            art("end", datetime(2024, 3, 15, 10, 59, 59, tzinfo=UTC)),
            art("start", datetime(2024, 3, 15, 11, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, hourly=2, latest=0)
        self.assertEqual(plan["keep"], ["start", "end"])
        self.assertEqual(plan["prune"], [])

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        arts = [
            art("d15", datetime(2024, 3, 15, 0, 0, tzinfo=UTC)),
            art("d14late", datetime(2024, 3, 14, 23, 59, tzinfo=UTC)),
            art("d14early", datetime(2024, 3, 14, 1, 0, tzinfo=UTC)),
            art("d13", datetime(2024, 3, 13, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, latest=0)
        self.assertEqual(plan["keep"], ["d15", "d14late"])
        self.assertEqual(plan["prune"], ["d14early", "d13"])

    def test_timezone_aware_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC.
        local = datetime(2024, 3, 15, 1, 30, tzinfo=plus_two)
        arts = [
            art("local", local),
            art("utc-day", datetime(2024, 3, 14, 20, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=1, latest=0)
        # Both fall on UTC day 14; the newer instant (23:30 UTC) wins.
        self.assertEqual(plan["keep"], ["local"])
        self.assertEqual(plan["prune"], ["utc-day"])

    def test_weekly_uses_iso_weeks_with_monday_boundary(self) -> None:
        sunday = datetime(2024, 3, 17, 23, 0, tzinfo=UTC)  # ISO week 11
        monday = datetime(2024, 3, 18, 1, 0, tzinfo=UTC)  # ISO week 12
        arts = [art("sun", sunday), art("mon", monday)]
        plan = plan_retention(arts, weekly=2, latest=0)
        self.assertEqual(plan["keep"], ["mon", "sun"])
        plan = plan_retention(arts, weekly=1, latest=0)
        self.assertEqual(plan["keep"], ["mon"])
        self.assertEqual(plan["prune"], ["sun"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            art("mar", datetime(2024, 3, 1, 0, 0, tzinfo=UTC)),
            art("feb-late", datetime(2024, 2, 29, 23, 0, tzinfo=UTC)),
            art("feb-early", datetime(2024, 2, 1, 0, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["mar", "feb-late"])
        self.assertEqual(plan["prune"], ["feb-early"])

    def test_bucket_counts_limit_how_many_buckets_are_kept(self) -> None:
        arts = [art(f"d{i}", BASE - timedelta(days=i)) for i in range(5)]
        plan = plan_retention(arts, daily=3, latest=0)
        self.assertEqual(plan["keep"], ["d0", "d1", "d2"])
        self.assertEqual(plan["prune"], ["d3", "d4"])

    def test_union_of_rules_is_kept(self) -> None:
        arts = [
            art("new", BASE),
            art("older-day", BASE - timedelta(days=1)),
            art("old-month", datetime(2023, 12, 31, 12, 0, tzinfo=UTC)),
        ]
        plan = plan_retention(arts, daily=2, monthly=2, latest=0)
        self.assertEqual(plan["keep"], ["new", "older-day", "old-month"])
        self.assertEqual(plan["prune"], [])

    def test_pinned_artifacts_are_always_kept(self) -> None:
        arts = [
            art("pinned-old", BASE - timedelta(days=400), 100, pinned=True),
            art("a", BASE, 1),
            art("b", BASE - timedelta(days=1), 2),
        ]
        plan = plan_retention(arts, latest=0)
        self.assertEqual(plan["keep"], ["pinned-old"])
        self.assertEqual(plan["prune"], ["a", "b"])
        self.assertEqual(plan["kept_bytes"], 100)
        self.assertEqual(plan["reclaimed_bytes"], 3)

    def test_pinned_default_is_false(self) -> None:
        item = {"name": "a", "created_at": BASE, "size_bytes": 3}
        plan = plan_retention([item, art("b", BASE - timedelta(days=1), 4)], latest=1)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b"])

    def test_pinned_artifact_does_not_consume_bucket_slot_needed_elsewhere(self) -> None:
        arts = [
            art("pin", BASE, 1, pinned=True),
            art("other", BASE - timedelta(hours=1), 2),
        ]
        plan = plan_retention(arts, hourly=1, latest=0)
        self.assertEqual(plan["keep"], ["pin"])
        self.assertEqual(plan["prune"], ["other"])

    def test_no_pinned_or_floor_artifact_is_ever_pruned(self) -> None:
        arts = [art(f"p{i}", BASE - timedelta(days=i), 1, pinned=i % 3 == 0) for i in range(12)]
        plan = plan_retention(arts, latest=2)
        pinned_names = {item["name"] for item in arts if item["pinned"]}
        self.assertEqual(pinned_names, {"p0", "p3", "p6", "p9"})
        self.assertTrue(pinned_names.issubset(plan["keep"]))
        self.assertTrue(pinned_names.isdisjoint(plan["prune"]))
        self.assertIn("p1", plan["keep"])
        self.assertTrue(set(plan["keep"]).isdisjoint(plan["prune"]))
        self.assertEqual(len(plan["keep"]) + len(plan["prune"]), len(arts))

    def test_byte_totals_match_partition(self) -> None:
        arts = [art(f"s{i}", BASE - timedelta(days=i), size=(i + 1) * 100) for i in range(4)]
        plan = plan_retention(arts, daily=1, latest=1)
        self.assertEqual(plan["keep"], ["s0"])
        self.assertEqual(plan["kept_bytes"], 100)
        self.assertEqual(plan["reclaimed_bytes"], 200 + 300 + 400)

    def test_empty_input(self) -> None:
        self.assertEqual(
            plan_retention([], daily=3),
            {"keep": [], "prune": [], "kept_bytes": 0, "reclaimed_bytes": 0},
        )

    def test_input_order_does_not_change_result(self) -> None:
        arts = [art(f"o{i}", BASE - timedelta(hours=i * 7), i + 1) for i in range(6)]
        forward = plan_retention(arts, hourly=2, daily=2, latest=1)
        backward = plan_retention(list(reversed(arts)), hourly=2, daily=2, latest=1)
        self.assertEqual(forward, backward)


class TestRetentionPlannerValidation(unittest.TestCase):
    def test_rejects_non_sequence_artifacts(self) -> None:
        for value in (None, "abc", {"name": "a"}, 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    plan_retention(value)

    def test_rejects_non_mapping_artifact(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not-a-mapping"])

    def test_rejects_missing_fields(self) -> None:
        for key in ("name", "created_at", "size_bytes"):
            item = art("a", BASE)
            del item[key]
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    plan_retention([item])

    def test_rejects_blank_or_non_string_name(self) -> None:
        for name in ("", "   ", 7):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    plan_retention([art(name, BASE)])

    def test_rejects_naive_or_non_datetime_timestamp(self) -> None:
        for when in (datetime(2024, 3, 15, 12, 0), "2024-03-15", None):
            with self.subTest(when=when):
                with self.assertRaises(ValueError):
                    plan_retention([art("a", when)])

    def test_rejects_bad_sizes(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE, -1)])
        for size in (1.5, "10", True):
            with self.subTest(size=size):
                with self.assertRaises(TypeError):
                    plan_retention([art("a", BASE, size)])

    def test_rejects_non_boolean_pinned(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("a", BASE, 1, pinned="yes")])

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", BASE), art("a", BASE - timedelta(days=1))])

    def test_rejects_negative_counts(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "latest"):
            with self.subTest(label=label):
                with self.assertRaises(ValueError):
                    plan_retention([art("a", BASE)], **{label: -1})

    def test_rejects_non_integer_counts(self) -> None:
        for label in ("hourly", "daily", "weekly", "monthly", "latest"):
            for value in (1.0, True):
                with self.subTest(label=label, value=value):
                    with self.assertRaises(TypeError):
                        plan_retention([art("a", BASE)], **{label: value})


if __name__ == "__main__":
    unittest.main()
