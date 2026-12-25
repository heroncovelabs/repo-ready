import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o1_160 import plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 100, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


# Hand-worked fixture (all UTC):
#   a 2024-05-01 10:30  (ISO week 18, May)
#   b 2024-05-01 10:05  (week 18, May)
#   c 2024-05-01 09:59  (week 18, May)
#   d 2024-04-30 23:59:59 (week 18, April)
#   e 2024-04-30 12:00  (week 18, April)
#   f 2024-03-31 12:00  (ISO week 13, March)
FIXTURE = [
    art("a", datetime(2024, 5, 1, 10, 30, tzinfo=UTC), 100),
    art("b", datetime(2024, 5, 1, 10, 5, tzinfo=UTC), 200),
    art("c", datetime(2024, 5, 1, 9, 59, tzinfo=UTC), 300),
    art("d", datetime(2024, 4, 30, 23, 59, 59, tzinfo=UTC), 400),
    art("e", datetime(2024, 4, 30, 12, 0, tzinfo=UTC), 500),
    art("f", datetime(2024, 3, 31, 12, 0, tzinfo=UTC), 600),
]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        plan = plan_retention(FIXTURE, hourly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a", "c"])
        self.assertEqual(plan["prune"], ["b", "d", "e", "f"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        plan = plan_retention(FIXTURE, daily=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a", "d"])
        self.assertEqual(plan["prune"], ["b", "c", "e", "f"])

    def test_weekly_groups_iso_week(self) -> None:
        plan = plan_retention(FIXTURE, weekly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["prune"], ["b", "c", "d", "e", "f"])

    def test_weekly_second_bucket_is_previous_week(self) -> None:
        plan = plan_retention(FIXTURE, weekly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a", "f"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        plan = plan_retention(FIXTURE, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a", "d"])
        self.assertEqual(plan["prune"], ["b", "c", "e", "f"])

    def test_granularities_combine(self) -> None:
        plan = plan_retention(FIXTURE, hourly=1, daily=1, weekly=1, monthly=1, min_latest=0)
        self.assertEqual(plan["keep"], ["a"])
        plan = plan_retention(FIXTURE, hourly=0, daily=1, monthly=2, min_latest=0)
        self.assertEqual(plan["keep"], ["a", "d"])

    def test_timezone_offsets_are_bucketed_in_utc(self) -> None:
        tz = timezone(timedelta(hours=2))
        # 00:30 at +02:00 is 22:30 UTC on 30 April, so it shares a UTC day with y.
        x = art("x", datetime(2024, 5, 1, 0, 30, tzinfo=tz))
        y = art("y", datetime(2024, 4, 30, 23, 0, tzinfo=UTC))
        plan = plan_retention([x, y], daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["y"])
        self.assertEqual(plan["prune"], ["x"])

    def test_naive_timestamp_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 5, 1, 10))])

    def test_naive_timestamp_on_datetime_without_offset_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("n", datetime(2024, 5, 1, 10, tzinfo=None))], daily=1)


class TestProtection(unittest.TestCase):
    def test_zero_counts_keep_only_min_latest_floor(self) -> None:
        plan = plan_retention(FIXTURE, min_latest=2)
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["protected"], ["a", "b"])
        self.assertEqual(plan["prune"], ["c", "d", "e", "f"])

    def test_default_floor_keeps_newest_even_with_zero_counts(self) -> None:
        plan = plan_retention(FIXTURE)
        self.assertEqual(plan["keep"], ["a"])
        self.assertEqual(plan["protected"], ["a"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        pinned = [
            art("a", datetime(2024, 5, 1, 10, 30, tzinfo=UTC), 100),
            art("f", datetime(2024, 3, 31, 12, 0, tzinfo=UTC), 600, pinned=True),
        ]
        plan = plan_retention(pinned, min_latest=0)
        self.assertEqual(plan["keep"], ["f"])
        self.assertEqual(plan["prune"], ["a"])
        self.assertEqual(plan["protected"], ["f"])

    def test_pinned_is_not_counted_against_retention_buckets(self) -> None:
        items = [
            art("old", datetime(2024, 1, 1, tzinfo=UTC), 10, pinned=True),
            art("new", datetime(2024, 5, 1, tzinfo=UTC), 20),
        ]
        plan = plan_retention(items, daily=1, min_latest=0)
        self.assertEqual(plan["keep"], ["new", "old"])
        self.assertEqual(plan["protected"], ["old"])

    def test_pinned_and_protected_never_marked_for_deletion(self) -> None:
        items = [
            art(f"p{i}", datetime(2024, 1, i + 1, tzinfo=UTC), 1, pinned=i % 2 == 0)
            for i in range(10)
        ]
        plan = plan_retention(items, min_latest=3)
        pinned_names = {item["name"] for item in items if item["pinned"]}
        self.assertTrue(pinned_names.isdisjoint(plan["prune"]))
        self.assertTrue(set(plan["protected"]).isdisjoint(plan["prune"]))
        self.assertTrue(set(plan["protected"]) <= set(plan["keep"]))


class TestBytesAndShape(unittest.TestCase):
    def test_reclaimed_bytes_sum_pruned_sizes(self) -> None:
        plan = plan_retention(FIXTURE, hourly=2, min_latest=0)
        self.assertEqual(plan["reclaimed_bytes"], 200 + 400 + 500 + 600)
        self.assertEqual(plan["kept_bytes"], 100 + 300)

    def test_bytes_with_pinned_override(self) -> None:
        items = [
            art("a", datetime(2024, 5, 1, 10, 30, tzinfo=UTC), 100),
            art("f", datetime(2024, 3, 31, 12, 0, tzinfo=UTC), 600, pinned=True),
        ]
        plan = plan_retention(items, min_latest=0)
        self.assertEqual(plan["reclaimed_bytes"], 100)
        self.assertEqual(plan["kept_bytes"], 600)

    def test_every_artifact_is_classified_once(self) -> None:
        plan = plan_retention(FIXTURE, daily=1, weekly=1, min_latest=1)
        self.assertEqual(sorted(plan["keep"] + plan["prune"]), sorted(i["name"] for i in FIXTURE))

    def test_empty_input(self) -> None:
        plan = plan_retention([], daily=3, min_latest=2)
        self.assertEqual(
            plan,
            {
                "keep": [],
                "prune": [],
                "protected": [],
                "reclaimed_bytes": 0,
                "kept_bytes": 0,
            },
        )

    def test_min_latest_larger_than_input(self) -> None:
        plan = plan_retention(FIXTURE[:2], min_latest=10)
        self.assertEqual(plan["keep"], ["a", "b"])
        self.assertEqual(plan["prune"], [])

    def test_input_order_does_not_matter(self) -> None:
        forward = plan_retention(FIXTURE, daily=2, min_latest=1)
        backward = plan_retention(list(reversed(FIXTURE)), daily=2, min_latest=1)
        self.assertEqual(forward, backward)


class TestValidation(unittest.TestCase):
    def test_rejects_non_sequence(self) -> None:
        for value in ("abc", b"x", {"a": 1}, None, 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    plan_retention(value)

    def test_rejects_non_mapping_artifact(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not a mapping"])

    def test_rejects_empty_or_non_string_name(self) -> None:
        when = datetime(2024, 5, 1, tzinfo=UTC)
        for name in ("", "   ", None, 7):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    plan_retention([{"name": name, "created_at": when, "size_bytes": 1}])

    def test_rejects_duplicate_names(self) -> None:
        when = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when), art("x", when)])

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([{"name": "x", "created_at": "2024-05-01", "size_bytes": 1}])

    def test_rejects_bad_size(self) -> None:
        when = datetime(2024, 5, 1, tzinfo=UTC)
        with self.assertRaises(ValueError):
            plan_retention([art("x", when, size=-1)])
        with self.assertRaises(TypeError):
            plan_retention([art("x", when, size=1.5)])
        with self.assertRaises(TypeError):
            plan_retention([art("x", when, size=True)])

    def test_rejects_non_bool_pinned(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention([art("x", datetime(2024, 5, 1, tzinfo=UTC), pinned="yes")])

    def test_rejects_bad_counts(self) -> None:
        for kwargs in (
            {"hourly": -1},
            {"daily": -1},
            {"weekly": -1},
            {"monthly": -1},
            {"min_latest": -1},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    plan_retention(FIXTURE, **kwargs)
        for kwargs in ({"daily": 1.0}, {"weekly": True}, {"min_latest": "2"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(TypeError):
                    plan_retention(FIXTURE, **kwargs)


if __name__ == "__main__":
    unittest.main()
