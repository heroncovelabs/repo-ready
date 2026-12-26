import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d26o8a_040 import RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


class TestRetentionPlanner(unittest.TestCase):
    def test_hourly_buckets_keep_newest_per_hour(self) -> None:
        arts = [
            art("a", datetime(2024, 1, 1, 10, 30, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 1, 10, 5, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 1, 9, 10, tzinfo=UTC), 4),
            art("d", datetime(2024, 1, 1, 8, 0, tzinfo=UTC), 8),
        ]
        result = plan_retention(arts, RetentionPolicy(hourly=2))
        self.assertEqual(result["keep"], ["a", "c"])
        self.assertEqual(result["prune"], ["b", "d"])
        self.assertEqual(result["reclaimed_bytes"], 10)
        self.assertEqual(result["reasons"], {"a": ["latest", "hourly"], "c": ["hourly"]})

    def test_daily_buckets_and_utc_day_boundary(self) -> None:
        arts = [
            art("a", datetime(2024, 1, 3, 12, 0, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 3, 8, 0, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 2, 0, 0, tzinfo=UTC), 4),
            art("d", datetime(2024, 1, 1, 23, 59, tzinfo=UTC), 8),
        ]
        result = plan_retention(arts, RetentionPolicy(daily=2))
        self.assertEqual(result["keep"], ["a", "c"])
        self.assertEqual(result["prune"], ["b", "d"])
        self.assertEqual(result["reclaimed_bytes"], 10)

    def test_weekly_buckets_use_iso_weeks(self) -> None:
        # 2024-01-07 (Sunday) and 2024-01-01 (Monday) are ISO week 1;
        # 2024-01-08 (Monday) starts ISO week 2.
        arts = [
            art("u", datetime(2024, 1, 8, 0, 30, tzinfo=UTC), 1),
            art("w", datetime(2024, 1, 7, 23, 0, tzinfo=UTC), 2),
            art("v", datetime(2024, 1, 1, 10, 0, tzinfo=UTC), 4),
        ]
        one = plan_retention(arts, RetentionPolicy(weekly=1))
        self.assertEqual(one["keep"], ["u"])
        self.assertEqual(one["prune"], ["w", "v"])
        self.assertEqual(one["reclaimed_bytes"], 6)

        two = plan_retention(arts, RetentionPolicy(weekly=2))
        self.assertEqual(two["keep"], ["u", "w"])
        self.assertEqual(two["prune"], ["v"])
        self.assertEqual(two["reclaimed_bytes"], 4)

    def test_monthly_boundary_between_january_and_february(self) -> None:
        arts = [
            art("f", datetime(2024, 2, 1, 0, 0, tzinfo=UTC), 1),
            art("j", datetime(2024, 1, 31, 23, 59, tzinfo=UTC), 2),
            art("k", datetime(2024, 1, 1, 0, 0, tzinfo=UTC), 4),
        ]
        result = plan_retention(arts, RetentionPolicy(monthly=2))
        self.assertEqual(result["keep"], ["f", "j"])
        self.assertEqual(result["prune"], ["k"])
        self.assertEqual(result["reclaimed_bytes"], 4)

    def test_non_utc_offsets_are_converted_before_bucketing(self) -> None:
        # 2024-01-01 01:00 at +02:00 is 2023-12-31 23:00 UTC.
        plus_two = datetime(2024, 1, 1, 1, 0, tzinfo=timezone(timedelta(hours=2)))
        arts = [
            art("local", plus_two, 1),
            art("utc", datetime(2023, 12, 31, 22, 0, tzinfo=UTC), 2),
        ]
        result = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(result["keep"], ["local"])
        self.assertEqual(result["prune"], ["utc"])

    def test_pinned_artifact_survives_zero_counts(self) -> None:
        arts = [
            art("old", datetime(2020, 1, 1, tzinfo=UTC), 100, pinned=True),
            art("new", datetime(2024, 1, 1, tzinfo=UTC), 7),
        ]
        result = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(result["keep"], ["old"])
        self.assertEqual(result["prune"], ["new"])
        self.assertEqual(result["reclaimed_bytes"], 7)
        self.assertEqual(result["reasons"], {"old": ["pinned"]})

    def test_pinned_and_latest_reasons_both_listed(self) -> None:
        arts = [
            art("new", datetime(2024, 1, 2, tzinfo=UTC), 1),
            art("old", datetime(2024, 1, 1, tzinfo=UTC), 2, pinned=True),
        ]
        result = plan_retention(arts, RetentionPolicy())
        self.assertEqual(result["keep"], ["new", "old"])
        self.assertEqual(result["reasons"]["old"], ["pinned"])
        self.assertEqual(result["reasons"]["new"], ["latest"])

    def test_min_latest_floor_protects_newest_even_with_zero_counts(self) -> None:
        arts = [
            art("a", datetime(2024, 1, 3, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 2),
            art("c", datetime(2024, 1, 1, tzinfo=UTC), 4),
        ]
        result = plan_retention(arts, RetentionPolicy(min_latest=2))
        self.assertEqual(result["keep"], ["a", "b"])
        self.assertEqual(result["prune"], ["c"])
        self.assertEqual(result["reclaimed_bytes"], 4)
        self.assertEqual(result["reasons"]["a"], ["latest"])

    def test_default_policy_keeps_only_latest(self) -> None:
        arts = [
            art("a", datetime(2024, 1, 3, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 2),
        ]
        result = plan_retention(arts)
        self.assertEqual(result["keep"], ["a"])
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["reclaimed_bytes"], 2)

    def test_bucket_reason_combines_with_latest(self) -> None:
        arts = [
            art("a", datetime(2024, 1, 3, 12, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 3, 8, tzinfo=UTC), 2),
        ]
        result = plan_retention(arts, RetentionPolicy(daily=1))
        self.assertEqual(result["reasons"]["a"], ["latest", "daily"])
        self.assertEqual(result["prune"], ["b"])

    def test_empty_input_yields_empty_plan(self) -> None:
        result = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(
            result,
            {"keep": [], "prune": [], "reclaimed_bytes": 0, "reasons": {}},
        )

    def test_pinned_artifacts_never_pruned(self) -> None:
        arts = [
            art("p", datetime(2019, 6, 1, tzinfo=UTC), 5, pinned=True),
            art("a", datetime(2024, 1, 3, tzinfo=UTC), 1),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 2),
        ]
        result = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertNotIn("p", result["prune"])
        self.assertEqual(result["prune"], ["a", "b"])
        self.assertEqual(result["reclaimed_bytes"], 3)

    def test_protected_artifacts_never_marked_for_deletion(self) -> None:
        arts = [
            art("p1", datetime(2019, 1, 1, tzinfo=UTC), 1, pinned=True),
            art("p2", datetime(2019, 1, 2, tzinfo=UTC), 2, pinned=True),
            art("a", datetime(2024, 1, 3, tzinfo=UTC), 4),
            art("b", datetime(2024, 1, 2, tzinfo=UTC), 8),
            art("c", datetime(2024, 1, 1, tzinfo=UTC), 16),
        ]
        result = plan_retention(arts, RetentionPolicy(min_latest=2))
        protected = {"p1", "p2", "a", "b"}
        self.assertTrue(protected.isdisjoint(result["prune"]))
        self.assertEqual(sorted(result["keep"] + result["prune"]), sorted(a["name"] for a in arts))
        self.assertEqual(result["prune"], ["c"])
        self.assertEqual(result["reclaimed_bytes"], 16)

    def test_rejects_malformed_artifacts(self) -> None:
        good = art("a", datetime(2024, 1, 1, tzinfo=UTC))
        cases = [
            ("naive timestamp", [dict(good, created_at=datetime(2024, 1, 1))], ValueError),
            ("empty name", [dict(good, name="  ")], ValueError),
            ("duplicate names", [good, dict(good)], ValueError),
            ("negative size", [dict(good, size_bytes=-1)], ValueError),
            ("missing key", [{"name": "x", "created_at": good["created_at"]}], ValueError),
            ("string timestamp", [dict(good, created_at="2024-01-01")], TypeError),
            ("float size", [dict(good, size_bytes=1.5)], TypeError),
            ("bool size", [dict(good, size_bytes=True)], TypeError),
            ("non-bool pin", [dict(good, pinned="yes")], TypeError),
            ("non-mapping item", ["a"], TypeError),
            ("mapping input", {"a": good}, TypeError),
            ("string input", "abc", TypeError),
        ]
        for label, arts, error in cases:
            with self.subTest(label):
                with self.assertRaises(error):
                    plan_retention(arts)

    def test_rejects_invalid_policy(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(TypeError):
            RetentionPolicy(hourly=True)
        with self.assertRaises(TypeError):
            RetentionPolicy(monthly=1.0)
        with self.assertRaises(TypeError):
            plan_retention([], policy={"daily": 1})


if __name__ == "__main__":
    unittest.main()
