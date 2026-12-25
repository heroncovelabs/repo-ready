import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d25o5_140 import RetentionPolicy, plan_retention

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 1, pinned: bool = False) -> dict:
    return {"name": name, "created_at": when, "size_bytes": size, "pinned": pinned}


def utc(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


class TestRetentionPolicy(unittest.TestCase):
    def test_defaults(self) -> None:
        policy = RetentionPolicy()
        self.assertEqual(
            (policy.hourly, policy.daily, policy.weekly, policy.monthly, policy.min_latest),
            (0, 0, 0, 0, 1),
        )

    def test_rejects_negative_counts(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)
        with self.assertRaises(ValueError):
            RetentionPolicy(min_latest=-1)

    def test_rejects_non_int_counts(self) -> None:
        with self.assertRaises(TypeError):
            RetentionPolicy(weekly=1.5)
        with self.assertRaises(TypeError):
            RetentionPolicy(monthly=True)


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("a", utc(2024, 5, 1, 10, 30), size=1),
            art("b", utc(2024, 5, 1, 10, 10), size=10),
            art("c", utc(2024, 5, 1, 9, 50), size=100),
            art("d", utc(2024, 5, 1, 8, 0), size=1000),
        ]
        result = plan_retention(artifacts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(result["keep"], ["a", "c"])
        self.assertEqual(result["prune"], ["b", "d"])
        self.assertEqual(result["reclaimed_bytes"], 1010)
        self.assertEqual(result["kept_bytes"], 101)

    def test_daily_keeps_newest_per_day(self) -> None:
        artifacts = [
            art("d3-early", utc(2024, 5, 3, 8)),
            art("d3-late", utc(2024, 5, 3, 20)),
            art("d2", utc(2024, 5, 2, 12)),
            art("d1", utc(2024, 5, 1, 12)),
        ]
        result = plan_retention(artifacts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(result["keep"], ["d3-late", "d2"])
        self.assertEqual(result["prune"], ["d3-early", "d1"])

    def test_weekly_uses_iso_week_boundary(self) -> None:
        # 2024-05-05 is a Sunday (ISO week 18); 2024-05-06 starts ISO week 19.
        artifacts = [
            art("w19", utc(2024, 5, 6, 0, 0)),
            art("w18-late", utc(2024, 5, 5, 23, 59)),
            art("w18-early", utc(2024, 5, 5, 10, 0)),
            art("w17", utc(2024, 4, 28, 23, 59)),
        ]
        result = plan_retention(artifacts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(result["keep"], ["w19", "w18-late"])
        self.assertEqual(result["prune"], ["w18-early", "w17"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        artifacts = [
            art("may-end", utc(2024, 5, 31, 23)),
            art("may-start", utc(2024, 5, 1, 0)),
            art("apr-end", utc(2024, 4, 30, 23, 59)),
            art("mar", utc(2024, 3, 15)),
        ]
        result = plan_retention(artifacts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(result["keep"], ["may-end", "apr-end"])
        self.assertEqual(result["prune"], ["may-start", "mar"])

    def test_timezone_offsets_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        # 2024-05-01 01:30 at +02:00 is 2024-04-30 23:30 UTC, the previous UTC day.
        local = datetime(2024, 5, 1, 1, 30, tzinfo=plus_two)
        artifacts = [art("utc-may-1", utc(2024, 5, 1, 1)), art("local", local)]
        result = plan_retention(artifacts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(result["keep"], ["utc-may-1"])
        self.assertEqual(result["prune"], ["local"])

        result = plan_retention(artifacts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(result["keep"], ["utc-may-1", "local"])

    def test_counts_are_independent_of_input_order(self) -> None:
        artifacts = [
            art("x", utc(2024, 5, 1, 12)),
            art("y", utc(2024, 5, 2, 12)),
            art("z", utc(2024, 5, 3, 12)),
        ]
        policy = RetentionPolicy(daily=2, min_latest=0)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)
        self.assertEqual(forward["keep"], ["z", "y"])


class TestProtection(unittest.TestCase):
    def test_pinned_artifacts_survive_zero_counts(self) -> None:
        artifacts = [
            art("old-pinned", utc(2023, 1, 1), size=7, pinned=True),
            art("new", utc(2024, 5, 1), size=3),
            art("mid", utc(2024, 2, 1), size=5),
        ]
        result = plan_retention(artifacts, RetentionPolicy(min_latest=0))
        self.assertEqual(result["keep"], ["old-pinned"])
        self.assertEqual(result["prune"], ["new", "mid"])
        self.assertEqual(result["reclaimed_bytes"], 8)
        self.assertEqual(result["kept_bytes"], 7)

    def test_min_latest_floor_applies_with_zero_counts(self) -> None:
        artifacts = [
            art("oldest", utc(2024, 1, 1), size=1),
            art("middle", utc(2024, 2, 1), size=2),
            art("newest", utc(2024, 3, 1), size=4),
        ]
        result = plan_retention(artifacts, RetentionPolicy(min_latest=2))
        self.assertEqual(result["keep"], ["newest", "middle"])
        self.assertEqual(result["prune"], ["oldest"])
        self.assertEqual(result["reclaimed_bytes"], 1)

    def test_zero_policy_prunes_everything_unprotected(self) -> None:
        artifacts = [art("a", utc(2024, 1, 1), size=4), art("b", utc(2024, 1, 2), size=6)]
        result = plan_retention(artifacts, RetentionPolicy(min_latest=0))
        self.assertEqual(result["keep"], [])
        self.assertEqual(result["prune"], ["b", "a"])
        self.assertEqual(result["reclaimed_bytes"], 10)
        self.assertEqual(result["kept_bytes"], 0)

    def test_default_policy_keeps_latest_one(self) -> None:
        artifacts = [art("a", utc(2024, 1, 1), size=4), art("b", utc(2024, 1, 2), size=6)]
        result = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(result["keep"], ["b"])
        self.assertEqual(result["prune"], ["a"])

    def test_pinned_artifact_is_never_pruned_alongside_buckets(self) -> None:
        artifacts = [
            art("pinned-old", utc(2022, 6, 1), size=100, pinned=True),
            art("recent", utc(2024, 5, 1), size=1),
            art("stale", utc(2023, 6, 1), size=50),
        ]
        result = plan_retention(artifacts, RetentionPolicy(daily=1, min_latest=0))
        self.assertIn("pinned-old", result["keep"])
        self.assertNotIn("pinned-old", result["prune"])
        self.assertEqual(result["prune"], ["stale"])
        self.assertEqual(result["reclaimed_bytes"], 50)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_and_kept_bytes_cover_every_artifact(self) -> None:
        artifacts = [
            art("a", utc(2024, 5, 3), size=11),
            art("b", utc(2024, 5, 2), size=22),
            art("c", utc(2024, 5, 1), size=33, pinned=True),
        ]
        result = plan_retention(artifacts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(result["keep"], ["a", "c"])
        self.assertEqual(result["prune"], ["b"])
        self.assertEqual(result["reclaimed_bytes"], 22)
        self.assertEqual(result["kept_bytes"], 44)
        self.assertEqual(result["reclaimed_bytes"] + result["kept_bytes"], 66)

    def test_empty_input(self) -> None:
        result = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual(
            result, {"keep": [], "prune": [], "reclaimed_bytes": 0, "kept_bytes": 0}
        )

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        artifacts = [
            art(f"n{i}", utc(2024, 5, 1) + timedelta(hours=i), size=i + 1, pinned=(i % 4 == 0))
            for i in range(12)
        ]
        policy = RetentionPolicy(hourly=2, daily=1, min_latest=3)
        result = plan_retention(artifacts, policy)
        pinned = {item["name"] for item in artifacts if item["pinned"]}
        newest_three = {"n11", "n10", "n9"}
        self.assertTrue(pinned.isdisjoint(result["prune"]))
        self.assertTrue(newest_three.isdisjoint(result["prune"]))


class TestValidation(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", datetime(2024, 5, 1))], RetentionPolicy())

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention(
                [art("a", utc(2024, 5, 1)), art("a", utc(2024, 5, 2))], RetentionPolicy()
            )

    def test_rejects_empty_name(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("  ", utc(2024, 5, 1))], RetentionPolicy())

    def test_rejects_negative_size(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("a", utc(2024, 5, 1), size=-1)], RetentionPolicy())

    def test_rejects_bad_types(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention("not-a-list", RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention(["not-a-mapping"], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([art("a", utc(2024, 5, 1), size=True)], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([art("a", utc(2024, 5, 1), pinned=1)], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([art("a", "2024-05-01")], RetentionPolicy())
        with self.assertRaises(TypeError):
            plan_retention([], {"daily": 1})


if __name__ == "__main__":
    unittest.main()
