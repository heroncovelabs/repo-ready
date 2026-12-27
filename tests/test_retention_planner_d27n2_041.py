import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27n2_041 import (
    Artifact,
    RetentionError,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def at(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            Artifact("h10a", at(2026, 1, 1, 10, 5)),
            Artifact("h10b", at(2026, 1, 1, 10, 50)),
            Artifact("h09", at(2026, 1, 1, 9, 30)),
            Artifact("h08", at(2026, 1, 1, 8, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h09"])
        self.assertEqual(names(plan.prune), ["h10a", "h08"])

    def test_daily_boundary_at_utc_midnight(self) -> None:
        arts = [
            Artifact("day2", at(2026, 3, 2, 0, 0)),
            Artifact("day1-late", at(2026, 3, 1, 23, 59)),
            Artifact("day1-early", at(2026, 3, 1, 0, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["day2", "day1-late"])
        self.assertEqual(names(plan.prune), ["day1-early"])

    def test_weekly_uses_iso_week_monday_boundary(self) -> None:
        # 2026-03-01 is a Sunday (ISO week 9); 2026-03-02 is Monday (week 10).
        arts = [
            Artifact("mon-w10", at(2026, 3, 2, 0, 0)),
            Artifact("sun-w9", at(2026, 3, 1, 23, 0)),
            Artifact("mon-w9", at(2026, 2, 23, 6, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon-w10", "sun-w9"])
        self.assertEqual(names(plan.prune), ["mon-w9"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        arts = [
            Artifact("jan31", at(2026, 1, 31, 23, 59)),
            Artifact("feb1", at(2026, 2, 1, 0, 0)),
            Artifact("jan1", at(2026, 1, 1, 0, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["feb1", "jan31"])
        self.assertEqual(names(plan.prune), ["jan1"])

    def test_year_boundary_is_a_new_month(self) -> None:
        arts = [
            Artifact("new", at(2027, 1, 1, 0, 0)),
            Artifact("old", at(2026, 12, 31, 23, 59)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["new", "old"])

    def test_counts_limit_number_of_buckets(self) -> None:
        arts = [Artifact(f"d{i}", at(2026, 5, i, 12)) for i in range(1, 6)]
        plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
        self.assertEqual(names(plan.keep), ["d5", "d4", "d3"])
        self.assertEqual(names(plan.prune), ["d2", "d1"])

    def test_combined_gfs_rules_union(self) -> None:
        arts = [
            Artifact("a", at(2026, 6, 1, 10)),
            Artifact("b", at(2026, 6, 1, 9)),
            Artifact("c", at(2026, 5, 31, 9)),
            Artifact("d", at(2026, 4, 1, 9)),
        ]
        policy = RetentionPolicy(hourly=2, daily=2, monthly=2, min_latest=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(names(plan.keep), ["a", "b", "c"])
        self.assertEqual(names(plan.prune), ["d"])
        self.assertEqual(plan.reclaimed_bytes, 0)


class TestSafetyAndPins(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        arts = [
            Artifact("old", at(2025, 1, 1), size_bytes=10),
            Artifact("new", at(2026, 1, 1), size_bytes=20),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), ["new"])
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.reclaimed_bytes, 10)

    def test_min_latest_protects_several(self) -> None:
        arts = [Artifact(f"a{i}", at(2026, 1, i + 1)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a3", "a2", "a1"])
        self.assertEqual(names(plan.prune), ["a0"])

    def test_pinned_artifact_is_never_pruned(self) -> None:
        arts = [
            Artifact("pinned-old", at(2020, 1, 1), size_bytes=500, pinned=True),
            Artifact("new", at(2026, 1, 1), size_bytes=1),
            Artifact("old", at(2021, 1, 1), size_bytes=7),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("pinned-old", names(plan.keep))
        self.assertNotIn("pinned-old", names(plan.prune))
        self.assertEqual(names(plan.prune), ["old"])
        self.assertEqual(plan.reclaimed_bytes, 7)
        self.assertIn("pinned-old", plan.protected)

    def test_all_pinned_with_zero_retention(self) -> None:
        arts = [
            Artifact("p1", at(2026, 1, 1), size_bytes=3, pinned=True),
            Artifact("p2", at(2026, 1, 2), size_bytes=4, pinned=True),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.protected, ("p1", "p2"))

    def test_nothing_protected_and_nothing_kept_prunes_all(self) -> None:
        arts = [
            Artifact("x", at(2026, 1, 1), size_bytes=5),
            Artifact("y", at(2026, 1, 2), size_bytes=6),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["y", "x"])
        self.assertEqual(plan.reclaimed_bytes, 11)

    def test_protected_names_never_overlap_prune(self) -> None:
        arts = [Artifact(f"a{i}", at(2026, 1, i + 1), pinned=(i == 0)) for i in range(6)]
        plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=1))
        pruned = set(names(plan.prune))
        self.assertTrue(pruned.isdisjoint(plan.protected))
        self.assertNotIn("a0", pruned)


class TestTimezonesAndValidation(unittest.TestCase):
    def test_offset_timestamps_are_normalised_to_utc(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        art = Artifact("x", datetime(2026, 1, 1, 2, 30, tzinfo=plus_two))
        self.assertEqual(art.created_at, at(2026, 1, 1, 0, 30))
        self.assertEqual(art.created_at.utcoffset(), timedelta(0))

    def test_offset_moves_bucket_membership(self) -> None:
        # 2026-01-01 01:00 at UTC-5 is 2026-01-01 06:00 UTC, the same day.
        minus_five = timezone(timedelta(hours=-5))
        arts = [
            Artifact("local", datetime(2025, 12, 31, 21, 0, tzinfo=minus_five)),
            Artifact("utc-early", at(2026, 1, 1, 1, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc-early"])

    def test_naive_datetime_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("x", datetime(2026, 1, 1))

    def test_empty_name_rejected(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(RetentionError):
                Artifact(bad, at(2026, 1, 1))  # type: ignore[arg-type]

    def test_negative_or_non_int_size_rejected(self) -> None:
        for bad in (-1, 1.5, "3", True):
            with self.subTest(bad=bad), self.assertRaises(RetentionError):
                Artifact("x", at(2026, 1, 1), size_bytes=bad)  # type: ignore[arg-type]

    def test_pinned_must_be_bool(self) -> None:
        with self.assertRaises(RetentionError):
            Artifact("x", at(2026, 1, 1), pinned=1)  # type: ignore[arg-type]

    def test_policy_values_must_be_non_negative_ints(self) -> None:
        for kwargs in ({"hourly": -1}, {"daily": 1.0}, {"weekly": True}, {"min_latest": -2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(RetentionError):
                RetentionPolicy(**kwargs)

    def test_duplicate_names_rejected(self) -> None:
        arts = [Artifact("x", at(2026, 1, 1)), Artifact("x", at(2026, 1, 2))]
        with self.assertRaises(RetentionError):
            plan_retention(arts)

    def test_mapping_input_and_missing_keys(self) -> None:
        plan = plan_retention(
            [{"name": "m", "created_at": at(2026, 1, 1), "size_bytes": 9}],
            RetentionPolicy(min_latest=0),
        )
        self.assertEqual(names(plan.prune), ["m"])
        self.assertEqual(plan.reclaimed_bytes, 9)
        with self.assertRaises(RetentionError):
            plan_retention([{"name": "m"}])

    def test_invalid_artifact_type_rejected(self) -> None:
        with self.assertRaises(RetentionError):
            plan_retention(["not-an-artifact"])

    def test_empty_input_gives_empty_plan(self) -> None:
        plan = plan_retention([])
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)
        self.assertEqual(plan.protected, ())


class TestCoverageAndEdgeCases(unittest.TestCase):
    def test_keep_and_prune_partition_every_input_exactly_once(self) -> None:
        arts = [
            Artifact(f"p{i}", at(2026, 7, i + 1), size_bytes=i, pinned=(i == 2))
            for i in range(8)
        ]
        plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=1, min_latest=2))
        self.assertEqual(
            sorted(names(plan.keep) + names(plan.prune)),
            sorted(a.name for a in arts),
        )
        self.assertTrue({"p2"} <= set(names(plan.keep)))
        self.assertNotIn("p2", names(plan.prune))

    def test_pinned_zero_byte_artifact_adds_no_reclaimed_bytes(self) -> None:
        arts = [
            Artifact("pin0", at(2020, 1, 1), size_bytes=0, pinned=True),
            Artifact("gone", at(2021, 1, 1), size_bytes=42),
            Artifact("latest", at(2026, 1, 1), size_bytes=1),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.prune), ["gone"])
        self.assertEqual(plan.reclaimed_bytes, 42)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        arts = [
            Artifact("a", at(2026, 1, 3), size_bytes=100),
            Artifact("b", at(2026, 1, 2), size_bytes=250),
            Artifact("c", at(2026, 1, 1), size_bytes=1000),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.reclaimed_bytes, 1250)

    def test_plan_is_deterministic_regardless_of_input_order(self) -> None:
        arts = [Artifact(f"n{i}", at(2026, 2, i + 1)) for i in range(5)]
        policy = RetentionPolicy(daily=2, min_latest=1)
        forward = plan_retention(arts, policy)
        backward = plan_retention(list(reversed(arts)), policy)
        self.assertEqual(forward, backward)


if __name__ == "__main__":
    unittest.main()
