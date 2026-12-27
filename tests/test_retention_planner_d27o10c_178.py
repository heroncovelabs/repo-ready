import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o10c_178 import Artifact, RetentionPolicy, plan_retention

UTC = timezone.utc
EST = timezone(timedelta(hours=-5))


def at(*args: int, tz: timezone = UTC) -> datetime:
    return datetime(*args, tzinfo=tz)


# Sample set (UTC):
# a 2024-03-10 12:30 (ISO week 10, Sunday), b 2024-03-10 12:10, c 2024-03-10 11:05,
# d 2024-03-09 23:59, e 2024-03-04 10:00 (ISO week 10, Monday), f 2024-02-29 00:00.
A = Artifact("a", at(2024, 3, 10, 12, 30), 100)
B = Artifact("b", at(2024, 3, 10, 12, 10), 200)
C = Artifact("c", at(2024, 3, 10, 11, 5), 300)
D = Artifact("d", at(2024, 3, 9, 23, 59), 400)
E = Artifact("e", at(2024, 3, 4, 10, 0), 500)
F = Artifact("f", at(2024, 2, 29, 0, 0), 600)
SAMPLE = [B, F, D, A, E, C]


def names(artifacts) -> list[str]:
    return [artifact.name for artifact in artifacts]


class TestBuckets(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c"])
        self.assertEqual(names(plan.prune), ["b", "d", "e", "f"])
        self.assertEqual(plan.reclaimed_bytes, 200 + 400 + 500 + 600)

    def test_daily_keeps_newest_per_utc_day(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "d"])
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 500 + 600)

    def test_weekly_uses_iso_weeks_starting_monday(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["a"])
        plan = plan_retention(SAMPLE, RetentionPolicy(weekly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "f"])

    def test_monthly_keeps_newest_per_month(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "f"])
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500)

    def test_bucket_boundary_at_midnight_utc(self) -> None:
        just_before = Artifact("x", at(2024, 3, 10, 23, 59, 59), 1)
        midnight = Artifact("y", at(2024, 3, 11, 0, 0, 0), 2)
        plan = plan_retention([just_before, midnight], RetentionPolicy(daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["y", "x"])
        plan = plan_retention([just_before, midnight], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["y"])
        self.assertEqual(plan.reclaimed_bytes, 1)

    def test_timezone_aware_timestamps_compared_in_utc(self) -> None:
        # 2024-03-10 23:30 at UTC-5 is 2024-03-11 04:30 UTC, so it is the newer day.
        local = Artifact("local", at(2024, 3, 10, 23, 30, tz=EST), 10)
        utc_day = Artifact("utc", at(2024, 3, 11, 0, 30), 20)
        plan = plan_retention([utc_day, local], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])
        self.assertEqual(plan.reclaimed_bytes, 20)

    def test_newest_first_ordering_of_output(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=10, daily=10, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c", "d", "e", "f"])
        self.assertEqual(names(plan.prune), ["b"])
        self.assertEqual(plan.reclaimed_bytes, 200)


class TestProtections(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a"])
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500 + 600)

    def test_min_latest_floor_keeps_newest_n(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a", "b", "c"])
        self.assertEqual(names(plan.prune), ["d", "e", "f"])

    def test_pinned_artifact_is_never_pruned(self) -> None:
        pinned_old = Artifact("old", at(2020, 1, 1), 1000, pinned=True)
        plan = plan_retention(SAMPLE + [pinned_old], RetentionPolicy())
        self.assertIn("old", names(plan.keep))
        self.assertNotIn("old", names(plan.prune))
        self.assertEqual(plan.reclaimed_bytes, 200 + 300 + 400 + 500 + 600)

    def test_pinned_override_with_zero_counts(self) -> None:
        pinned_d = Artifact("d", at(2024, 3, 9, 23, 59), 400, pinned=True)
        others = [artifact for artifact in SAMPLE if artifact.name != "d"]
        plan = plan_retention(others + [pinned_d], RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.keep), ["d"])
        self.assertEqual(plan.reclaimed_bytes, 100 + 200 + 300 + 500 + 600)

    def test_no_pinned_or_protected_artifact_is_pruned(self) -> None:
        pinned = Artifact("pin", at(2023, 6, 1), 7, pinned=True)
        plan = plan_retention(SAMPLE + [pinned], RetentionPolicy(min_latest=2))
        protected = {"pin", "a", "b"}
        self.assertFalse(protected & set(names(plan.prune)))
        self.assertEqual(sum(a.size_bytes for a in plan.prune), plan.reclaimed_bytes)

    def test_hourly_and_daily_rules_keep_their_union(self) -> None:
        # Hourly keeps a (12:00 hour) and c (11:00 hour); daily keeps a and d (3/9).
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=2, daily=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["a", "c", "d"])
        self.assertEqual(names(plan.prune), ["b", "e", "f"])
        self.assertEqual(plan.reclaimed_bytes, 200 + 500 + 600)

    def test_keep_and_prune_partition_the_input(self) -> None:
        plan = plan_retention(SAMPLE, RetentionPolicy(hourly=1, daily=1, monthly=1))
        self.assertEqual(sorted(names(plan.keep) + names(plan.prune)), sorted(names(SAMPLE)))


class TestEdgeCases(unittest.TestCase):
    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))

    def test_default_policy_is_used_when_omitted(self) -> None:
        plan = plan_retention(SAMPLE)
        self.assertEqual(names(plan.keep), ["a"])

    def test_zero_size_artifacts_reclaim_nothing(self) -> None:
        plan = plan_retention([Artifact("z", at(2024, 1, 1), 0)], RetentionPolicy(min_latest=0))
        self.assertEqual(names(plan.prune), ["z"])
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_rejects_naive_datetime(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("n", datetime(2024, 1, 1), 1)

    def test_rejects_bad_artifact_fields(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("  ", at(2024, 1, 1), 1)
        with self.assertRaises(ValueError):
            Artifact("n", at(2024, 1, 1), -1)
        with self.assertRaises(ValueError):
            Artifact("n", at(2024, 1, 1), True)
        with self.assertRaises(ValueError):
            Artifact("n", at(2024, 1, 1), 1, pinned="yes")

    def test_rejects_bad_policy_counts(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly", "min_latest"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: -1})
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: 1.5})
                with self.assertRaises(ValueError):
                    RetentionPolicy(**{field: False})

    def test_rejects_duplicate_names(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([A, Artifact("a", at(2024, 1, 1), 1)])

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            plan_retention(["not an artifact"])
        with self.assertRaises(TypeError):
            plan_retention([A], policy={"daily": 1})


if __name__ == "__main__":
    unittest.main()
