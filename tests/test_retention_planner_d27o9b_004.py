import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d27o9b_004 import (
    REASON_DAILY,
    REASON_HOURLY,
    REASON_LATEST,
    REASON_MONTHLY,
    REASON_PINNED,
    REASON_WEEKLY,
    Artifact,
    RetentionPolicy,
    assert_protected_kept,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def names(arts) -> list[str]:
    return [a.name for a in arts]


class TestTimezones(unittest.TestCase):
    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", datetime(2024, 1, 1, 12))

    def test_aware_non_utc_is_normalised_for_bucketing(self) -> None:
        # 2024-03-10 01:30 at UTC-5 is 06:30 UTC, newer than 06:10 UTC.
        # Wall-clock ordering would wrongly prefer "utc" (06:10 > 01:30).
        offset = timezone(timedelta(hours=-5))
        local = Artifact("local", datetime(2024, 3, 10, 1, 30, tzinfo=offset))
        utc_one = art("utc", utc(2024, 3, 10, 6, 10))
        plan = plan_retention([local, utc_one], RetentionPolicy(hourly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_day_bucket_uses_utc_date_not_local_date(self) -> None:
        # 23:30 at UTC-5 on the 9th is 04:30 UTC on the 10th.
        offset = timezone(timedelta(hours=-5))
        late_local = Artifact("late", datetime(2024, 3, 9, 23, 30, tzinfo=offset))
        morning = art("morning", utc(2024, 3, 10, 2, 0))
        plan = plan_retention([late_local, morning], RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["late"])
        self.assertEqual(names(plan.prune), ["morning"])


class TestBucketClassification(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        arts = [
            art("h10a", utc(2024, 1, 1, 10, 5)),
            art("h10b", utc(2024, 1, 1, 10, 50)),
            art("h09", utc(2024, 1, 1, 9, 30)),
            art("h08", utc(2024, 1, 1, 8, 0)),
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["h10b", "h09"])
        self.assertEqual(names(plan.prune), ["h10a", "h08"])
        self.assertEqual(plan.reasons["h10b"], (REASON_HOURLY,))

    def test_hour_boundary_is_exclusive_at_top(self) -> None:
        # 10:59:59 and 11:00:00 fall in different hour buckets.
        arts = [art("a", utc(2024, 1, 1, 10, 59, 59)), art("b", utc(2024, 1, 1, 11, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["b", "a"])

    def test_daily_boundary_at_midnight(self) -> None:
        arts = [art("late", utc(2024, 1, 1, 23, 59, 59)), art("early", utc(2024, 1, 2, 0, 0, 0))]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["early"])
        self.assertEqual(names(plan.prune), ["late"])

    def test_weekly_uses_iso_week_boundary(self) -> None:
        # 2024-01-07 is a Sunday (ISO week 1); 2024-01-08 is Monday (week 2).
        arts = [art("sun", utc(2024, 1, 7, 12)), art("mon", utc(2024, 1, 8, 0))]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["mon"])
        self.assertEqual(plan.reasons["mon"], (REASON_WEEKLY,))

    def test_weekly_crosses_iso_year(self) -> None:
        # 2024-12-30 belongs to ISO week 2025-W01, same as 2025-01-01.
        arts = [art("dec30", utc(2024, 12, 30, 12)), art("jan01", utc(2025, 1, 1, 12))]
        plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
        self.assertEqual(names(plan.keep), ["jan01"])

    def test_monthly_boundary_and_year_rollover(self) -> None:
        arts = [
            art("dec", utc(2023, 12, 31, 23, 59)),
            art("jan", utc(2024, 1, 1, 0, 0)),
            art("jan-late", utc(2024, 1, 31, 23, 59)),
        ]
        plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
        self.assertEqual(names(plan.keep), ["jan-late", "dec"])
        self.assertEqual(names(plan.prune), ["jan"])
        self.assertEqual(plan.reasons["dec"], (REASON_MONTHLY,))

    def test_tiers_combine_and_reasons_are_recorded(self) -> None:
        arts = [
            art("now", utc(2024, 6, 15, 12)),
            art("earlier-today", utc(2024, 6, 15, 3)),
            art("yesterday", utc(2024, 6, 14, 12)),
            art("last-month", utc(2024, 5, 20, 12)),
        ]
        policy = RetentionPolicy(hourly=1, daily=2, monthly=2, min_latest=0)
        plan = plan_retention(arts, policy)
        self.assertEqual(names(plan.keep), ["now", "yesterday", "last-month"])
        self.assertEqual(names(plan.prune), ["earlier-today"])
        self.assertEqual(plan.reasons["now"], (REASON_HOURLY, REASON_DAILY, REASON_MONTHLY))

    def test_zero_counts_prune_everything_except_floor(self) -> None:
        arts = [art(f"a{i}", utc(2024, 1, i + 1)) for i in range(4)]
        plan = plan_retention(arts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["a3"])
        self.assertEqual(plan.reasons["a3"], (REASON_LATEST,))
        self.assertEqual(len(plan.prune), 3)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(hourly=3))
        self.assertEqual(plan.keep, ())
        self.assertEqual(plan.prune, ())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_counts_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(daily=-1)

    def test_duplicate_names_rejected(self) -> None:
        arts = [art("x", utc(2024, 1, 1)), art("x", utc(2024, 1, 2))]
        with self.assertRaises(ValueError):
            plan_retention(arts, RetentionPolicy())


class TestPinnedAndFloor(unittest.TestCase):
    def test_pinned_kept_with_zero_counts(self) -> None:
        arts = [
            art("old-pin", utc(2020, 1, 1), pinned=True),
            art("old", utc(2020, 1, 2)),
            art("new", utc(2024, 1, 1)),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertIn("old-pin", names(plan.keep))
        self.assertEqual(plan.reasons["old-pin"], (REASON_PINNED,))
        self.assertEqual(names(plan.prune), ["old"])

    def test_pinned_is_not_pruned_even_when_outside_all_windows(self) -> None:
        arts = [art("pin", utc(2000, 1, 1), size=500, pinned=True)] + [
            art(f"n{i}", utc(2024, 1, i + 1)) for i in range(5)
        ]
        plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=0))
        self.assertNotIn("pin", names(plan.prune))
        self.assertEqual(plan.reasons["pin"], (REASON_PINNED,))

    def test_latest_floor_kept_with_zero_counts(self) -> None:
        arts = [art(f"a{i}", utc(2024, 1, i + 1)) for i in range(5)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=3))
        self.assertEqual(names(plan.keep), ["a4", "a3", "a2"])
        self.assertEqual(plan.reasons["a4"], (REASON_LATEST,))

    def test_latest_floor_larger_than_input_keeps_all(self) -> None:
        arts = [art("only", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=10))
        self.assertEqual(names(plan.keep), ["only"])
        self.assertEqual(plan.prune, ())

    def test_zero_floor_with_zero_counts_can_prune_all(self) -> None:
        arts = [art("a", utc(2024, 1, 1))]
        plan = plan_retention(arts, RetentionPolicy(min_latest=0))
        self.assertEqual(plan.keep, ())
        self.assertEqual(names(plan.prune), ["a"])

    def test_assert_protected_kept_passes_on_valid_plan(self) -> None:
        arts = [art("pin", utc(2000, 1, 1), pinned=True), art("n", utc(2024, 1, 1))]
        policy = RetentionPolicy(min_latest=1)
        assert_protected_kept(plan_retention(arts, policy), arts, policy)

    def test_assert_protected_kept_detects_pinned_pruned(self) -> None:
        arts = [art("pin", utc(2000, 1, 1), pinned=True), art("n", utc(2024, 1, 1))]
        policy = RetentionPolicy(min_latest=1)
        bad = plan_retention([arts[1]], RetentionPolicy(min_latest=1))
        bad = type(bad)(keep=bad.keep, prune=(arts[0],), reasons=bad.reasons)
        with self.assertRaises(AssertionError):
            assert_protected_kept(bad, arts, policy)

    def test_assert_protected_kept_detects_floor_pruned(self) -> None:
        arts = [art("old", utc(2000, 1, 1)), art("new", utc(2024, 1, 1))]
        policy = RetentionPolicy(min_latest=1)
        bad = type(plan_retention(arts, policy))(keep=(arts[0],), prune=(arts[1],), reasons={})
        with self.assertRaises(AssertionError):
            assert_protected_kept(bad, arts, policy)


class TestReclamation(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_only(self) -> None:
        arts = [
            art("keep-new", utc(2024, 1, 3), size=100),
            art("prune-a", utc(2024, 1, 2), size=250),
            art("pin-old", utc(2020, 1, 1), size=1000, pinned=True),
            art("prune-b", utc(2024, 1, 1), size=40),
        ]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 290)
        self.assertEqual(plan.kept_bytes, 1100)

    def test_reclaimed_bytes_zero_when_nothing_pruned(self) -> None:
        arts = [art("a", utc(2024, 1, 1), size=77)]
        plan = plan_retention(arts, RetentionPolicy(min_latest=1))
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Artifact("a", utc(2024, 1, 1), size_bytes=-1)

    def test_no_pinned_artifact_ever_in_prune(self) -> None:
        arts = [art(f"p{i}", utc(2023, 1, i + 1), pinned=(i % 2 == 0)) for i in range(10)]
        plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
        self.assertFalse([a for a in plan.prune if a.pinned])
        assert_protected_kept(plan, arts, RetentionPolicy(daily=1, min_latest=1))


if __name__ == "__main__":
    unittest.main()
