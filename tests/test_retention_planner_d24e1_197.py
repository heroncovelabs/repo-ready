import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone

from repo_ready.retention_planner_d24e1_197 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def at(*parts, tz=UTC):
    return datetime(*parts, tzinfo=tz)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


class TestTiers(unittest.TestCase):
    def test_hourly_keeps_newest_per_hour(self) -> None:
        artifacts = [
            art("h10a", at(2026, 3, 1, 10, 5)),
            art("h10b", at(2026, 3, 1, 10, 50)),
            art("h11", at(2026, 3, 1, 11, 0)),
            art("h09", at(2026, 3, 1, 9, 30)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), ["h11", "h10b"])
        self.assertEqual(names(plan.prune), ["h10a", "h09"])
        self.assertEqual(plan.reasons["h11"], ("latest", "hourly"))
        self.assertEqual(plan.reasons["h10b"], ("hourly",))

    def test_daily_weekly_monthly_combine(self) -> None:
        start = at(2026, 1, 1, 12)
        artifacts = [art(f"d{i:02d}", start + timedelta(days=i)) for i in range(60)]
        policy = RetentionPolicy(daily=3, weekly=2, monthly=2)
        plan = plan_retention(artifacts, policy)
        kept = set(names(plan.keep))
        # Daily: newest three days.
        self.assertTrue({"d59", "d58", "d57"} <= kept)
        # Weekly: newest of the latest two ISO weeks (2026-03-01 is Sunday).
        self.assertIn("d52", plan.reasons)  # Sunday 2026-02-22
        self.assertIn("weekly", plan.reasons["d52"])
        # Monthly: newest of March and February.
        self.assertIn("monthly", plan.reasons["d59"])
        self.assertIn("monthly", plan.reasons["d58"])  # 2026-02-28
        self.assertEqual(len(plan.keep) + len(plan.prune), 60)
        self.assertEqual(kept, {"d59", "d58", "d57", "d52"})

    def test_tier_with_fewer_buckets_than_count_keeps_all_buckets(self) -> None:
        artifacts = [
            art("a", at(2026, 5, 1, 1)),
            art("b", at(2026, 5, 2, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=10))
        self.assertEqual(names(plan.keep), ["b", "a"])
        self.assertEqual(plan.prune, ())

    def test_input_order_does_not_matter(self) -> None:
        artifacts = [art(f"x{i}", at(2026, 4, 1, i)) for i in range(6)]
        policy = RetentionPolicy(hourly=3)
        forward = plan_retention(artifacts, policy)
        backward = plan_retention(list(reversed(artifacts)), policy)
        self.assertEqual(forward, backward)


class TestBucketBoundaries(unittest.TestCase):
    def test_midnight_splits_days(self) -> None:
        artifacts = [
            art("before", at(2026, 6, 1, 23, 59, 59)),
            art("after", at(2026, 6, 2, 0, 0, 0)),
            art("earlier", at(2026, 6, 1, 0, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["after", "before"])
        self.assertEqual(names(plan.prune), ["earlier"])

    def test_hour_boundary(self) -> None:
        artifacts = [
            art("end", at(2026, 6, 1, 9, 59, 59)),
            art("start", at(2026, 6, 1, 10, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(hourly=2))
        self.assertEqual(names(plan.keep), ["start", "end"])

    def test_iso_week_starts_on_monday(self) -> None:
        artifacts = [
            art("mon", at(2026, 6, 8, 0, 0)),  # Monday
            art("sun", at(2026, 6, 7, 23, 59)),  # Sunday, previous week
            art("sat", at(2026, 6, 6, 12, 0)),  # same week as Sunday
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["mon", "sun"])
        self.assertEqual(names(plan.prune), ["sat"])

    def test_iso_week_spans_new_year(self) -> None:
        # 2026-12-31 (Thu) and 2027-01-03 (Sun) share ISO week 2026-W53.
        artifacts = [
            art("jan3", at(2027, 1, 3, 8)),
            art("dec31", at(2026, 12, 31, 8)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(weekly=2))
        self.assertEqual(names(plan.keep), ["jan3"])
        self.assertEqual(names(plan.prune), ["dec31"])

    def test_month_boundary(self) -> None:
        artifacts = [
            art("mar1", at(2026, 3, 1, 0, 0)),
            art("feb28", at(2026, 2, 28, 23, 59)),
            art("feb1", at(2026, 2, 1, 0, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(monthly=2))
        self.assertEqual(names(plan.keep), ["mar1", "feb28"])
        self.assertEqual(names(plan.prune), ["feb1"])


class TestTimezones(unittest.TestCase):
    def test_offsets_are_normalised_to_utc_buckets(self) -> None:
        plus_two = timezone(timedelta(hours=2))
        artifacts = [
            # 2026-06-02 01:00 +02:00 is 2026-06-01 23:00 UTC.
            art("local", at(2026, 6, 2, 1, 0, tz=plus_two)),
            art("utc", at(2026, 6, 1, 22, 0)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(names(plan.keep), ["local"])
        self.assertEqual(names(plan.prune), ["utc"])

    def test_ordering_uses_absolute_time(self) -> None:
        minus_five = timezone(timedelta(hours=-5))
        artifacts = [
            art("east", at(2026, 6, 1, 12, 0)),  # 12:00 UTC
            art("west", at(2026, 6, 1, 8, 0, tz=minus_five)),  # 13:00 UTC
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["west"])

    def test_naive_timestamp_is_rejected(self) -> None:
        artifacts = [art("naive", datetime(2026, 6, 1, 12, 0))]
        with self.assertRaises(ValueError):
            plan_retention(artifacts, RetentionPolicy())


class TestSafety(unittest.TestCase):
    def test_zero_counts_still_keep_latest_floor(self) -> None:
        artifacts = [art(f"b{i}", at(2026, 7, 1, i)) for i in range(5)]
        plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
        self.assertEqual(names(plan.keep), ["b4", "b3"])
        self.assertEqual(plan.protected, frozenset({"b4", "b3"}))
        self.assertEqual(names(plan.prune), ["b2", "b1", "b0"])

    def test_pinned_kept_even_when_counts_are_zero(self) -> None:
        artifacts = [
            art("old-pinned", at(2025, 1, 1), pinned=True),
            art("mid", at(2026, 1, 1)),
            art("new", at(2026, 7, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.keep), ["new", "old-pinned"])
        self.assertEqual(plan.reasons["old-pinned"], ("pinned",))
        self.assertEqual(names(plan.prune), ["mid"])

    def test_pinned_does_not_consume_tier_bucket(self) -> None:
        artifacts = [
            art("pinned", at(2026, 7, 3), pinned=True),
            art("d2", at(2026, 7, 2)),
            art("d1", at(2026, 7, 1)),
        ]
        plan = plan_retention(artifacts, RetentionPolicy(daily=2))
        self.assertEqual(plan.reasons["pinned"], ("latest", "pinned", "daily"))
        self.assertEqual(plan.reasons["d2"], ("daily",))
        self.assertEqual(names(plan.prune), ["d1"])

    def test_verify_plan_rejects_pruned_pinned_artifact(self) -> None:
        pinned = art("p", at(2026, 7, 1), pinned=True)
        tampered = RetentionPlan(keep=(), prune=(pinned,), reasons={}, protected=frozenset())
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_verify_plan_rejects_pruned_protected_artifact(self) -> None:
        latest = art("latest", at(2026, 7, 1))
        tampered = RetentionPlan(
            keep=(), prune=(latest,), reasons={}, protected=frozenset({"latest"})
        )
        with self.assertRaises(RetentionSafetyError):
            verify_plan(tampered)

    def test_generated_plans_never_prune_protected(self) -> None:
        start = at(2026, 1, 1)
        artifacts = [
            art(f"a{i:03d}", start + timedelta(hours=7 * i), pinned=i % 13 == 0)
            for i in range(200)
        ]
        for policy in (
            RetentionPolicy(),
            RetentionPolicy(hourly=5, daily=3, weekly=2, monthly=1, keep_latest=4),
        ):
            plan = plan_retention(artifacts, policy)
            verify_plan(plan)
            self.assertFalse(any(a.pinned for a in plan.prune))
            self.assertTrue(plan.protected.isdisjoint(names(plan.prune)))


class TestReclaimedBytes(unittest.TestCase):
    def test_reclaimed_bytes_sums_pruned_sizes(self) -> None:
        artifacts = [
            art("new", at(2026, 8, 3), size=1_000),
            art("mid", at(2026, 8, 2), size=250),
            art("old", at(2026, 8, 1), size=4_096),
            art("pin", at(2026, 7, 1), size=9_999, pinned=True),
        ]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(names(plan.prune), ["mid", "old"])
        self.assertEqual(plan.reclaimed_bytes, 250 + 4_096)

    def test_nothing_pruned_reclaims_zero(self) -> None:
        artifacts = [art("only", at(2026, 8, 1), size=123)]
        plan = plan_retention(artifacts, RetentionPolicy())
        self.assertEqual(plan.reclaimed_bytes, 0)

    def test_empty_input(self) -> None:
        plan = plan_retention([], RetentionPolicy(daily=3))
        self.assertEqual((plan.keep, plan.prune, plan.reclaimed_bytes), ((), (), 0))


class TestValidation(unittest.TestCase):
    def test_negative_counts_rejected(self) -> None:
        for field in ("hourly", "daily", "weekly", "monthly"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                RetentionPolicy(**{field: -1})

    def test_safety_floor_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            RetentionPolicy(keep_latest=0)

    def test_duplicate_names_rejected(self) -> None:
        a = art("dup", at(2026, 1, 1))
        with self.assertRaises(ValueError):
            plan_retention([a, replace(a, created_at=at(2026, 1, 2))], RetentionPolicy())

    def test_negative_size_rejected(self) -> None:
        with self.assertRaises(ValueError):
            plan_retention([art("neg", at(2026, 1, 1), size=-1)], RetentionPolicy())


if __name__ == "__main__":
    unittest.main()
