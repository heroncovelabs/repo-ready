from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d24e1_285 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def art(name, when, size=100, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def test_hourly_keeps_newest_per_hour():
    arts = [
        art("a", BASE),
        art("b", BASE + timedelta(minutes=10)),
        art("c", BASE - timedelta(hours=1)),
        art("d", BASE - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("b", "c")
    assert plan.prune == ("a", "d")


def test_daily_buckets_use_utc_day_boundary():
    # 23:59 and 00:01 UTC fall on different days.
    arts = [
        art("late", datetime(2026, 3, 9, 23, 59, tzinfo=UTC)),
        art("early", datetime(2026, 3, 10, 0, 1, tzinfo=UTC)),
        art("older", datetime(2026, 3, 8, 12, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert plan.keep == ("early", "late")
    assert plan.prune == ("older",)


def test_daily_keeps_newest_within_same_day():
    arts = [
        art("morning", datetime(2026, 3, 10, 8, tzinfo=UTC)),
        art("evening", datetime(2026, 3, 10, 20, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert plan.keep == ("evening",)
    assert plan.prune == ("morning",)


def test_weekly_uses_iso_week_boundary():
    # 2026-03-08 is a Sunday (ISO week 10); 2026-03-09 is Monday (week 11).
    arts = [
        art("mon", datetime(2026, 3, 9, 1, tzinfo=UTC)),
        art("sun", datetime(2026, 3, 8, 23, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert plan.keep == ("mon", "sun")


def test_monthly_and_year_boundary():
    arts = [
        art("dec", datetime(2025, 12, 31, 23, 0, tzinfo=UTC)),
        art("jan", datetime(2026, 1, 1, 0, 30, tzinfo=UTC)),
        art("nov", datetime(2025, 11, 15, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("dec", "jan")
    assert plan.prune == ("nov",)


def test_non_utc_timezone_is_normalised_to_utc():
    plus_five = timezone(timedelta(hours=5))
    # 02:00 at +05:00 is 21:00 UTC on the previous day.
    local = art("local", datetime(2026, 3, 10, 2, 0, tzinfo=plus_five))
    utc_prev = art("utc_prev", datetime(2026, 3, 9, 20, 0, tzinfo=UTC))
    plan = plan_retention([local, utc_prev], RetentionPolicy(daily=1, min_latest=0))
    # Both fall on 2026-03-09 UTC; the newest (local, 21:00 UTC) is kept.
    assert plan.keep == ("local",)
    assert plan.prune == ("utc_prev",)


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="x", created_at=datetime(2026, 1, 1))


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="size_bytes"):
        Artifact(name="x", created_at=BASE, size_bytes=-1)


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_counts_rejected(field):
    with pytest.raises(ValueError, match="non-negative"):
        RetentionPolicy(**{field: -1})


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("a", BASE), art("a", BASE)], RetentionPolicy())


def test_zero_counts_prune_everything_except_latest_floor():
    arts = [art(f"n{i}", BASE - timedelta(days=i), size=10) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep == ("n0",)
    assert plan.prune == ("n1", "n2", "n3")
    assert plan.reclaimed_bytes == 30


def test_min_latest_floor_protects_even_with_zero_counts():
    arts = [art(f"n{i}", BASE - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert plan.keep == ("n0", "n1", "n2")
    assert plan.prune == ("n3", "n4")


def test_pinned_artifacts_are_never_pruned():
    arts = [
        art("old_pinned", BASE - timedelta(days=400), pinned=True),
        art("new", BASE),
        art("mid", BASE - timedelta(days=5), size=50),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert "old_pinned" in plan.keep
    assert "old_pinned" not in plan.prune
    assert plan.prune == ("mid", "new")
    assert plan.reclaimed_bytes == 150


def test_pinned_with_zero_counts_and_no_floor():
    arts = [art("p", BASE - timedelta(days=9), pinned=True), art("q", BASE)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ("p",)
    assert plan.prune == ("q",)


def test_reclaimed_bytes_sums_only_pruned_sizes():
    arts = [
        art("a", BASE, size=1000),
        art("b", BASE - timedelta(hours=1), size=250),
        art("c", BASE - timedelta(hours=2), size=5000),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert plan.keep == ("a",)
    assert plan.prune == ("b", "c")
    assert plan.reclaimed_bytes == 5250


def test_empty_input_returns_empty_plan():
    plan = plan_retention([], RetentionPolicy(hourly=3, min_latest=2))
    assert plan == RetentionPlan(keep=(), prune=(), reclaimed_bytes=0)


def test_keep_and_prune_partition_inputs_and_pinned_never_pruned():
    arts = [
        art(f"x{i}", BASE - timedelta(hours=i * 7), size=i, pinned=(i % 4 == 0))
        for i in range(30)
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1))
    assert sorted(plan.keep + plan.prune) == sorted(a.name for a in arts)
    assert not set(plan.keep) & set(plan.prune)
    pinned = {a.name for a in arts if a.pinned}
    assert pinned <= set(plan.keep)
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in arts if a.name in plan.prune)
