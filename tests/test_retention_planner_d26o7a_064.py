from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7a_064 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 15, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def test_keep_newest_per_daily_bucket():
    arts = [
        art("a", datetime(2026, 3, 10, 8, tzinfo=UTC)),
        art("b", datetime(2026, 3, 10, 20, tzinfo=UTC)),
        art("c", datetime(2026, 3, 11, 9, tzinfo=UTC)),
        art("d", datetime(2026, 3, 12, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    # Two most recent day buckets (Mar 12, Mar 11); the Mar 10 day is dropped
    # entirely, and within it only the newest is considered, so "b" is pruned.
    assert plan.keep == ("c", "d")
    assert plan.prune == ("a", "b")
    assert plan.reclaimed_bytes == 20


def test_hourly_buckets_respect_hour_boundary():
    arts = [
        art("h10a", datetime(2026, 3, 15, 10, 0, tzinfo=UTC)),
        art("h10b", datetime(2026, 3, 15, 10, 59, 59, tzinfo=UTC)),
        art("h11", datetime(2026, 3, 15, 11, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("h10b", "h11")
    assert plan.prune == ("h10a",)


def test_weekly_uses_iso_week_boundary():
    # 2026-03-01 is a Sunday (ISO week 9); 2026-03-02 is Monday (ISO week 10).
    arts = [
        art("sun", datetime(2026, 3, 1, 23, 59, tzinfo=UTC)),
        art("mon", datetime(2026, 3, 2, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert plan.keep == ("mon", "sun")
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert plan.keep == ("mon",)
    assert plan.prune == ("sun",)


def test_monthly_boundary_and_year_rollover():
    arts = [
        art("dec31", datetime(2025, 12, 31, 23, 59, tzinfo=UTC)),
        art("jan1", datetime(2026, 1, 1, 0, 0, tzinfo=UTC)),
        art("jan31", datetime(2026, 1, 31, 23, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("dec31", "jan31")
    assert plan.prune == ("jan1",)


def test_timezone_aware_non_utc_is_normalised_to_utc():
    plus2 = timezone(timedelta(hours=2))
    # 2026-03-10 01:00 at +02:00 is 2026-03-09 23:00 UTC -> UTC day 9.
    arts = [
        art("local", datetime(2026, 3, 10, 1, 0, tzinfo=plus2)),
        art("utc10", datetime(2026, 3, 10, 0, 30, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert plan.keep == ("local", "utc10")
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert plan.keep == ("utc10",)
    assert plan.prune == ("local",)


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        plan_retention([art("x", datetime(2026, 1, 1))], RetentionPolicy())


def test_pinned_artifacts_survive_zero_counts():
    arts = [
        art("old-pinned", BASE - timedelta(days=400), size=7, pinned=True),
        art("old", BASE - timedelta(days=400), size=5),
        art("new", BASE),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert "old-pinned" in plan.keep
    assert "old" in plan.prune
    assert plan.reclaimed_bytes == 5


def test_min_latest_floor_applies_with_zero_counts():
    arts = [
        art("a", BASE - timedelta(days=3)),
        art("b", BASE - timedelta(days=2)),
        art("c", BASE - timedelta(days=1)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert plan.keep == ("b", "c")
    assert plan.prune == ("a",)
    assert plan.reclaimed_bytes == 10


def test_zero_policy_with_default_floor_keeps_latest_one():
    arts = [art("old", BASE - timedelta(days=1)), art("new", BASE)]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep == ("new",)
    assert plan.prune == ("old",)


def test_min_latest_zero_and_zero_counts_prunes_everything_unpinned():
    arts = [art("a", BASE), art("b", BASE - timedelta(hours=1), pinned=True)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ("b",)
    assert plan.prune == ("a",)


def test_empty_input_returns_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan.keep == ()
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_reclaimed_bytes_sums_only_pruned_and_no_protected_marked():
    arts = [
        art("p", BASE - timedelta(days=100), size=1000, pinned=True),
        art("n1", BASE - timedelta(days=50), size=200),
        art("n2", BASE - timedelta(days=40), size=300),
        art("latest", BASE, size=5),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 500
    assert set(plan.prune) == {"n1", "n2"}
    assert not set(plan.prune) & {"p", "latest"}


def test_result_is_deterministic_regardless_of_input_order():
    arts = [
        art("x", BASE - timedelta(days=1)),
        art("y", BASE - timedelta(days=2)),
        art("z", BASE - timedelta(days=3)),
    ]
    policy = RetentionPolicy(daily=1, min_latest=1)
    assert plan_retention(arts, policy) == plan_retention(list(reversed(arts)), policy)


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_value_rejected(field):
    with pytest.raises(ValueError, match=field):
        plan_retention([], RetentionPolicy(**{field: -1}))


def test_non_integer_policy_value_rejected():
    with pytest.raises(ValueError):
        plan_retention([], RetentionPolicy(daily=1.5))


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="size_bytes"):
        plan_retention([art("bad", BASE, size=-1)], RetentionPolicy())


def test_duplicate_name_rejected():
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention([art("dup", BASE), art("dup", BASE)], RetentionPolicy())
