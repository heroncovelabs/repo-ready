from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o8b_104 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items):
    return [a.name for a in items]


def test_keep_newest_per_hourly_bucket():
    artifacts = [
        art("a", datetime(2026, 3, 1, 10, 5, tzinfo=UTC)),
        art("b", datetime(2026, 3, 1, 10, 50, tzinfo=UTC)),
        art("c", datetime(2026, 3, 1, 9, 30, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=5, min_latest=0))
    assert names(plan.keep) == ["b", "c"]
    assert names(plan.prune) == ["a"]


def test_daily_bucket_boundary_is_utc_midnight():
    artifacts = [
        art("late", datetime(2026, 3, 1, 23, 59, 59, tzinfo=UTC)),
        art("early", datetime(2026, 3, 1, 0, 0, 0, tzinfo=UTC)),
        art("prev", datetime(2026, 2, 28, 23, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == ["late", "prev"]
    assert names(plan.prune) == ["early"]


def test_timezone_aware_non_utc_is_normalised():
    plus_two = timezone(timedelta(hours=2))
    # 2026-03-01 01:30 at UTC+2 is 2026-02-28 23:30 UTC -> previous day in UTC.
    a = art("a", datetime(2026, 3, 1, 1, 30, tzinfo=plus_two))
    b = art("b", datetime(2026, 2, 28, 22, 0, tzinfo=UTC))
    plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
    # Both fall on 2026-02-28 in UTC; only the newest (a) is kept.
    assert names(plan.keep) == ["a"]
    assert names(plan.prune) == ["b"]


def test_weekly_iso_week_boundary_monday_start():
    # 2026-03-01 is a Sunday; 2026-03-02 is Monday starting a new ISO week.
    sunday = art("sun", datetime(2026, 3, 1, 12, tzinfo=UTC))
    monday = art("mon", datetime(2026, 3, 2, 0, 0, tzinfo=UTC))
    plan = plan_retention([sunday, monday], RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == ["mon", "sun"]
    plan = plan_retention([sunday, monday], RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == ["mon"]
    assert names(plan.prune) == ["sun"]


def test_monthly_bucket_and_year_rollover():
    artifacts = [
        art("jan", datetime(2026, 1, 15, tzinfo=UTC)),
        art("dec", datetime(2025, 12, 31, 23, tzinfo=UTC)),
        art("feb", datetime(2026, 2, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == ["feb", "jan"]
    assert names(plan.prune) == ["dec"]


def test_counts_limit_distinct_buckets_not_artifacts():
    artifacts = [art(f"x{i}", BASE - timedelta(minutes=i)) for i in range(5)]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == ["x0"]
    assert len(plan.prune) == 4


def test_min_latest_floor_with_zero_counts():
    artifacts = [art(f"v{i}", BASE - timedelta(days=i)) for i in range(4)]
    plan = plan_retention(artifacts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == ["v0", "v1"]
    assert names(plan.prune) == ["v2", "v3"]


def test_default_policy_keeps_only_latest():
    artifacts = [art("old", BASE - timedelta(days=3)), art("new", BASE)]
    plan = plan_retention(artifacts)
    assert names(plan.keep) == ["new"]
    assert names(plan.prune) == ["old"]


def test_pinned_artifacts_are_always_kept():
    artifacts = [
        art("pinned_old", BASE - timedelta(days=400), pinned=True),
        art("old", BASE - timedelta(days=401)),
        art("new", BASE),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(min_latest=0))
    assert names(plan.keep) == ["pinned_old"]
    assert names(plan.prune) == ["new", "old"]


def test_zero_counts_and_zero_floor_prune_everything_unpinned():
    artifacts = [
        art("p", BASE, pinned=True),
        art("q", BASE - timedelta(hours=1)),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(min_latest=0))
    assert names(plan.keep) == ["p"]
    assert names(plan.prune) == ["q"]


def test_reclaimed_bytes_sums_only_pruned_sizes():
    artifacts = [
        art("keep", BASE, size=100),
        art("gone1", BASE - timedelta(days=5), size=250),
        art("gone2", BASE - timedelta(days=6), size=50),
        art("pinned", BASE - timedelta(days=9), size=1000, pinned=True),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 300
    assert "pinned" in names(plan.keep)


def test_reclaimed_bytes_empty_and_no_prune():
    assert plan_retention([]).reclaimed_bytes == 0
    assert plan_retention([]) == RetentionPlan(keep=[], prune=[])
    plan = plan_retention([art("only", BASE, size=5)])
    assert plan.reclaimed_bytes == 0
    assert names(plan.keep) == ["only"]


def test_protected_never_in_prune_across_policies():
    artifacts = [
        art(f"n{i}", BASE - timedelta(hours=i * 7), size=1, pinned=(i % 4 == 0))
        for i in range(12)
    ]
    for policy in (
        RetentionPolicy(),
        RetentionPolicy(hourly=3, daily=2, weekly=1, monthly=1, min_latest=0),
        RetentionPolicy(hourly=24, daily=30, weekly=8, monthly=12, min_latest=3),
    ):
        plan = plan_retention(artifacts, policy)
        pruned = set(names(plan.prune))
        assert not pruned & {a.name for a in artifacts if a.pinned}
        assert not pruned & set(names(plan.keep))
        assert len(plan.keep) + len(plan.prune) == len(artifacts)


def test_tie_breaking_is_deterministic():
    same = BASE
    artifacts = [art("b", same), art("a", same)]
    plan = plan_retention(artifacts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == ["b"]
    assert names(plan.prune) == ["a"]


def test_naive_datetime_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="n", created_at=datetime(2026, 1, 1), size_bytes=1)


def test_non_datetime_rejected():
    with pytest.raises(TypeError):
        Artifact(name="n", created_at="2026-01-01", size_bytes=1)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact(name="n", created_at=BASE, size_bytes=-1)


def test_non_int_size_rejected():
    with pytest.raises(TypeError):
        Artifact(name="n", created_at=BASE, size_bytes=1.5)
    with pytest.raises(TypeError):
        Artifact(name="n", created_at=BASE, size_bytes=True)


@pytest.mark.parametrize("label", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_count_rejected(label):
    with pytest.raises(ValueError):
        RetentionPolicy(**{label: -1})


@pytest.mark.parametrize("label", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_non_int_policy_count_rejected(label):
    with pytest.raises(TypeError):
        RetentionPolicy(**{label: 1.0})


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("dup", BASE), art("dup", BASE - timedelta(days=1))])
