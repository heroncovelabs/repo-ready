from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_m23_b10 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc
BASE = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)


def art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(artifacts):
    return [a.name for a in artifacts]


def test_empty_input_gives_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan == RetentionPlan(keep=(), prune=())
    assert plan.reclaimed_bytes == 0


def test_default_policy_keeps_only_latest_one():
    items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(items)
    assert names(plan.keep) == ["a"]
    assert names(plan.prune) == ["b"]


def test_daily_buckets_keep_newest_per_day():
    items = [
        art("d1-late", datetime(2026, 3, 10, 23, 0, tzinfo=UTC)),
        art("d1-early", datetime(2026, 3, 10, 1, 0, tzinfo=UTC)),
        art("d2", datetime(2026, 3, 9, 8, 0, tzinfo=UTC)),
        art("d3", datetime(2026, 3, 8, 8, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == ["d1-late", "d2"]
    assert names(plan.prune) == ["d1-early", "d3"]


def test_hourly_buckets_keep_newest_per_hour():
    items = [
        art("h10-b", datetime(2026, 3, 10, 10, 30, tzinfo=UTC)),
        art("h10-a", datetime(2026, 3, 10, 10, 5, tzinfo=UTC)),
        art("h09", datetime(2026, 3, 10, 9, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == ["h10-b", "h09"]
    assert names(plan.prune) == ["h10-a"]


def test_weekly_buckets_use_iso_week_starting_monday():
    # 2026-03-08 is a Sunday (ISO week 10), 2026-03-09 a Monday (week 11).
    items = [
        art("mon-w11", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
        art("sun-w10", datetime(2026, 3, 8, 23, 59, tzinfo=UTC)),
        art("sun-w10-old", datetime(2026, 3, 1, 12, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == ["mon-w11", "sun-w10"]
    assert names(plan.prune) == ["sun-w10-old"]


def test_monthly_buckets_and_year_boundary():
    items = [
        art("jan-2027", datetime(2027, 1, 2, tzinfo=UTC)),
        art("dec-2026-late", datetime(2026, 12, 31, 23, 0, tzinfo=UTC)),
        art("dec-2026-early", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
        art("nov-2026", datetime(2026, 11, 30, 23, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == ["jan-2027", "dec-2026-late"]
    assert names(plan.prune) == ["dec-2026-early", "nov-2026"]


def test_timezone_aware_non_utc_timestamps_are_normalised_to_utc():
    plus_two = timezone(timedelta(hours=2))
    # 2026-03-10 01:30 at +02:00 is 2026-03-09 23:30 UTC, i.e. the previous day.
    items = [
        art("utc-day10", datetime(2026, 3, 10, 0, 30, tzinfo=UTC)),
        art("plus2-day9", datetime(2026, 3, 10, 1, 30, tzinfo=plus_two)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == ["utc-day10", "plus2-day9"]

    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == ["utc-day10"]
    assert names(plan.prune) == ["plus2-day9"]


def test_naive_datetime_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="x", created_at=datetime(2026, 1, 1))


def test_non_datetime_timestamp_is_rejected():
    with pytest.raises(TypeError):
        Artifact(name="x", created_at="2026-01-01T00:00:00Z")


def test_pinned_artifacts_are_always_kept():
    items = [
        art("new", BASE),
        art("old-pinned", BASE - timedelta(days=400), pinned=True),
        art("old", BASE - timedelta(days=401)),
    ]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == ["new", "old-pinned"]
    assert names(plan.prune) == ["old"]


def test_pinned_overrides_zero_counts_and_floor():
    items = [art("p", BASE - timedelta(days=9), pinned=True), art("q", BASE)]
    plan = plan_retention(items, RetentionPolicy(min_latest=0))
    assert "p" in names(plan.keep)
    assert names(plan.prune) == ["q"]


def test_min_latest_floor_applies_with_zero_counts():
    items = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(5)]
    plan = plan_retention(items, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == ["a0", "a1", "a2"]
    assert names(plan.prune) == ["a3", "a4"]


def test_default_min_latest_floor_is_one_when_counts_are_zero():
    items = [art("a", BASE), art("b", BASE - timedelta(hours=1))]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == ["a"]


def test_floor_larger_than_input_keeps_everything():
    items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(items, RetentionPolicy(min_latest=10))
    assert names(plan.keep) == ["a", "b"]
    assert plan.prune == ()


def test_reclaimed_bytes_sums_only_pruned_sizes():
    items = [
        art("keep", BASE, size=1000),
        art("p1", BASE - timedelta(days=1), size=250),
        art("pinned", BASE - timedelta(days=2), size=9999, pinned=True),
        art("p2", BASE - timedelta(days=3), size=750),
    ]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 1000
    assert names(plan.prune) == ["p1", "p2"]


def test_reclaimed_bytes_zero_when_nothing_pruned():
    items = [art("a", BASE, size=5)]
    assert plan_retention(items).reclaimed_bytes == 0


def test_protected_artifacts_never_marked_for_deletion():
    items = [
        art(f"n{i}", BASE - timedelta(hours=i * 7), size=i + 1, pinned=(i % 4 == 0))
        for i in range(40)
    ]
    policy = RetentionPolicy(hourly=3, daily=4, weekly=2, monthly=1, min_latest=2)
    plan = plan_retention(items, policy)
    pruned = set(names(plan.prune))
    kept = set(names(plan.keep))
    assert pruned.isdisjoint(kept)
    assert pruned | kept == {a.name for a in items}
    for artifact in items:
        if artifact.pinned:
            assert artifact.name not in pruned
    newest_two = [a.name for a in sorted(items, key=lambda a: a.created_at, reverse=True)[:2]]
    assert set(newest_two).isdisjoint(pruned)
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in plan.prune)


def test_ties_are_broken_by_name_deterministically():
    same = BASE
    items = [art("b", same), art("a", same), art("c", same)]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == ["c"]
    assert names(plan.prune) == ["b", "a"]


def test_duplicate_names_are_rejected():
    items = [art("dup", BASE), art("dup", BASE - timedelta(days=1))]
    with pytest.raises(ValueError, match="unique"):
        plan_retention(items)


def test_negative_size_is_rejected():
    with pytest.raises(ValueError):
        Artifact(name="x", created_at=BASE, size_bytes=-1)


def test_non_int_size_is_rejected():
    with pytest.raises(TypeError):
        Artifact(name="x", created_at=BASE, size_bytes=1.5)
    with pytest.raises(TypeError):
        Artifact(name="x", created_at=BASE, size_bytes=True)


def test_empty_name_is_rejected():
    with pytest.raises(ValueError):
        Artifact(name="", created_at=BASE)


@pytest.mark.parametrize("field_name", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_counts_are_rejected(field_name):
    with pytest.raises(ValueError):
        RetentionPolicy(**{field_name: -1})


@pytest.mark.parametrize("field_name", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_non_int_policy_counts_are_rejected(field_name):
    with pytest.raises(TypeError):
        RetentionPolicy(**{field_name: 1.0})
    with pytest.raises(TypeError):
        RetentionPolicy(**{field_name: True})


def test_none_policy_uses_defaults():
    items = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    assert names(plan_retention(items, None).keep) == ["a"]
