from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7c_079 import Artifact, RetentionPlan, plan_retention

UTC = timezone.utc


def art(name, ts, size=10, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return [a.name for a in items]


def test_hourly_keeps_newest_per_hour():
    base = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    arts = [
        art("a", base),
        art("b", base + timedelta(minutes=30)),
        art("c", base + timedelta(hours=1)),
    ]
    plan = plan_retention(arts, hourly=2, min_latest=0)
    assert names(plan.keep) == ["c", "b"]
    assert names(plan.prune) == ["a"]


def test_daily_keeps_newest_per_day():
    arts = [
        art("d1a", datetime(2026, 1, 1, 1, tzinfo=UTC)),
        art("d1b", datetime(2026, 1, 1, 23, tzinfo=UTC)),
        art("d2", datetime(2026, 1, 2, 5, tzinfo=UTC)),
        art("d3", datetime(2026, 1, 3, 5, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, daily=2, min_latest=0)
    assert names(plan.keep) == ["d3", "d2"]
    assert names(plan.prune) == ["d1b", "d1a"]


def test_weekly_uses_iso_weeks_and_boundary():
    # 2026-01-04 is a Sunday (ISO week 1); 2026-01-05 is Monday (ISO week 2).
    arts = [
        art("sun", datetime(2026, 1, 4, 23, 59, tzinfo=UTC)),
        art("mon", datetime(2026, 1, 5, 0, 0, tzinfo=UTC)),
        art("mon2", datetime(2026, 1, 6, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, weekly=2, min_latest=0)
    assert names(plan.keep) == ["mon2", "sun"]
    assert names(plan.prune) == ["mon"]


def test_monthly_boundary_month_end_and_start():
    arts = [
        art("jan31", datetime(2026, 1, 31, 23, 59, 59, tzinfo=UTC)),
        art("feb1", datetime(2026, 2, 1, 0, 0, 0, tzinfo=UTC)),
        art("feb28", datetime(2026, 2, 28, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, monthly=2, min_latest=0)
    assert names(plan.keep) == ["feb28", "jan31"]
    assert names(plan.prune) == ["feb1"]


def test_timezone_aware_non_utc_buckets_in_utc():
    plus2 = timezone(timedelta(hours=2))
    # 2026-01-01 01:00 at +02:00 is 2025-12-31 23:00 UTC -> different UTC day.
    a = art("local", datetime(2026, 1, 1, 1, 0, tzinfo=plus2))
    b = art("utc_day", datetime(2025, 12, 31, 12, 0, tzinfo=UTC))
    plan = plan_retention([a, b], daily=1, min_latest=0)
    # Both fall on UTC day 2025-12-31 -> only the newest (local, 23:00 UTC) kept.
    assert names(plan.keep) == ["local"]
    assert names(plan.prune) == ["utc_day"]


def test_mixed_offsets_compare_by_instant():
    plus5 = timezone(timedelta(hours=5))
    older = art("older", datetime(2026, 3, 1, 12, 0, tzinfo=UTC))
    newer = art("newer", datetime(2026, 3, 1, 10, 0, tzinfo=plus5))  # 05:00 UTC
    plan = plan_retention([older, newer], min_latest=1)
    assert names(plan.keep) == ["older"]


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        plan_retention([art("x", datetime(2026, 1, 1))])


def test_negative_counts_rejected():
    arts = [art("x", datetime(2026, 1, 1, tzinfo=UTC))]
    for kw in ("hourly", "daily", "weekly", "monthly", "min_latest"):
        with pytest.raises(ValueError):
            plan_retention(arts, **{kw: -1})


def test_negative_size_and_duplicate_names_rejected():
    ts = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="size_bytes"):
        plan_retention([art("x", ts, size=-1)])
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention([art("x", ts), art("x", ts)])


def test_empty_input_returns_empty_plan():
    plan = plan_retention([], hourly=3, daily=3)
    assert plan == RetentionPlan()
    assert plan.reclaimed_bytes == 0


def test_zero_counts_still_keep_min_latest_floor():
    base = datetime(2026, 5, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(days=i), size=5) for i in range(4)]
    plan = plan_retention(arts, min_latest=2)
    assert names(plan.keep) == ["a3", "a2"]
    assert names(plan.prune) == ["a1", "a0"]
    assert plan.reclaimed_bytes == 10


def test_zero_counts_and_zero_floor_prunes_everything():
    base = datetime(2026, 5, 1, tzinfo=UTC)
    arts = [art("a", base, size=7), art("b", base + timedelta(days=1), size=3)]
    plan = plan_retention(arts, min_latest=0)
    assert plan.keep == ()
    assert names(plan.prune) == ["b", "a"]
    assert plan.reclaimed_bytes == 10


def test_pinned_artifacts_always_kept():
    base = datetime(2026, 5, 1, tzinfo=UTC)
    arts = [
        art("old_pinned", base, size=100, pinned=True),
        art("mid", base + timedelta(days=1), size=20),
        art("new", base + timedelta(days=2), size=1),
    ]
    plan = plan_retention(arts, min_latest=0)
    assert names(plan.keep) == ["old_pinned"]
    assert names(plan.prune) == ["new", "mid"]
    assert "old_pinned" in plan.protected
    assert plan.reclaimed_bytes == 21


def test_pinned_is_not_counted_against_tier_budget_incorrectly():
    base = datetime(2026, 5, 1, tzinfo=UTC)
    arts = [
        art("p", base, pinned=True),
        art("q", base + timedelta(hours=1)),
    ]
    plan = plan_retention(arts, hourly=1, min_latest=0)
    assert set(names(plan.keep)) == {"p", "q"}
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_no_pinned_or_protected_artifact_in_prune():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    arts = [
        art(f"n{i}", base + timedelta(hours=i * 7), size=i + 1, pinned=(i % 4 == 0))
        for i in range(40)
    ]
    plan = plan_retention(arts, hourly=3, daily=3, weekly=2, monthly=2, min_latest=3)
    pruned = set(names(plan.prune))
    assert not any(a.pinned for a in plan.prune)
    assert pruned.isdisjoint(plan.protected)
    assert pruned | set(names(plan.keep)) == {a.name for a in arts}
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in plan.prune)


def test_byte_reclamation_sums_prune_only():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    arts = [
        art("a", base, size=1000),
        art("b", base + timedelta(hours=1), size=250),
        art("c", base + timedelta(hours=2), size=5),
    ]
    plan = plan_retention(arts, hourly=1, min_latest=1)
    assert names(plan.keep) == ["c"]
    assert plan.reclaimed_bytes == 1250



def test_inputs_not_mutated_and_deterministic():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    arts = [art("b", base), art("a", base), art("c", base + timedelta(days=1))]
    snapshot = list(arts)
    first = plan_retention(arts, daily=1, min_latest=1)
    second = plan_retention(list(reversed(arts)), daily=1, min_latest=1)
    assert arts == snapshot
    assert first == second


def test_tier_counts_are_independent_and_additive():
    base = datetime(2026, 6, 15, 12, tzinfo=UTC)
    arts = [art(f"x{i}", base - timedelta(days=i * 40)) for i in range(6)]
    plan_m = plan_retention(arts, monthly=3, min_latest=0)
    assert len(plan_m.keep) == 3
    plan_all = plan_retention(arts, hourly=0, daily=0, weekly=0, monthly=0, min_latest=0)
    assert plan_all.keep == ()
