from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d24e1_270 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def _art(name, when, size=10, pinned=False):
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def _names(artifacts):
    return {a.name for a in artifacts}


def test_keeps_newest_per_hour_and_prunes_rest():
    base = datetime(2026, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        _art("h12a", base + timedelta(minutes=5)),
        _art("h12b", base),
        _art("h11", base - timedelta(hours=1)),
        _art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2))
    assert _names(plan.keep) == {"h12a", "h11"}
    assert _names(plan.prune) == {"h12b", "h10"}


def test_daily_bucket_boundary_uses_utc_midnight():
    arts = [
        _art("d1-late", datetime(2026, 1, 2, 23, 59, 59, tzinfo=UTC)),
        _art("d1-early", datetime(2026, 1, 2, 0, 0, 0, tzinfo=UTC)),
        _art("d0", datetime(2026, 1, 1, 23, 59, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2))
    assert _names(plan.keep) == {"d1-late", "d0"}
    assert _names(plan.prune) == {"d1-early"}


def test_timezone_offsets_are_normalised_to_utc():
    # 2026-01-01 00:30 at UTC+02:00 is 2025-12-31 22:30 UTC, so it is the
    # previous UTC day and must not share a daily bucket with 2026-01-01 UTC.
    plus_two = timezone(timedelta(hours=2))
    arts = [
        _art("local-jan1", datetime(2026, 1, 1, 0, 30, tzinfo=plus_two)),
        _art("utc-dec31", datetime(2025, 12, 31, 22, 45, tzinfo=UTC)),
        _art("utc-jan1", datetime(2026, 1, 1, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=3))
    # Each UTC day keeps its newest artifact: Jan 1 -> utc-jan1 (01:00 UTC),
    # Dec 31 -> utc-dec31 (22:45 UTC); local-jan1 (22:30 UTC Dec 31) is older.
    assert _names(plan.keep) == {"utc-jan1", "utc-dec31"}
    assert _names(plan.prune) == {"local-jan1"}


def test_weekly_buckets_are_iso_weeks_starting_monday():
    # 2026-03-08 is a Sunday, 2026-03-09 a Monday (new ISO week).
    arts = [
        _art("mon", datetime(2026, 3, 9, 0, 0, tzinfo=UTC)),
        _art("sun-late", datetime(2026, 3, 8, 23, 59, tzinfo=UTC)),
        _art("sun-early", datetime(2026, 3, 8, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2))
    assert _names(plan.keep) == {"mon", "sun-late"}
    assert _names(plan.prune) == {"sun-early"}


def test_monthly_buckets_and_year_boundary():
    arts = [
        _art("jan-2027", datetime(2027, 1, 1, 0, 0, tzinfo=UTC)),
        _art("dec-2026-late", datetime(2026, 12, 31, 23, 0, tzinfo=UTC)),
        _art("dec-2026-early", datetime(2026, 12, 1, 0, 0, tzinfo=UTC)),
        _art("nov-2026", datetime(2026, 11, 30, 23, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2))
    assert _names(plan.keep) == {"jan-2027", "dec-2026-late"}
    assert _names(plan.prune) == {"dec-2026-early", "nov-2026"}


def test_tiers_union_and_zero_counts_keep_nothing_extra():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [_art(f"a{i}", base - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep == ()
    assert _names(plan.prune) == {f"a{i}" for i in range(5)}


def test_pinned_artifacts_survive_zero_retention():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [
        _art("old-pinned", base - timedelta(days=400), pinned=True),
        _art("old", base - timedelta(days=401)),
    ]
    plan = plan_retention(arts, RetentionPolicy())
    assert _names(plan.keep) == {"old-pinned"}
    assert _names(plan.prune) == {"old"}


def test_min_latest_floor_survives_zero_retention():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [_art(f"a{i}", base - timedelta(hours=i)) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert _names(plan.keep) == {"a0", "a1"}
    assert _names(plan.prune) == {"a2", "a3"}


def test_min_latest_larger_than_input_keeps_all():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [_art("only", base)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=5))
    assert _names(plan.keep) == {"only"}
    assert plan.prune == ()


def test_protected_artifacts_never_marked_for_deletion():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [_art(f"a{i}", base - timedelta(days=i * 40), pinned=(i % 3 == 0)) for i in range(12)]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=2))
    pinned = {a.name for a in arts if a.pinned}
    latest = {a.name for a in sorted(arts, key=lambda a: a.created_at, reverse=True)[:2]}
    assert pinned | latest <= _names(plan.keep)
    assert not (_names(plan.prune) & (pinned | latest))
    assert _names(plan.keep) | _names(plan.prune) == _names(arts)


def test_reclaimed_bytes_sums_pruned_sizes_only():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [
        _art("keep-pinned", base - timedelta(days=9), size=1000, pinned=True),
        _art("new", base, size=500),
        _art("old1", base - timedelta(days=2), size=200),
        _art("old2", base - timedelta(days=3), size=300),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert _names(plan.prune) == {"old1", "old2"}
    assert plan.reclaimed_bytes == 500


def test_reclaimed_bytes_zero_when_nothing_pruned():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan == RetentionPlan()
    assert plan.reclaimed_bytes == 0


def test_empty_input_returns_empty_plan():
    plan = plan_retention([], RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1))
    assert plan.keep == ()
    assert plan.prune == ()


def test_output_is_newest_first_and_deterministic():
    base = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)
    arts = [_art("b", base), _art("a", base), _art("c", base - timedelta(hours=3))]
    policy = RetentionPolicy(min_latest=2, hourly=5)
    first = plan_retention(arts, policy)
    second = plan_retention(list(reversed(arts)), policy)
    assert first == second
    assert [a.name for a in first.keep] == ["b", "a", "c"]


def test_naive_datetime_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="x", created_at=datetime(2026, 1, 1), size_bytes=1)


def test_invalid_artifact_fields_rejected():
    when = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError):
        Artifact(name="", created_at=when, size_bytes=1)
    with pytest.raises(TypeError):
        Artifact(name="x", created_at="2026-01-01", size_bytes=1)
    with pytest.raises(TypeError):
        Artifact(name="x", created_at=when, size_bytes=1.5)
    with pytest.raises(TypeError):
        Artifact(name="x", created_at=when, size_bytes=True)
    with pytest.raises(ValueError):
        Artifact(name="x", created_at=when, size_bytes=-1)


@pytest.mark.parametrize("field_name", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_counts_rejected(field_name):
    with pytest.raises(ValueError, match=field_name):
        RetentionPolicy(**{field_name: -1})


@pytest.mark.parametrize("field_name", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_non_int_policy_counts_rejected(field_name):
    with pytest.raises(TypeError, match=field_name):
        RetentionPolicy(**{field_name: 1.0})
    with pytest.raises(TypeError, match=field_name):
        RetentionPolicy(**{field_name: True})


def test_duplicate_names_rejected():
    when = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="unique"):
        plan_retention([_art("x", when), _art("x", when)], RetentionPolicy())
