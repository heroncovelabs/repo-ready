from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d25o6a_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items) -> set[str]:
    return {a.name for a in items}


# C1: classification into keep vs prune by hourly/daily/weekly/monthly counts.

def test_hourly_keeps_newest_per_hour_bucket():
    arts = [
        art("h12", datetime(2024, 3, 15, 12, 30, tzinfo=UTC)),
        art("h12-early", datetime(2024, 3, 15, 12, 10, tzinfo=UTC)),
        art("h11", datetime(2024, 3, 15, 11, 5, tzinfo=UTC)),
        art("h10", datetime(2024, 3, 15, 10, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h12", "h11"}
    assert names(plan.prune) == {"h12-early", "h10"}


def test_daily_keeps_newest_per_utc_day():
    arts = [
        art("d15", BASE),
        art("d15-am", datetime(2024, 3, 15, 1, tzinfo=UTC)),
        art("d14", datetime(2024, 3, 14, 23, tzinfo=UTC)),
        art("d13", datetime(2024, 3, 13, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d15", "d14"}


def test_weekly_keeps_newest_per_iso_week():
    # 2024-03-11 (Mon) and 2024-03-17 (Sun) share ISO week 11; 2024-03-04 is week 10.
    arts = [
        art("w11-sun", datetime(2024, 3, 17, tzinfo=UTC)),
        art("w11-mon", datetime(2024, 3, 11, tzinfo=UTC)),
        art("w10", datetime(2024, 3, 4, tzinfo=UTC)),
        art("w9", datetime(2024, 2, 26, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w11-sun", "w10"}


def test_monthly_keeps_newest_per_month():
    arts = [
        art("mar", datetime(2024, 3, 31, tzinfo=UTC)),
        art("mar-early", datetime(2024, 3, 1, tzinfo=UTC)),
        art("feb", datetime(2024, 2, 10, tzinfo=UTC)),
        art("jan", datetime(2024, 1, 10, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"mar", "feb"}


def test_granularities_combine_as_union():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=3, min_latest=0))
    # Daily: a0 (Mar 15), a1 (Mar 14). Weekly: a0 (ISO week 11), a5 (Mar 10, week 10).
    assert names(plan.keep) == {"a0", "a1", "a5"}
    assert names(plan.keep) | names(plan.prune) == names(arts)


def test_partition_is_complete_and_disjoint():
    arts = [art(f"x{i}", BASE - timedelta(hours=i)) for i in range(20)]
    plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2))
    assert names(plan.keep) & names(plan.prune) == set()
    assert names(plan.keep) | names(plan.prune) == names(arts)


# C2: pinned artifacts and the latest-N floor survive zero counts.

def test_zero_counts_keep_only_latest_floor():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a0", "a1"}
    assert names(plan.prune) == {"a2", "a3", "a4"}


def test_zero_counts_and_zero_floor_prune_everything_unpinned():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(3)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a0", "a1", "a2"}


def test_pinned_artifact_kept_even_with_zero_counts():
    arts = [
        art("new", BASE),
        art("old-pinned", BASE - timedelta(days=400), pinned=True),
        art("old", BASE - timedelta(days=401)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert "old-pinned" in names(plan.keep)
    assert "old" in names(plan.prune)


def test_pinned_does_not_consume_bucket_slot():
    arts = [
        art("pinned-today", BASE, pinned=True),
        art("today", BASE - timedelta(minutes=5)),
        art("yesterday", BASE - timedelta(days=1)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"pinned-today", "today"}
    assert names(plan.prune) == {"yesterday"}


def test_floor_counts_pinned_artifacts():
    arts = [
        art("newest", BASE),
        art("second", BASE - timedelta(days=1)),
        art("pinned-old", BASE - timedelta(days=100), pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"newest", "pinned-old"}
    assert names(plan.prune) == {"second"}


def test_floor_protects_newest_even_when_pinned_not_chosen():
    arts = [art("only", BASE)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"only"}
    assert plan.prune == ()


# C3: reclaimed bytes and no protected artifact is ever marked for deletion.

def test_reclaimed_bytes_is_sum_of_prune_sizes():
    arts = [
        art("keep", BASE, size=1000),
        art("p1", BASE - timedelta(days=1), size=250),
        art("p2", BASE - timedelta(days=2), size=125),
        art("pinned", BASE - timedelta(days=3), size=9999, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"p1", "p2"}
    assert plan.reclaimed_bytes == 375


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", BASE, size=500)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0


def test_no_pinned_artifact_ever_marked_for_deletion():
    arts = [art(f"p{i}", BASE - timedelta(days=i), pinned=True) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.prune == ()
    verify_plan(plan)


def test_no_floor_artifact_ever_marked_for_deletion():
    arts = [art(f"a{i}", BASE - timedelta(days=i)) for i in range(6)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert names(plan.prune) & {"a0", "a1", "a2"} == set()


def test_verify_plan_rejects_pinned_deletion():
    pinned = art("pinned", BASE, pinned=True)
    bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset(), floor=frozenset())
    with pytest.raises(ValueError, match="pinned"):
        verify_plan(bad)


def test_verify_plan_rejects_floor_deletion():
    newest = art("newest", BASE)
    bad = RetentionPlan(
        keep=(), prune=(newest,), protected=frozenset(), floor=frozenset({"newest"})
    )
    with pytest.raises(ValueError, match="safety-floor"):
        verify_plan(bad)


def test_verify_plan_rejects_inconsistent_partition():
    a = art("a", BASE)
    bad = RetentionPlan(keep=(a,), prune=(a,), protected=frozenset({"a"}), floor=frozenset())
    with pytest.raises(ValueError):
        verify_plan(bad)


# C4: timezone-aware UTC, bucket boundaries, pinned overrides, byte reclamation.

def test_non_utc_aware_timestamp_normalised_to_utc():
    plus_two = timezone(timedelta(hours=2))
    a = Artifact("tz", datetime(2024, 3, 15, 14, 30, tzinfo=plus_two))
    assert a.created_at.tzinfo is not None
    assert a.created_at.utcoffset() == timedelta(0)
    assert a.created_at.hour == 12


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("naive", datetime(2024, 3, 15, 12, 0))


def test_utc_day_boundary_uses_utc_not_local_offset():
    # 2024-03-14 23:30 at UTC-5 is 2024-03-15 04:30 UTC, the same UTC day as "early".
    minus_five = timezone(timedelta(hours=-5))
    late_local = Artifact("late", datetime(2024, 3, 14, 23, 30, tzinfo=minus_five))
    early = Artifact("early", datetime(2024, 3, 15, 1, 0, tzinfo=UTC))
    prior = Artifact("prior", datetime(2024, 3, 14, 12, 0, tzinfo=UTC))
    plan = plan_retention([late_local, early, prior], RetentionPolicy(daily=2, min_latest=0))
    # UTC days: 03-15 -> {late, early} newest is late; 03-14 -> prior.
    assert names(plan.keep) == {"late", "prior"}
    assert names(plan.prune) == {"early"}


def test_hour_boundary_exact_minute_is_new_bucket():
    arts = [
        art("h12:00", datetime(2024, 3, 15, 12, 0, tzinfo=UTC)),
        art("h11:59", datetime(2024, 3, 15, 11, 59, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h12:00", "h11:59"}
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"h12:00"}


def test_month_boundary_new_year():
    arts = [
        art("jan1", datetime(2025, 1, 1, tzinfo=UTC)),
        art("dec31", datetime(2024, 12, 31, 23, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"jan1", "dec31"}
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert names(plan.keep) == {"jan1"}


def test_iso_week_boundary_sunday_to_monday():
    arts = [
        art("mon", datetime(2024, 3, 18, tzinfo=UTC)),
        art("sun", datetime(2024, 3, 17, 23, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"mon"}


def test_policy_rejects_negative_counts():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)


def test_duplicate_names_rejected():
    arts = [art("dup", BASE), art("dup", BASE - timedelta(days=1))]
    with pytest.raises(ValueError, match="unique"):
        plan_retention(arts, RetentionPolicy())


def test_plan_is_deterministic_with_equal_timestamps():
    arts = [art("b", BASE), art("a", BASE)]
    first = plan_retention(arts, RetentionPolicy(min_latest=1))
    second = plan_retention(list(reversed(arts)), RetentionPolicy(min_latest=1))
    assert first == second
    assert names(first.keep) == {"b"}  # ties broken by name, newest first
