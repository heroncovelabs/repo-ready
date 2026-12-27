from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o10c_090 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(arts):
    return {a.name for a in arts}


# --- C1: classification into keep vs prune by GFS counts ---------------------

def test_hourly_keeps_newest_per_recent_hour():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        art("h12a", base),
        art("h12b", base + timedelta(minutes=30)),  # newest in hour 12
        art("h11", base - timedelta(hours=1)),
        art("h10", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h12b", "h11"}
    assert names(plan.prune) == {"h12a", "h10"}


def test_daily_keeps_newest_per_recent_day():
    arts = [
        art("d3a", datetime(2024, 3, 3, 8, tzinfo=UTC)),
        art("d3b", datetime(2024, 3, 3, 20, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 2, 9, tzinfo=UTC)),
        art("d1", datetime(2024, 3, 1, 9, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3b", "d2"}
    assert names(plan.prune) == {"d3a", "d1"}


def test_weekly_keeps_newest_per_iso_week():
    # 2024-03-04 is a Monday (ISO week 10); 2024-03-10 is Sunday of same week.
    arts = [
        art("w10-mon", datetime(2024, 3, 4, tzinfo=UTC)),
        art("w10-sun", datetime(2024, 3, 10, 23, tzinfo=UTC)),
        art("w9", datetime(2024, 2, 28, tzinfo=UTC)),  # Wednesday, ISO week 9
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w10-sun", "w9"}
    assert names(plan.prune) == {"w10-mon"}


def test_monthly_keeps_newest_per_month():
    arts = [
        art("mar1", datetime(2024, 3, 1, tzinfo=UTC)),
        art("mar31", datetime(2024, 3, 31, 23, 59, tzinfo=UTC)),
        art("feb", datetime(2024, 2, 15, tzinfo=UTC)),
        art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"mar31", "feb"}
    assert names(plan.prune) == {"mar1", "jan"}


def test_union_of_granularities_keeps_artifact_once_with_all_reasons():
    arts = [
        art("new", datetime(2024, 3, 10, 12, tzinfo=UTC)),
        art("old", datetime(2024, 3, 10, 11, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=1, weekly=1, monthly=1, min_latest=0))
    assert names(plan.keep) == {"new", "old"}
    assert plan.prune == ()
    assert plan.reasons["new"] == frozenset({"hourly", "daily", "weekly", "monthly"})
    assert plan.reasons["old"] == frozenset({"hourly"})


def test_keep_and_prune_partition_inputs():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(hours=i * 7)) for i in range(40)]
    plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=3, weekly=2, monthly=1))
    assert names(plan.keep) | names(plan.prune) == names(arts)
    assert names(plan.keep) & names(plan.prune) == set()


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=5))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


def test_negative_policy_count_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)


def test_duplicate_names_rejected():
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention([art("x", ts), art("x", ts)])


# --- C2: pinned overrides and latest-N floor ---------------------------------

def test_latest_floor_preserved_when_all_counts_zero():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == {"a4", "a3", "a2"}
    assert names(plan.prune) == {"a1", "a0"}
    assert plan.reasons["a4"] == frozenset({"latest"})


def test_zero_counts_and_zero_floor_prunes_everything_unpinned():
    ts = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [art("a", ts), art("b", ts + timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_default_policy_keeps_latest_one():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [art("old", base), art("new", base + timedelta(days=1))]
    plan = plan_retention(arts)
    assert names(plan.keep) == {"new"}
    assert names(plan.prune) == {"old"}


def test_pinned_artifact_kept_even_with_zero_counts():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [
        art("pinned-old", base, pinned=True),
        art("unpinned", base + timedelta(days=1)),
        art("newest", base + timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert "pinned-old" in names(plan.keep)
    assert "pinned-old" not in names(plan.prune)
    assert plan.reasons["pinned-old"] == frozenset({"pinned"})
    assert names(plan.prune) == {"unpinned"}


def test_pinned_artifact_occupies_its_bucket_and_is_additive():
    base = datetime(2024, 5, 1, 10, tzinfo=UTC)
    arts = [
        art("pinned", base + timedelta(hours=1), pinned=True),
        art("a", base),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    # The pinned artifact is the newest in hour 11, so it fills the single
    # hourly slot; "a" (hour 10) is not kept by buckets and is pruned.
    assert names(plan.keep) == {"pinned"}
    assert names(plan.prune) == {"a"}
    assert plan.reasons["pinned"] == frozenset({"pinned", "hourly"})


def test_pinned_reason_is_recorded_alongside_others():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [art("p", base, pinned=True), art("n", base + timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=1))
    assert plan.reasons["p"] == frozenset({"pinned"})
    assert plan.reasons["n"] == frozenset({"latest", "daily"})


# --- C3: byte reclamation and protection invariant ---------------------------

def test_reclaimed_bytes_sums_pruned_sizes_only():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [
        art("a", base, size=1000),
        art("b", base + timedelta(days=1), size=250),
        art("c", base + timedelta(days=2), size=4),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 1250


def test_reclaimed_bytes_excludes_pinned_sizes():
    base = datetime(2024, 5, 1, tzinfo=UTC)
    arts = [
        art("big-pinned", base, size=10_000, pinned=True),
        art("small", base + timedelta(days=1), size=7),
        art("newest", base + timedelta(days=2), size=1),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 7


def test_no_pinned_or_floor_artifact_ever_pruned():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art(f"a{i}", base + timedelta(hours=i * 5), pinned=(i % 4 == 0))
        for i in range(60)
    ]
    for policy in (
        RetentionPolicy(),
        RetentionPolicy(min_latest=5),
        RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=2),
    ):
        plan = plan_retention(arts, policy)
        pruned = names(plan.prune)
        assert not any(a.pinned for a in arts if a.name in pruned)
        newest = sorted(arts, key=lambda a: a.created_at, reverse=True)
        assert not ({a.name for a in newest[: policy.min_latest]} & pruned)


def test_zero_size_artifacts_reclaim_zero():
    ts = datetime(2024, 5, 1, tzinfo=UTC)
    plan = plan_retention([art("a", ts, size=0), art("b", ts + timedelta(days=1), size=0)], RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        art("bad", datetime(2024, 1, 1, tzinfo=UTC), size=-1)


# --- C4: timezone, bucket boundaries, pins, byte reclamation -----------------

def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="naive", created_at=datetime(2024, 1, 1))


def test_non_utc_offsets_normalised_to_utc_buckets():
    # 2024-03-10 01:30 at UTC+05:00 is 2024-03-09 20:30 UTC: same UTC day as 20:00.
    plus5 = timezone(timedelta(hours=5))
    arts = [
        art("local", datetime(2024, 3, 10, 1, 30, tzinfo=plus5)),
        art("utc-day9", datetime(2024, 3, 9, 20, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"local"}  # newest in UTC day 2024-03-09
    assert names(plan.prune) == {"utc-day9"}


def test_utc_day_boundary_is_midnight_utc():
    arts = [
        art("before", datetime(2024, 3, 9, 23, 59, 59, tzinfo=UTC)),
        art("after", datetime(2024, 3, 10, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"before", "after"}
    assert plan.reasons["before"] == frozenset({"daily"})


def test_hour_boundary_at_exact_hour():
    arts = [
        art("h10-59", datetime(2024, 3, 10, 10, 59, 59, tzinfo=UTC)),
        art("h11-00", datetime(2024, 3, 10, 11, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10-59", "h11-00"}
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"h11-00"}


def test_iso_week_boundary_sunday_vs_monday():
    # Sunday 2024-03-03 is ISO week 9; Monday 2024-03-04 starts week 10.
    arts = [
        art("sun", datetime(2024, 3, 3, 23, 59, tzinfo=UTC)),
        art("mon", datetime(2024, 3, 4, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"sun", "mon"}
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"mon"}


def test_iso_week_across_year_boundary():
    # 2024-12-30 (Monday) and 2025-01-01 (Wednesday) share ISO week 2025-W01.
    arts = [
        art("dec30", datetime(2024, 12, 30, tzinfo=UTC)),
        art("jan1", datetime(2025, 1, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"jan1"}


def test_month_boundary_end_of_february_leap_year():
    arts = [
        art("feb29", datetime(2024, 2, 29, 23, tzinfo=UTC)),
        art("mar1", datetime(2024, 3, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"feb29", "mar1"}
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert names(plan.keep) == {"mar1"}


def test_pinned_override_survives_bucket_pruning_with_byte_accounting():
    base = datetime(2024, 6, 1, tzinfo=UTC)
    arts = [
        art("old-pinned", base, size=500, pinned=True),
        art("old", base + timedelta(hours=1), size=300),
        art("new", base + timedelta(days=10), size=200),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1, min_latest=1))
    assert names(plan.prune) == {"old"}
    assert plan.reclaimed_bytes == 300
    assert "old-pinned" in names(plan.keep)
