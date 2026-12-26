from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d25o6a_164 import (
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def art(name: str, ts: datetime, size: int = 10) -> Artifact:
    return Artifact(name=name, timestamp=ts, size_bytes=size)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


# --- C1: classification by tier counts -------------------------------------

def test_hourly_keeps_newest_per_hour_for_n_hours():
    base = datetime(2024, 3, 10, 12, 0, tzinfo=UTC)
    arts = [
        art("h0a", base),
        art("h0b", base + timedelta(minutes=30)),  # newest in hour 12
        art("h1", base - timedelta(hours=1)),
        art("h2", base - timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h0b", "h1"}
    assert names(plan.prune) == {"h0a", "h2"}


def test_daily_keeps_newest_per_utc_day():
    arts = [
        art("d3", datetime(2024, 1, 3, 9, tzinfo=UTC)),
        art("d2a", datetime(2024, 1, 2, 1, tzinfo=UTC)),
        art("d2b", datetime(2024, 1, 2, 23, tzinfo=UTC)),
        art("d1", datetime(2024, 1, 1, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3", "d2b"}
    assert names(plan.prune) == {"d2a", "d1"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2024-01-07 is a Sunday (ISO week 1 of 2024); 2024-01-08 is Monday (week 2).
    arts = [
        art("w2", datetime(2024, 1, 8, 0, 0, tzinfo=UTC)),
        art("w1b", datetime(2024, 1, 7, 23, 59, tzinfo=UTC)),
        art("w1a", datetime(2024, 1, 1, 8, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w2", "w1b"}
    assert names(plan.prune) == {"w1a"}


def test_monthly_keeps_newest_per_month():
    arts = [
        art("m3", datetime(2024, 3, 1, tzinfo=UTC)),
        art("m2b", datetime(2024, 2, 29, 23, tzinfo=UTC)),
        art("m2a", datetime(2024, 2, 1, tzinfo=UTC)),
        art("m1", datetime(2024, 1, 31, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"m3", "m2b"}
    assert names(plan.prune) == {"m2a", "m1"}


def test_tiers_combine_and_reasons_are_reported():
    arts = [
        art("a", datetime(2024, 5, 10, 10, tzinfo=UTC)),
        art("b", datetime(2024, 5, 9, 10, tzinfo=UTC)),
        art("c", datetime(2024, 4, 9, 10, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, monthly=2, min_latest=0))
    assert names(plan.keep) == {"a", "c"}
    assert plan.reasons == {"a": ("daily", "monthly"), "c": ("monthly",)}


def test_zero_counts_prune_everything_beyond_floor():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"x{i}", base + timedelta(days=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {f"x{i}" for i in range(5)}


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3, min_latest=3))
    assert plan.keep == () and plan.prune == () and plan.reclaimed_bytes == 0


# --- C4: timezone-aware UTC timestamps --------------------------------------

def test_non_utc_offsets_are_bucketed_in_utc():
    # 2024-01-01T00:30+05:00 is 2023-12-31T19:30 UTC -> UTC day 2023-12-31.
    late = art("late", datetime(2024, 1, 1, 0, 30, tzinfo=timezone(timedelta(hours=5))))
    other = art("other", datetime(2023, 12, 31, 3, 0, tzinfo=UTC))
    plan = plan_retention([late, other], RetentionPolicy(daily=1, min_latest=0))
    # Both fall on UTC day 2023-12-31; "late" is newer (19:30 UTC vs 03:00 UTC).
    assert names(plan.keep) == {"late"}
    assert names(plan.prune) == {"other"}


def test_artifact_timestamp_normalised_to_utc():
    a = art("a", datetime(2024, 1, 1, 9, 0, tzinfo=timezone(timedelta(hours=9))))
    assert a.timestamp == datetime(2024, 1, 1, 0, 0, tzinfo=UTC)
    assert a.timestamp.utcoffset() == timedelta(0)


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="n", timestamp=datetime(2024, 1, 1), size_bytes=1)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact(name="n", timestamp=datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-1)


def test_duplicate_names_rejected():
    ts = datetime(2024, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("dup", ts), art("dup", ts)], RetentionPolicy())


def test_negative_policy_counts_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError):
        RetentionPolicy(min_latest=-1)


# --- C4: bucket boundaries ---------------------------------------------------

def test_hour_boundary_is_exclusive_at_next_hour():
    arts = [
        art("end", datetime(2024, 1, 1, 10, 59, 59, tzinfo=UTC)),
        art("start", datetime(2024, 1, 1, 10, 0, 0, tzinfo=UTC)),
        art("next", datetime(2024, 1, 1, 11, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"next", "end"}
    assert names(plan.prune) == {"start"}


def test_day_boundary_at_midnight_utc():
    arts = [
        art("day2", datetime(2024, 1, 2, 0, 0, tzinfo=UTC)),
        art("day1", datetime(2024, 1, 1, 23, 59, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"day1", "day2"}


def test_month_boundary_across_year_end():
    arts = [
        art("jan", datetime(2024, 1, 1, tzinfo=UTC)),
        art("dec", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert names(plan.keep) == {"jan"}
    assert names(plan.prune) == {"dec"}


def test_iso_week_boundary_across_year_end():
    # 2024-12-30 (Mon) starts ISO week 2025-W01; 2024-12-29 (Sun) is 2024-W52.
    arts = [
        art("w01", datetime(2024, 12, 30, tzinfo=UTC)),
        art("w52", datetime(2024, 12, 29, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"w01"}


# --- C2: pinned overrides and latest-N floor ---------------------------------

def test_pinned_artifact_kept_even_with_zero_counts():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("old", base), art("mid", base + timedelta(days=1)), art("new", base + timedelta(days=2))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0), pinned=["old"])
    assert names(plan.keep) == {"old"}
    assert names(plan.prune) == {"mid", "new"}
    assert plan.reasons == {"old": ("pinned",)}


def test_pinned_unknown_name_is_ignored():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0), pinned=["ghost"])
    assert names(plan.keep) == set() and names(plan.prune) == {"a"}


def test_latest_floor_kept_with_all_zero_counts():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(hours=i)) for i in range(6)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == {"a5", "a4", "a3"}
    assert all(r == ("latest",) for r in plan.reasons.values())


def test_latest_floor_default_is_three():
    assert RetentionPolicy().min_latest == 3


def test_floor_and_pins_never_pruned_even_when_older_than_tiers():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"a{i}", base + timedelta(days=i), size=100) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=2), pinned=["a0", "a3"])
    protected = {"a9", "a8", "a0", "a3"}
    assert protected <= names(plan.keep)
    assert not (protected & names(plan.prune))
    assert plan.reasons["a0"] == ("pinned",)
    assert plan.reasons["a9"] == ("daily", "latest")


def test_pinned_and_floor_overlap_reports_both_reasons():
    arts = [art("p", datetime(2024, 1, 1, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned=["p"])
    assert plan.reasons == {"p": ("latest", "pinned")}


# --- C3: byte reclamation and invariant --------------------------------------

def test_reclaimed_bytes_sums_only_pruned_artifacts():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [
        art("a", base, size=1000),
        art("b", base + timedelta(days=1), size=250),
        art("c", base + timedelta(days=2), size=5),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 1250
    assert plan.kept_bytes == 5
    assert plan.reclaimed_bytes + plan.kept_bytes == sum(a.size_bytes for a in arts)


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=999)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0


def test_pinned_bytes_are_not_reclaimed():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art("big-pinned", base, size=10**9), art("small", base + timedelta(days=1), size=1)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0), pinned=["big-pinned"])
    assert plan.reclaimed_bytes == 1
    assert "big-pinned" in names(plan.keep)


def test_no_pinned_or_floor_artifact_in_prune_set_property():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    arts = [art(f"v{i}", base + timedelta(hours=7 * i), size=i + 1) for i in range(40)]
    pins = ["v0", "v13", "v39"]
    policy = RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1, min_latest=4)
    plan = plan_retention(arts, policy, pinned=pins)
    prune_names = names(plan.prune)
    assert not (set(pins) & prune_names)
    newest_four = {a.name for a in sorted(arts, key=lambda a: a.timestamp)[-4:]}
    assert not (newest_four & prune_names)
    assert names(plan.keep) | prune_names == names(arts)
    assert not (names(plan.keep) & prune_names)
