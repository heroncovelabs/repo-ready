from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_004 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    protected_names,
    verify_plan,
)

UTC = timezone.utc
BASE = datetime(2024, 3, 15, 12, 0, tzinfo=UTC)  # a Friday


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items) -> set[str]:
    return {a.name for a in items}


# --- C1: classification by tier counts -------------------------------------

def test_hourly_keeps_newest_per_recent_hour():
    arts = [
        art("h10a", datetime(2024, 3, 15, 10, 5, tzinfo=UTC)),
        art("h10b", datetime(2024, 3, 15, 10, 50, tzinfo=UTC)),
        art("h09", datetime(2024, 3, 15, 9, 30, tzinfo=UTC)),
        art("h08", datetime(2024, 3, 15, 8, 30, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10b", "h09"}
    assert names(plan.prune) == {"h10a", "h08"}


def test_daily_keeps_newest_per_recent_day():
    arts = [
        art("d15", datetime(2024, 3, 15, 1, tzinfo=UTC)),
        art("d14a", datetime(2024, 3, 14, 1, tzinfo=UTC)),
        art("d14b", datetime(2024, 3, 14, 23, tzinfo=UTC)),
        art("d13", datetime(2024, 3, 13, 23, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d15", "d14b"}
    assert names(plan.prune) == {"d14a", "d13"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2024-03-10 is a Sunday (ends ISO week 10); 2024-03-11 is Monday (week 11).
    arts = [
        art("w11", datetime(2024, 3, 11, 0, 30, tzinfo=UTC)),
        art("w10late", datetime(2024, 3, 10, 23, 0, tzinfo=UTC)),
        art("w10early", datetime(2024, 3, 4, 9, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w11", "w10late"}
    assert names(plan.prune) == {"w10early"}


def test_monthly_keeps_newest_per_recent_month_across_year_boundary():
    arts = [
        art("jan25", datetime(2025, 1, 2, tzinfo=UTC)),
        art("dec24a", datetime(2024, 12, 1, tzinfo=UTC)),
        art("dec24b", datetime(2024, 12, 31, 23, 59, tzinfo=UTC)),
        art("nov24", datetime(2024, 11, 30, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"jan25", "dec24b"}
    assert names(plan.prune) == {"dec24a", "nov24"}


def test_tiers_union_their_keep_sets():
    arts = [
        art(f"a{i}", BASE - timedelta(days=i)) for i in range(10)
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=0))
    assert names(plan.keep) == {"a0", "a1", "a2"}
    # a0=Mar15 ... a4=Mar11 (ISO week 11), a5=Mar10 (Sun, ISO week 10).
    # daily=2 keeps a0,a1; weekly=2 keeps newest of week 11 (a0) and week 10 (a5).
    plan = plan_retention(arts, RetentionPolicy(daily=2, weekly=2, min_latest=0))
    assert names(plan.keep) == {"a0", "a1", "a5"}


def test_reasons_record_which_tier_kept_an_artifact():
    arts = [art("new", BASE), art("old", BASE - timedelta(days=40))]
    plan = plan_retention(arts, RetentionPolicy(daily=1, monthly=2, min_latest=0))
    assert plan.reasons["new"] == ("daily", "monthly")
    assert plan.reasons["old"] == ("monthly",)


# --- C2: latest-N floor and zero counts ------------------------------------

def test_zero_counts_still_keep_latest_floor():
    arts = [art(f"a{i}", BASE - timedelta(hours=i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert names(plan.keep) == {"a0", "a1"}
    assert plan.reasons["a0"] == ("latest",)


def test_zero_counts_and_zero_floor_prune_everything_unpinned():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_default_policy_keeps_newest_artifact():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep_names == ("a",)


def test_floor_larger_than_input_keeps_all():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=10))
    assert names(plan.keep) == {"a", "b"}
    assert plan.prune == ()


# --- C4: timezone-aware UTC handling ---------------------------------------

def test_non_utc_offset_is_normalised_to_utc():
    plus_two = timezone(timedelta(hours=2))
    # 2024-03-15 01:30 at +02:00 is 2024-03-14 23:30 UTC: the previous UTC day.
    a = art("local", datetime(2024, 3, 15, 1, 30, tzinfo=plus_two))
    assert a.created_at.utcoffset() == timedelta(0)
    assert a.created_at.date().isoformat() == "2024-03-14"
    b = art("utc", datetime(2024, 3, 14, 20, tzinfo=UTC))
    plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
    # Both fall on UTC day 2024-03-14, so only the newest (local at 23:30 UTC) is kept.
    assert plan.keep_names == ("local",)


def test_naive_timestamp_is_rejected():
    with pytest.raises(RetentionError, match="timezone-aware"):
        Artifact(name="naive", created_at=datetime(2024, 3, 15, 12, 0))


def test_non_datetime_timestamp_is_rejected():
    with pytest.raises(RetentionError):
        Artifact(name="str", created_at="2024-03-15T12:00:00Z")  # type: ignore[arg-type]


def test_duplicate_names_are_rejected():
    with pytest.raises(RetentionError, match="unique"):
        plan_retention([art("x", BASE), art("x", BASE)], RetentionPolicy())


def test_bucket_boundary_at_utc_midnight_splits_days():
    arts = [
        art("just_before", datetime(2024, 3, 14, 23, 59, 59, tzinfo=UTC)),
        art("midnight", datetime(2024, 3, 15, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"just_before", "midnight"}


def test_hour_boundary_is_exact():
    arts = [
        art("h09_59", datetime(2024, 3, 15, 9, 59, 59, tzinfo=UTC)),
        art("h10_00", datetime(2024, 3, 15, 10, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h09_59", "h10_00"}
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan.keep) == {"h10_00"}


def test_week_boundary_sunday_versus_monday():
    arts = [
        art("sun_end", datetime(2024, 3, 17, 23, 59, tzinfo=UTC)),  # ISO week 11
        art("mon_start", datetime(2024, 3, 18, 0, 0, tzinfo=UTC)),  # ISO week 12
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"sun_end", "mon_start"}
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan.keep) == {"mon_start"}


def test_month_boundary_end_of_february_leap_year():
    arts = [
        art("feb29", datetime(2024, 2, 29, 23, tzinfo=UTC)),
        art("mar1", datetime(2024, 3, 1, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"feb29", "mar1"}


# --- C2: pinned overrides --------------------------------------------------

def test_pinned_old_artifact_survives_zero_policy():
    pinned = art("pin", BASE - timedelta(days=400), pinned=True)
    other = art("other", BASE - timedelta(days=401))
    plan = plan_retention([pinned, other], RetentionPolicy(min_latest=0))
    assert names(plan.keep) == {"pin"}
    assert plan.reasons["pin"] == ("pinned",)
    assert names(plan.prune) == {"other"}


def test_pinned_artifact_does_not_consume_tier_slot_for_others():
    # Pinned artifact is kept regardless; tier counts still apply to the rest.
    arts = [
        art("new", BASE),
        art("older_pinned", BASE - timedelta(days=1), pinned=True),
        art("oldest", BASE - timedelta(days=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"new", "older_pinned"}
    assert names(plan.prune) == {"oldest"}


def test_pinned_override_is_never_pruned_even_when_newer_bucket_exists():
    arts = [
        art("pin_same_day", datetime(2024, 3, 15, 1, tzinfo=UTC), pinned=True),
        art("newer_same_day", datetime(2024, 3, 15, 2, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"pin_same_day", "newer_same_day"}
    assert "pin_same_day" not in plan.prune_names


def test_protected_names_include_pins_and_floor():
    arts = [art("a", BASE), art("b", BASE - timedelta(days=1)), art("c", BASE - timedelta(days=2), pinned=True)]
    assert protected_names(arts, RetentionPolicy(min_latest=1)) == {"a", "c"}


# --- C3: byte reclamation and safety verification --------------------------

def test_reclaimed_bytes_sums_only_pruned_sizes():
    arts = [
        art("keep", BASE, size=1_000),
        art("prune1", BASE - timedelta(days=1), size=250),
        art("prune2", BASE - timedelta(days=2), size=4_096),
        art("pinned", BASE - timedelta(days=3), size=999_999, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"prune1", "prune2"}
    assert plan.reclaimed_bytes == 4_346


def test_reclaimed_bytes_is_zero_when_nothing_pruned():
    arts = [art("a", BASE, size=500)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_zero_size_artifacts_reclaim_zero_bytes():
    arts = [art("a", BASE, size=0), art("b", BASE - timedelta(days=1), size=0)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 0


def test_negative_or_non_int_size_is_rejected():
    with pytest.raises(RetentionError):
        Artifact(name="neg", created_at=BASE, size_bytes=-1)
    with pytest.raises(RetentionError):
        Artifact(name="flt", created_at=BASE, size_bytes=1.5)  # type: ignore[arg-type]


def test_verify_plan_rejects_pinned_artifact_marked_for_deletion():
    pinned = art("pin", BASE - timedelta(days=9), size=5, pinned=True)
    keep = art("keep", BASE)
    bad = RetentionPlan(keep=(keep,), prune=(pinned,), reclaimed_bytes=5)
    with pytest.raises(RetentionSafetyError, match="pinned artifact"):
        verify_plan(bad, [keep, pinned], RetentionPolicy(min_latest=1))


def test_verify_plan_rejects_latest_floor_artifact_marked_for_deletion():
    newest = art("newest", BASE, size=7)
    older = art("older", BASE - timedelta(days=1), size=3)
    bad = RetentionPlan(keep=(older,), prune=(newest,), reclaimed_bytes=7)
    with pytest.raises(RetentionSafetyError, match="latest-N protected"):
        verify_plan(bad, [newest, older], RetentionPolicy(min_latest=1))


def test_verify_plan_rejects_wrong_reclaimed_bytes():
    a = art("a", BASE - timedelta(days=1), size=10)
    keep = art("keep", BASE)
    bad = RetentionPlan(keep=(keep,), prune=(a,), reclaimed_bytes=999)
    with pytest.raises(RetentionSafetyError, match="reclaimed"):
        verify_plan(bad, [keep, a], RetentionPolicy(min_latest=1))


def test_verify_plan_rejects_non_partition():
    a = art("a", BASE)
    b = art("b", BASE - timedelta(days=1))
    bad = RetentionPlan(keep=(a,), prune=(), reclaimed_bytes=0)
    with pytest.raises(RetentionSafetyError, match="partition"):
        verify_plan(bad, [a, b], RetentionPolicy(min_latest=1))


def test_planner_never_prunes_protected_under_random_like_sweep():
    arts = []
    for i in range(60):
        arts.append(
            art(
                f"x{i:03d}",
                BASE - timedelta(hours=7 * i),
                size=i + 1,
                pinned=(i % 11 == 0),
            )
        )
    policy = RetentionPolicy(hourly=3, daily=4, weekly=2, monthly=2, min_latest=5)
    plan = plan_retention(arts, policy)
    protected = protected_names(arts, policy)
    assert not (set(plan.prune_names) & protected)
    assert all(a.name in plan.keep_names for a in arts if a.pinned)
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in plan.prune)
    assert set(plan.keep_names) | set(plan.prune_names) == {a.name for a in arts}


def test_policy_rejects_negative_or_bool_counts():
    with pytest.raises(RetentionError):
        RetentionPolicy(daily=-1)
    with pytest.raises(RetentionError):
        RetentionPolicy(min_latest=True)  # type: ignore[arg-type]
