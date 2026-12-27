from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o10c_102 import (
    REASON_MIN_LATEST,
    REASON_PINNED,
    Artifact,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def art(name: str, ts: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(artifacts) -> set[str]:
    return {a.name for a in artifacts}


# --- C1: GFS classification -------------------------------------------------


def test_hourly_keeps_newest_per_hour_for_requested_count():
    arts = [
        art("h10a", utc(2024, 5, 1, 10, 5)),
        art("h10b", utc(2024, 5, 1, 10, 50)),  # newest in hour 10
        art("h09", utc(2024, 5, 1, 9, 30)),
        art("h08", utc(2024, 5, 1, 8, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10b", "h09"}
    assert names(plan.prune) == {"h10a", "h08"}


def test_daily_keeps_newest_per_day():
    arts = [
        art("d3", utc(2024, 5, 3, 1)),
        art("d2a", utc(2024, 5, 2, 1)),
        art("d2b", utc(2024, 5, 2, 23, 59)),  # newest on 2024-05-02
        art("d1", utc(2024, 5, 1, 12)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"d3", "d2b"}


def test_weekly_uses_iso_weeks_monday_start():
    # 2024-05-05 is a Sunday (end of ISO week 18); 2024-05-06 is Monday (week 19).
    arts = [
        art("mon19", utc(2024, 5, 6, 0, 0)),
        art("sun18", utc(2024, 5, 5, 23, 59)),
        art("mon18", utc(2024, 4, 29, 0, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"mon19", "sun18"}
    assert names(plan.prune) == {"mon18"}


def test_monthly_keeps_newest_per_calendar_month():
    arts = [
        art("jan31", utc(2024, 1, 31, 23, 59)),
        art("feb1", utc(2024, 2, 1, 0, 0)),
        art("feb29", utc(2024, 2, 29, 12)),
        art("jan1", utc(2024, 1, 1, 0, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"feb29", "jan31"}
    assert names(plan.prune) == {"feb1", "jan1"}


def test_tiers_combine_and_reasons_are_recorded():
    base = utc(2024, 6, 10, 12)
    arts = [art(f"a{i}", base - timedelta(hours=i)) for i in range(0, 48)]
    plan = plan_retention(arts, RetentionPolicy(hourly=3, daily=2, min_latest=0))
    # hourly keeps a0,a1,a2; daily keeps newest of 2024-06-10 (a0) and 2024-06-09 (a13, 23:00).
    assert names(plan.keep) == {"a0", "a1", "a2", "a13"}
    assert "hourly" in plan.reasons["a1"]
    assert "daily" in plan.reasons["a13"]


def test_zero_counts_with_no_floor_prune_everything_unprotected():
    arts = [art("a", utc(2024, 1, 1)), art("b", utc(2024, 1, 2))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(hourly=5, min_latest=3))
    assert plan.keep == () and plan.prune == ()
    assert plan.reclaimed_bytes == 0


# --- C2: pinned overrides and latest-N floor --------------------------------


def test_pinned_artifact_kept_even_with_zero_counts():
    arts = [
        art("old", utc(2020, 1, 1), pinned=True),
        art("new", utc(2024, 1, 1)),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert names(plan.keep) == {"old"}
    assert plan.reasons["old"] == (REASON_PINNED,)
    assert names(plan.prune) == {"new"}


def test_min_latest_floor_kept_when_all_counts_zero():
    arts = [art(f"a{i}", utc(2024, 1, i + 1)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == {"a4", "a3", "a2"}
    assert all(plan.reasons[n] == (REASON_MIN_LATEST,) for n in names(plan.keep))
    assert names(plan.prune) == {"a0", "a1"}


def test_min_latest_floor_larger_than_input_keeps_everything():
    arts = [art("a", utc(2024, 1, 1)), art("b", utc(2024, 1, 2))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=10))
    assert names(plan.keep) == {"a", "b"}
    assert plan.prune == ()


def test_default_policy_keeps_newest_artifact():
    arts = [art("a", utc(2024, 1, 1)), art("b", utc(2024, 1, 2))]
    plan = plan_retention(arts, RetentionPolicy())
    assert names(plan.keep) == {"b"}


def test_protected_artifacts_never_pruned_under_aggressive_policy():
    arts = [art(f"a{i}", utc(2024, 1, 1) + timedelta(hours=i), pinned=(i % 4 == 0))
            for i in range(20)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    pruned = names(plan.prune)
    assert not any(a.pinned for a in plan.prune)
    assert {"a19", "a18"}.isdisjoint(pruned)


# --- C3: byte reclamation and invariant --------------------------------------


def test_reclaimed_bytes_sums_only_pruned_artifacts():
    arts = [
        art("keep_new", utc(2024, 3, 3), size=1000),
        art("prune_a", utc(2024, 3, 2), size=250),
        art("prune_b", utc(2024, 3, 1), size=750),
        art("pinned", utc(2023, 1, 1), size=5000, pinned=True),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 1000
    assert plan.kept_bytes == 1000 + 5000
    assert plan.reclaimed_bytes + plan.kept_bytes == sum(a.size_bytes for a in arts)


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", utc(2024, 1, 1), size=42)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0
    assert plan.kept_bytes == 42


def test_no_protected_artifact_in_prune_set_across_policies():
    arts = [art(f"a{i}", utc(2024, 1, 1) + timedelta(days=i), pinned=(i == 2))
            for i in range(30)]
    policies = [
        RetentionPolicy(),
        RetentionPolicy(daily=5, weekly=2, monthly=1, min_latest=4),
        RetentionPolicy(hourly=100, daily=100, weekly=100, monthly=100, min_latest=0),
    ]
    for policy in policies:
        plan = plan_retention(arts, policy)
        assert "a2" in names(plan.keep)
        assert not any(a.pinned for a in plan.prune)
        assert names(plan.keep) | names(plan.prune) == names(arts)


def test_invariant_check_raises_when_protected_artifact_would_be_pruned():
    from repo_ready import retention_planner_d27o10c_102 as mod

    arts = [art("p", utc(2024, 1, 1), pinned=True), art("n", utc(2024, 1, 2))]
    bad = mod.RetentionPlan(keep=(arts[1],), prune=(arts[0],))
    with pytest.raises(RuntimeError):
        mod._assert_protected_kept({"p"}, bad)


# --- C4: timezone, validation and boundaries --------------------------------


def test_aware_non_utc_timestamp_is_normalised_for_bucketing():
    # 2024-05-01 23:30 at UTC-5 is 2024-05-02 04:30 UTC: same UTC day as 2024-05-02 01:00Z.
    est = timezone(timedelta(hours=-5))
    a = Artifact("est", datetime(2024, 5, 1, 23, 30, tzinfo=est))
    b = Artifact("utc", utc(2024, 5, 2, 1, 0))
    assert a.created_at.tzinfo == UTC
    assert a.created_at.hour == 4
    plan = plan_retention([a, b], RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"est"}  # newest on UTC day 2024-05-02


def test_naive_timestamp_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("naive", datetime(2024, 1, 1))


def test_hour_boundary_at_exact_top_of_hour():
    arts = [
        art("x", utc(2024, 5, 1, 10, 0, 0)),
        art("y", utc(2024, 5, 1, 9, 59, 59)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"x", "y"}
    plan1 = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert names(plan1.keep) == {"x"}


def test_day_boundary_at_midnight_utc():
    arts = [
        art("midnight", utc(2024, 5, 2, 0, 0, 0)),
        art("before", utc(2024, 5, 1, 23, 59, 59)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"midnight", "before"}


def test_month_boundary_year_rollover():
    arts = [
        art("dec", utc(2023, 12, 31, 23, 59)),
        art("jan", utc(2024, 1, 1, 0, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"dec", "jan"}


def test_iso_week_boundary_across_new_year():
    # 2024-12-30 is ISO week 1 of 2025; 2024-12-29 is week 52 of 2024.
    arts = [
        art("w1", utc(2024, 12, 30)),
        art("w52", utc(2024, 12, 29)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w1", "w52"}
    plan1 = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert names(plan1.keep) == {"w1"}


def test_duplicate_names_rejected():
    arts = [art("a", utc(2024, 1, 1)), art("a", utc(2024, 1, 2))]
    with pytest.raises(ValueError, match="unique"):
        plan_retention(arts, RetentionPolicy())


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact("a", utc(2024, 1, 1), size_bytes=-1)


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_policy_counts_rejected(field):
    with pytest.raises(ValueError):
        RetentionPolicy(**{field: -1})
