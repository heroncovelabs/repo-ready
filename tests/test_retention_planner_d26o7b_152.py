from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_152 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc
ZERO = RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_keep_latest=0)


def art(name, ts, size=100, pinned=False):
    return Artifact(name=name, created_at=ts, size_bytes=size, pinned=pinned)


def names(items):
    return {a.name for a in items}


# C1: classification into keep vs prune by hourly/daily/weekly/monthly counts


def test_daily_count_keeps_newest_per_day_only_for_requested_days():
    arts = [
        art("d1a", datetime(2024, 3, 1, 8, tzinfo=UTC)),
        art("d1b", datetime(2024, 3, 1, 20, tzinfo=UTC)),
        art("d2", datetime(2024, 3, 2, 12, tzinfo=UTC)),
        art("d3", datetime(2024, 3, 3, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"d2", "d3"}
    assert names(plan.prune) == {"d1a", "d1b"}


def test_hourly_count_keeps_newest_per_hour():
    base = datetime(2024, 3, 1, 10, tzinfo=UTC)
    arts = [
        art("h10a", base),
        art("h10b", base + timedelta(minutes=30)),
        art("h11", base + timedelta(hours=1)),
        art("h12", base + timedelta(hours=2)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=0, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"h11", "h12"}
    assert names(plan.prune) == {"h10a", "h10b"}


def test_weekly_count_keeps_newest_per_iso_week():
    arts = [
        art("w1", datetime(2024, 3, 4, 9, tzinfo=UTC)),  # ISO week 10 (Mon)
        art("w1b", datetime(2024, 3, 8, 9, tzinfo=UTC)),  # ISO week 10 (Fri)
        art("w2", datetime(2024, 3, 11, 9, tzinfo=UTC)),  # ISO week 11
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=1, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"w2"}
    assert names(plan.prune) == {"w1", "w1b"}


def test_monthly_count_keeps_newest_per_month():
    arts = [
        art("jan", datetime(2024, 1, 15, tzinfo=UTC)),
        art("feb1", datetime(2024, 2, 1, tzinfo=UTC)),
        art("feb2", datetime(2024, 2, 20, tzinfo=UTC)),
        art("mar", datetime(2024, 3, 5, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=2, min_keep_latest=0))
    assert names(plan.keep) == {"feb2", "mar"}
    assert names(plan.prune) == {"jan", "feb1"}


def test_gfs_rules_union_keep_sets():
    # One artifact is kept by the monthly rule even though the daily rule would drop it.
    arts = [
        art("old", datetime(2023, 12, 31, 23, tzinfo=UTC)),
        art("new1", datetime(2024, 1, 1, 1, tzinfo=UTC)),
        art("new2", datetime(2024, 1, 1, 2, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=2, min_keep_latest=0))
    assert names(plan.keep) == {"old", "new2"}
    assert names(plan.prune) == {"new1"}


# C2: pinned artifacts and latest-N safety floor survive zero counts


def test_zero_counts_with_latest_floor_keep_newest_n():
    arts = [art(f"a{i}", datetime(2024, 1, i + 1, tzinfo=UTC)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_keep_latest=2))
    assert names(plan.keep) == {"a3", "a4"}
    assert names(plan.prune) == {"a0", "a1", "a2"}


def test_zero_counts_and_zero_floor_prune_everything_unpinned():
    arts = [art("a", datetime(2024, 1, 1, tzinfo=UTC)), art("b", datetime(2024, 1, 2, tzinfo=UTC))]
    plan = plan_retention(arts, ZERO)
    assert plan.keep == ()
    assert names(plan.prune) == {"a", "b"}


def test_default_floor_keeps_latest_even_with_zero_counts():
    arts = [art("old", datetime(2020, 1, 1, tzinfo=UTC)), art("new", datetime(2024, 1, 1, tzinfo=UTC))]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0))
    assert names(plan.keep) == {"new"}
    assert names(plan.prune) == {"old"}


def test_pinned_artifact_kept_with_zero_counts_and_zero_floor():
    arts = [
        art("pinned", datetime(2020, 1, 1, tzinfo=UTC), pinned=True),
        art("plain", datetime(2024, 1, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, ZERO)
    assert names(plan.keep) == {"pinned"}
    assert names(plan.prune) == {"plain"}
    assert "pinned" in plan.protected


# C3: reclaimed bytes and no protected artifact is ever pruned


def test_reclaimed_bytes_equals_sum_of_pruned_sizes():
    arts = [
        art("a", datetime(2024, 1, 1, tzinfo=UTC), size=1000),
        art("b", datetime(2024, 1, 2, tzinfo=UTC), size=250),
        art("c", datetime(2024, 1, 3, tzinfo=UTC), size=7),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 1250
    assert plan.kept_bytes == 7
    assert plan.reclaimed_bytes + plan.kept_bytes == sum(a.size_bytes for a in arts)


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("only", datetime(2024, 1, 1, tzinfo=UTC), size=500, pinned=True)]
    plan = plan_retention(arts, ZERO)
    assert plan.reclaimed_bytes == 0
    assert plan.kept_bytes == 500


def test_pinned_bytes_are_not_reclaimed():
    arts = [
        art("pin", datetime(2020, 1, 1, tzinfo=UTC), size=900, pinned=True),
        art("drop", datetime(2021, 1, 1, tzinfo=UTC), size=40),
        art("newest", datetime(2024, 1, 1, tzinfo=UTC), size=5),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_keep_latest=1))
    assert plan.reclaimed_bytes == 40
    assert names(plan.prune) == {"drop"}


def test_no_pinned_or_protected_artifact_is_ever_pruned_under_random_inputs():
    import random

    rng = random.Random(152)
    base = datetime(2024, 1, 1, tzinfo=UTC)
    for _ in range(200):
        arts = [
            art(
                f"x{i}",
                base + timedelta(minutes=rng.randrange(0, 60 * 24 * 400)),
                size=rng.randrange(0, 10_000),
                pinned=rng.random() < 0.2,
            )
            for i in range(rng.randrange(0, 30))
        ]
        policy = RetentionPolicy(
            hourly=rng.randrange(0, 5),
            daily=rng.randrange(0, 5),
            weekly=rng.randrange(0, 5),
            monthly=rng.randrange(0, 5),
            min_keep_latest=rng.randrange(0, 4),
        )
        plan = plan_retention(arts, policy)
        assert all(not a.pinned for a in plan.prune)
        assert not (names(plan.prune) & plan.protected)
        assert names(plan.keep) | names(plan.prune) == names(arts)
        assert len(plan.keep) + len(plan.prune) == len(arts)


def test_verify_plan_rejects_pruned_pinned_artifact():
    pinned = art("pin", datetime(2024, 1, 1, tzinfo=UTC), pinned=True)
    bad = RetentionPlan(keep=(), prune=(pinned,), protected=frozenset())
    with pytest.raises(RuntimeError):
        verify_plan(bad)


def test_verify_plan_rejects_pruned_protected_name():
    a = art("floor", datetime(2024, 1, 1, tzinfo=UTC))
    bad = RetentionPlan(keep=(), prune=(a,), protected=frozenset({"floor"}))
    with pytest.raises(RuntimeError):
        verify_plan(bad)


def test_verify_plan_accepts_valid_plan():
    a = art("a", datetime(2024, 1, 1, tzinfo=UTC))
    verify_plan(RetentionPlan(keep=(a,), prune=(), protected=frozenset({"a"})))


# C4: timezone-aware UTC timestamps


def test_non_utc_offsets_are_normalised_before_bucketing():
    # 2024-03-01 00:30 at +02:00 is 2024-02-29 22:30 UTC: same UTC day as 22:45 UTC on Feb 29.
    plus2 = timezone(timedelta(hours=2))
    arts = [
        art("local", datetime(2024, 3, 1, 0, 30, tzinfo=plus2)),
        art("utc", datetime(2024, 2, 29, 22, 45, tzinfo=UTC)),
        art("later", datetime(2024, 3, 1, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_keep_latest=0))
    # Feb 29 UTC bucket keeps only its newest artifact ("utc"); Mar 1 keeps "later".
    assert names(plan.keep) == {"utc", "later"}
    assert names(plan.prune) == {"local"}


def test_naive_datetime_is_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact(name="naive", created_at=datetime(2024, 1, 1), size_bytes=1)


def test_order_uses_absolute_instant_not_wall_clock():
    # 09:00 at -05:00 is 14:00 UTC, later than 13:00 UTC even though 09 < 13 on the wall clock.
    minus5 = timezone(timedelta(hours=-5))
    arts = [
        art("earlier_utc", datetime(2024, 5, 1, 13, tzinfo=UTC)),
        art("later_local", datetime(2024, 5, 1, 9, tzinfo=minus5)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=0, min_keep_latest=1))
    assert names(plan.keep) == {"later_local"}


def test_invalid_policy_and_artifact_inputs_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)
    with pytest.raises(ValueError):
        Artifact(name="neg", created_at=datetime(2024, 1, 1, tzinfo=UTC), size_bytes=-5)
    with pytest.raises(ValueError):
        plan_retention(
            [art("dup", datetime(2024, 1, 1, tzinfo=UTC)), art("dup", datetime(2024, 1, 2, tzinfo=UTC))],
            ZERO,
        )


# C4: bucket boundaries


def test_hour_boundary_splits_buckets():
    arts = [
        art("h09:59", datetime(2024, 6, 1, 9, 59, 59, 999999, tzinfo=UTC)),
        art("h10:00", datetime(2024, 6, 1, 10, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, daily=0, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"h09:59", "h10:00"}


def test_day_boundary_at_utc_midnight():
    arts = [
        art("day1_late", datetime(2024, 6, 1, 23, 59, 59, tzinfo=UTC)),
        art("day2_midnight", datetime(2024, 6, 2, 0, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=2, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"day1_late", "day2_midnight"}
    plan_one = plan_retention(arts, RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_keep_latest=0))
    assert names(plan_one.keep) == {"day2_midnight"}


def test_iso_week_boundary_sunday_to_monday():
    # 2024-03-10 is a Sunday (ISO week 10); 2024-03-11 is Monday (ISO week 11).
    arts = [
        art("sun", datetime(2024, 3, 10, 23, 59, tzinfo=UTC)),
        art("mon", datetime(2024, 3, 11, 0, 1, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=2, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"sun", "mon"}


def test_iso_week_year_boundary_uses_iso_year():
    # 2024-12-30 belongs to ISO week 1 of 2025; 2024-12-29 to ISO week 52 of 2024.
    arts = [
        art("wk52", datetime(2024, 12, 29, 12, tzinfo=UTC)),
        art("wk1_2025", datetime(2024, 12, 30, 12, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=1, monthly=0, min_keep_latest=0))
    assert names(plan.keep) == {"wk1_2025"}


def test_month_boundary_end_of_month_and_new_year():
    arts = [
        art("dec31", datetime(2023, 12, 31, 23, 59, tzinfo=UTC)),
        art("jan1", datetime(2024, 1, 1, 0, 0, tzinfo=UTC)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=2, min_keep_latest=0))
    assert names(plan.keep) == {"dec31", "jan1"}
    plan_one = plan_retention(arts, RetentionPolicy(hourly=0, daily=0, weekly=0, monthly=1, min_keep_latest=0))
    assert names(plan_one.keep) == {"jan1"}


def test_empty_input_produces_empty_plan():
    plan = plan_retention([], RetentionPolicy())
    assert plan.keep == () and plan.prune == ()
    assert plan.reclaimed_bytes == 0
