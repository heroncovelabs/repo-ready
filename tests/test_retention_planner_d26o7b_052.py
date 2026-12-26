from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7b_052 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def art(name, when, size=0):
    return Artifact(name=name, created_at=when, size_bytes=size)


def utc(*args):
    return datetime(*args, tzinfo=UTC)


# C1: classification into keep vs prune by granularity ----------------------

def test_hourly_keeps_newest_per_hour_bucket():
    arts = [
        art("a", utc(2024, 3, 1, 10, 5)),
        art("b", utc(2024, 3, 1, 10, 50)),  # same hour as a, newer -> kept
        art("c", utc(2024, 3, 1, 9, 30)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("b", "c")
    assert plan.prune == ("a",)


def test_daily_keeps_newest_per_day_bucket():
    arts = [
        art("d1", utc(2024, 3, 1, 8)),
        art("d1b", utc(2024, 3, 1, 20)),
        art("d2", utc(2024, 3, 2, 8)),
        art("d3", utc(2024, 3, 3, 8)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert plan.keep == ("d2", "d3")  # two newest days, one artifact each
    assert plan.prune == ("d1", "d1b")


def test_weekly_uses_iso_weeks():
    # 2024-03-03 (Sun) and 2024-03-04 (Mon) fall in different ISO weeks.
    arts = [
        art("sun", utc(2024, 3, 3, 12)),
        art("mon", utc(2024, 3, 4, 12)),
        art("prev_sun", utc(2024, 2, 25, 12)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert plan.keep == ("mon", "sun")
    assert plan.prune == ("prev_sun",)


def test_monthly_keeps_newest_per_month_bucket():
    arts = [
        art("jan_early", utc(2024, 1, 2)),
        art("jan_late", utc(2024, 1, 30)),
        art("feb", utc(2024, 2, 10)),
        art("mar", utc(2024, 3, 10)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("feb", "mar")
    assert plan.prune == ("jan_early", "jan_late")


def test_granularities_union():
    arts = [
        art("new", utc(2024, 3, 10, 12)),
        art("old_same_day", utc(2024, 3, 10, 1)),
        art("last_month", utc(2024, 2, 1, 1)),
    ]
    plan = plan_retention(
        arts, RetentionPolicy(hourly=1, daily=1, monthly=2, min_latest=0)
    )
    assert plan.keep == ("last_month", "new")
    assert plan.prune == ("old_same_day",)


def test_counts_are_configurable_per_granularity():
    arts = [art(f"h{i}", utc(2024, 3, 1, i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(hourly=3, min_latest=0))
    assert plan.keep == ("h2", "h3", "h4")
    assert plan.prune == ("h0", "h1")


def test_plan_is_independent_of_input_order():
    arts = [art(f"x{i}", utc(2024, 3, 1 + i, 3)) for i in range(4)]
    policy = RetentionPolicy(daily=2, min_latest=1)
    assert plan_retention(arts, policy) == plan_retention(list(reversed(arts)), policy)


def test_returns_retention_plan_with_reasons():
    arts = [art("a", utc(2024, 3, 1)), art("b", utc(2024, 2, 1))]
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert isinstance(plan, RetentionPlan)
    assert plan.reasons == {"a": ("monthly",)}


# C2: pinned overrides and latest-N floor with zero counts -------------------

def test_zero_counts_prune_everything_except_latest_floor():
    arts = [art(f"a{i}", utc(2024, 3, 1, i)) for i in range(4)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.keep == ("a3",)
    assert plan.prune == ("a0", "a1", "a2")
    assert plan.protected == ("a3",)


def test_latest_floor_of_n_survives_zero_counts():
    arts = [art(f"a{i}", utc(2024, 3, 1, i)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=3))
    assert plan.keep == ("a2", "a3", "a4")
    assert plan.prune == ("a0", "a1")


def test_latest_floor_zero_with_zero_counts_prunes_all():
    arts = [art("only", utc(2024, 3, 1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert plan.prune == ("only",)


def test_pinned_artifact_kept_even_with_zero_counts():
    arts = [art("old", utc(2020, 1, 1)), art("new", utc(2024, 3, 1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned={"old"})
    assert "old" in plan.keep
    assert "old" not in plan.prune
    assert "old" in plan.protected


def test_pinned_name_not_in_artifacts_is_ignored():
    arts = [art("a", utc(2024, 3, 1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned={"ghost"})
    assert plan.keep == ("a",)


def test_pin_overrides_bucket_with_no_other_reason():
    arts = [
        art("pinned_old", utc(2023, 1, 1)),
        art("mid", utc(2024, 1, 1)),
        art("new", utc(2024, 3, 1)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0), pinned={"pinned_old"})
    assert plan.keep == ("new", "pinned_old")
    assert plan.prune == ("mid",)


def test_verify_plan_rejects_pinned_marked_for_deletion():
    plan = RetentionPlan(
        keep=("a",),
        prune=("b",),
        protected=(),
        reclaimed_bytes=0,
        kept_bytes=0,
    )
    with pytest.raises(ValueError):
        verify_plan(plan, pinned={"b"})


def test_verify_plan_rejects_protected_marked_for_deletion():
    plan = RetentionPlan(
        keep=(),
        prune=("latest",),
        protected=("latest",),
        reclaimed_bytes=0,
        kept_bytes=0,
    )
    with pytest.raises(ValueError):
        verify_plan(plan)


# C3: byte reclamation and no-protected-deletion invariant ------------------

def test_reclaimed_bytes_sums_pruned_sizes():
    arts = [
        art("p0", utc(2024, 3, 1, 0), size=100),
        art("p1", utc(2024, 3, 1, 1), size=250),
        art("p2", utc(2024, 3, 1, 2), size=1000),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.prune == ("p0", "p1")
    assert plan.reclaimed_bytes == 350
    assert plan.kept_bytes == 1000


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", utc(2024, 3, 1), size=500)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 0
    assert plan.kept_bytes == 500


def test_pinned_bytes_are_not_reclaimed():
    arts = [
        art("pin", utc(2020, 1, 1), size=700),
        art("new", utc(2024, 3, 1), size=50),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), pinned={"pin"})
    assert plan.reclaimed_bytes == 0
    assert plan.kept_bytes == 750


def test_no_pinned_or_protected_artifact_is_ever_pruned():
    arts = [art(f"n{i}", utc(2024, 1, 1) + timedelta(hours=i), size=i) for i in range(30)]
    pins = {"n0", "n7", "n15"}
    policy = RetentionPolicy(hourly=2, daily=2, weekly=1, monthly=1, min_latest=2)
    plan = plan_retention(arts, policy, pinned=pins)
    assert not (pins & set(plan.prune))
    assert not (set(plan.protected) & set(plan.prune))
    assert {"n28", "n29"} <= set(plan.keep)
    assert plan.reclaimed_bytes == sum(a.size_bytes for a in arts if a.name in plan.prune)


def test_plan_partitions_all_artifacts():
    arts = [art(f"z{i}", utc(2024, 3, 1) + timedelta(days=i), size=1) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=3, min_latest=1))
    assert sorted(plan.keep + plan.prune) == sorted(a.name for a in arts)
    assert set(plan.keep).isdisjoint(plan.prune)


# C4: timezone-aware timestamps, bucket boundaries --------------------------

def test_non_utc_offset_normalized_to_utc_for_buckets():
    plus_two = timezone(timedelta(hours=2))
    # 2024-03-01 01:30 at +02:00 is 2024-02-29 23:30 UTC, a different UTC day
    # from the 08:00 UTC artifact even though its local date is 2024-03-01.
    arts = [
        art("utc_0800", utc(2024, 3, 1, 8, 0)),
        art("local_0130", datetime(2024, 3, 1, 1, 30, tzinfo=plus_two)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert plan.keep == ("local_0130", "utc_0800")
    assert plan.prune == ()


def test_aware_timestamps_compare_by_instant():
    plus_two = timezone(timedelta(hours=2))
    # Same instant (10:00 UTC) written in two offsets: one hourly bucket.
    arts = [
        art("offset", datetime(2024, 3, 1, 12, 0, tzinfo=plus_two)),
        art("utc", utc(2024, 3, 1, 10, 0)),
        art("older", utc(2024, 3, 1, 9, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert len(plan.keep) == 1
    assert set(plan.prune) | set(plan.keep) == {"offset", "utc", "older"}


def test_naive_datetime_rejected():
    with pytest.raises(ValueError):
        Artifact(name="naive", created_at=datetime(2024, 3, 1, 12))


def test_daily_boundary_at_utc_midnight():
    arts = [
        art("before_midnight", utc(2024, 3, 1, 23, 59, 59)),
        art("after_midnight", utc(2024, 3, 2, 0, 0, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    assert plan.keep == ("after_midnight", "before_midnight")


def test_hourly_boundary_on_the_hour():
    arts = [
        art("h10_59", utc(2024, 3, 1, 10, 59, 59)),
        art("h11_00", utc(2024, 3, 1, 11, 0, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("h10_59", "h11_00")


def test_month_boundary_end_of_february_leap_year():
    arts = [
        art("feb29", utc(2024, 2, 29, 12)),
        art("mar1", utc(2024, 3, 1, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("feb29", "mar1")
    plan_one = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert plan_one.keep == ("mar1",)


def test_year_boundary_for_weekly_iso_week():
    # 2025-01-01 belongs to ISO week 2025-W01; 2024-12-30 to 2025-W01 as well.
    arts = [
        art("dec30", utc(2024, 12, 30, 12)),
        art("jan1", utc(2025, 1, 1, 12)),
        art("dec23", utc(2024, 12, 23, 12)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert plan.keep == ("dec23", "jan1")
    assert plan.prune == ("dec30",)


def test_duplicate_names_rejected():
    arts = [art("dup", utc(2024, 3, 1)), art("dup", utc(2024, 3, 2))]
    with pytest.raises(ValueError):
        plan_retention(arts, RetentionPolicy())


def test_negative_policy_count_rejected():
    with pytest.raises(ValueError):
        RetentionPolicy(daily=-1)


def test_negative_size_rejected():
    with pytest.raises(ValueError):
        Artifact(name="neg", created_at=utc(2024, 3, 1), size_bytes=-1)
