from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d27o9a_004 import (
    Artifact,
    RetentionError,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
    verify_plan,
)

UTC = timezone.utc


def ts(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 0, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


# C1: GFS classification -------------------------------------------------------

def test_hourly_keeps_newest_per_recent_hour_bucket():
    arts = [
        art("a", ts(2024, 1, 1, 10, 5)),
        art("b", ts(2024, 1, 1, 10, 50)),  # newest in 10:xx bucket
        art("c", ts(2024, 1, 1, 9, 30)),
        art("d", ts(2024, 1, 1, 8, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("b", "c")
    assert plan.prune == ("a", "d")


def test_daily_keeps_newest_per_day():
    arts = [
        art("d1a", ts(2024, 3, 1, 1)),
        art("d1b", ts(2024, 3, 1, 23)),
        art("d2", ts(2024, 3, 2, 12)),
        art("d3", ts(2024, 3, 3, 12)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=2, min_latest=0))
    # three day buckets exist; only the two most recent are kept
    assert plan.keep == ("d2", "d3")
    assert plan.prune == ("d1a", "d1b")


def test_weekly_uses_iso_weeks():
    # 2024-01-01 (Mon) and 2024-01-07 (Sun) share ISO week 1; 2024-01-08 is week 2.
    arts = [
        art("w1-mon", ts(2024, 1, 1, 6)),
        art("w1-sun", ts(2024, 1, 7, 6)),
        art("w2", ts(2024, 1, 8, 6)),
    ]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert plan.keep == ("w2",)
    plan = plan_retention(arts, RetentionPolicy(weekly=2, min_latest=0))
    assert plan.keep == ("w1-sun", "w2")


def test_monthly_keeps_newest_per_month():
    arts = [
        art("jan", ts(2024, 1, 31, 23)),
        art("feb", ts(2024, 2, 1, 0)),
        art("mar", ts(2024, 3, 15, 0)),
    ]
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("feb", "mar")
    assert plan.prune == ("jan",)


def test_counts_union_across_kinds():
    base = ts(2024, 6, 15, 12)
    arts = [art(f"x{i}", base - timedelta(days=i)) for i in range(10)]
    plan = plan_retention(arts, RetentionPolicy(daily=2, monthly=1, min_latest=0))
    # daily keeps x0,x1; monthly keeps newest of June, which is x0
    assert plan.keep == ("x0", "x1")
    assert len(plan.prune) == 8


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], RetentionPolicy(daily=3))
    assert plan == RetentionPlan(keep=(), prune=(), reclaimed_bytes=0, protected=())


# Bucket boundaries -------------------------------------------------------------

def test_hour_boundary_split_at_exact_hour():
    arts = [art("prev", ts(2024, 5, 5, 9, 59, 59)), art("next", ts(2024, 5, 5, 10, 0, 0))]
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("next", "prev")
    plan = plan_retention(arts, RetentionPolicy(hourly=1, min_latest=0))
    assert plan.keep == ("next",)


def test_day_boundary_at_utc_midnight():
    arts = [art("before", ts(2024, 5, 5, 23, 59, 59)), art("after", ts(2024, 5, 6, 0, 0, 0))]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert plan.keep == ("after",)


def test_month_boundary_end_of_year():
    arts = [art("dec", ts(2023, 12, 31, 23, 59)), art("jan", ts(2024, 1, 1, 0, 0))]
    plan = plan_retention(arts, RetentionPolicy(monthly=1, min_latest=0))
    assert plan.keep == ("jan",)
    plan = plan_retention(arts, RetentionPolicy(monthly=2, min_latest=0))
    assert plan.keep == ("dec", "jan")


def test_iso_week_boundary_across_year_end():
    # 2025-01-01 is a Wednesday in ISO week 1 of 2025; 2024-12-29 (Sun) is week 52 of 2024.
    arts = [art("sun", ts(2024, 12, 29, 23)), art("wed", ts(2025, 1, 1, 0))]
    plan = plan_retention(arts, RetentionPolicy(weekly=1, min_latest=0))
    assert plan.keep == ("wed",)


# Timezone handling -------------------------------------------------------------

def test_non_utc_offset_is_bucketed_in_utc():
    plus2 = timezone(timedelta(hours=2))
    # 01:30 at +02:00 is 23:30 UTC on the previous day.
    local = datetime(2024, 7, 2, 1, 30, tzinfo=plus2)
    utc_noon = datetime(2024, 7, 1, 12, 0, tzinfo=UTC)
    arts = [art("local", local), art("noon", utc_noon)]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    # Both fall on 2024-07-01 in UTC; 23:30 UTC beats 12:00 UTC, so "local" wins.
    assert plan.keep == ("local",)
    assert plan.prune == ("noon",)
    plan = plan_retention(arts, RetentionPolicy(hourly=2, min_latest=0))
    assert plan.keep == ("local", "noon")


def test_naive_timestamp_rejected():
    with pytest.raises(RetentionError, match="naive"):
        Artifact(name="n", created_at=datetime(2024, 1, 1))


def test_utc_and_equivalent_offset_compare_as_same_instant():
    plus1 = timezone(timedelta(hours=1))
    a = art("a", datetime(2024, 1, 1, 12, 0, tzinfo=plus1))  # 11:00 UTC
    b = art("b", datetime(2024, 1, 1, 11, 30, tzinfo=UTC))  # later in UTC
    plan = plan_retention([a, b], RetentionPolicy(hourly=1, min_latest=0))
    assert plan.keep == ("b",)


# C2: pins and latest-N floor ---------------------------------------------------

def test_zero_counts_still_keep_latest_n_floor():
    arts = [art(f"v{i}", ts(2024, 1, i + 1)) for i in range(5)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=2))
    assert plan.keep == ("v3", "v4")
    assert plan.prune == ("v0", "v1", "v2")
    assert plan.protected == ("v3", "v4")


def test_default_floor_keeps_single_newest_with_zero_counts():
    arts = [art("old", ts(2024, 1, 1)), art("new", ts(2024, 1, 2))]
    plan = plan_retention(arts, RetentionPolicy())
    assert plan.keep == ("new",)


def test_floor_larger_than_input_keeps_everything():
    arts = [art("only", ts(2024, 1, 1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=10))
    assert plan.keep == ("only",)
    assert plan.prune == ()


def test_pinned_artifact_survives_zero_counts_and_floor_zero():
    arts = [art("pin", ts(2020, 1, 1), pinned=True), art("new", ts(2024, 1, 1))]
    plan = plan_retention(arts, RetentionPolicy(min_latest=0))
    assert "pin" in plan.keep
    assert plan.prune == ("new",)
    assert "pin" not in plan.prune


def test_pinned_override_beats_bucket_counts():
    arts = [
        art("p", ts(2024, 1, 1, 0), pinned=True),
        art("q", ts(2024, 1, 1, 5)),
        art("r", ts(2024, 1, 1, 9)),
    ]
    plan = plan_retention(arts, RetentionPolicy(daily=1, min_latest=0))
    assert plan.keep == ("p", "r")
    assert plan.prune == ("q",)


def test_pinned_artifact_is_never_in_prune_even_if_it_is_only_candidate():
    arts = [art("pin", ts(2000, 1, 1), size=500, pinned=True)]
    plan = plan_retention(arts, RetentionPolicy(), sizes=None)
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_verify_plan_rejects_pinned_in_prune():
    arts = [art("pin", ts(2024, 1, 1), pinned=True)]
    bad = RetentionPlan(keep=(), prune=("pin",), reclaimed_bytes=0)
    with pytest.raises(RetentionError, match="pinned"):
        verify_plan(bad, arts)


def test_verify_plan_rejects_protected_in_prune():
    arts = [art("a", ts(2024, 1, 1)), art("b", ts(2024, 1, 2))]
    bad = RetentionPlan(keep=("b",), prune=("a",), reclaimed_bytes=0, protected=("a",))
    with pytest.raises(RetentionError, match="protected"):
        verify_plan(bad, arts)


def test_verify_plan_accepts_valid_plan():
    arts = [art("a", ts(2024, 1, 1)), art("b", ts(2024, 1, 2))]
    good = RetentionPlan(keep=("b",), prune=("a",), reclaimed_bytes=0, protected=("b",))
    verify_plan(good, arts)


# C3: byte reclamation ----------------------------------------------------------

def test_reclaimed_bytes_sums_only_pruned_artifacts():
    arts = [
        art("old1", ts(2024, 1, 1), size=100),
        art("old2", ts(2024, 1, 2), size=250),
        art("keep", ts(2024, 1, 3), size=9999),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.prune == ("old1", "old2")
    assert plan.reclaimed_bytes == 350


def test_reclaimed_bytes_excludes_pinned_bytes():
    arts = [
        art("pinned-big", ts(2020, 1, 1), size=10_000, pinned=True),
        art("old", ts(2021, 1, 1), size=40),
        art("new", ts(2022, 1, 1), size=1),
    ]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1))
    assert plan.reclaimed_bytes == 40


def test_size_override_mapping_takes_precedence():
    arts = [art("old", ts(2024, 1, 1), size=10), art("new", ts(2024, 1, 2), size=1)]
    plan = plan_retention(arts, RetentionPolicy(min_latest=1), sizes={"old": 777})
    assert plan.reclaimed_bytes == 777


def test_reclaimed_bytes_zero_when_nothing_pruned():
    arts = [art("a", ts(2024, 1, 1), size=5)]
    assert plan_retention(arts, RetentionPolicy()).reclaimed_bytes == 0


def test_no_pinned_or_protected_artifact_is_ever_pruned_randomized():
    import random

    rng = random.Random(1234)
    base = ts(2024, 1, 1)
    for _ in range(200):
        n = rng.randint(0, 40)
        arts = [
            art(
                f"a{i}",
                base + timedelta(minutes=rng.randint(0, 60 * 24 * 400)),
                size=rng.randint(0, 1000),
                pinned=rng.random() < 0.2,
            )
            for i in range(n)
        ]
        policy = RetentionPolicy(
            hourly=rng.randint(0, 5),
            daily=rng.randint(0, 5),
            weekly=rng.randint(0, 5),
            monthly=rng.randint(0, 5),
            min_latest=rng.randint(0, 5),
        )
        plan = plan_retention(arts, policy)
        pinned = {a.name for a in arts if a.pinned}
        assert not pinned & set(plan.prune)
        assert not set(plan.protected) & set(plan.prune)
        assert set(plan.keep) | set(plan.prune) == {a.name for a in arts}
        assert plan.reclaimed_bytes == sum(a.size_bytes for a in arts if a.name in plan.prune)


# Validation --------------------------------------------------------------------

def test_duplicate_names_rejected():
    arts = [art("dup", ts(2024, 1, 1)), art("dup", ts(2024, 1, 2))]
    with pytest.raises(RetentionError, match="duplicate"):
        plan_retention(arts, RetentionPolicy())


def test_negative_policy_value_rejected():
    with pytest.raises(RetentionError):
        RetentionPolicy(daily=-1)


def test_negative_size_rejected():
    with pytest.raises(RetentionError):
        Artifact(name="x", created_at=ts(2024, 1, 1), size_bytes=-1)
