"""Tests for the GFS retention planner in repo_ready.retention_planner_d26o7c_128."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7c_128 import (
    Artifact,
    RetentionPlan,
    RetentionPolicy,
    plan_retention,
)

UTC = timezone.utc


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def art(name: str, when: datetime, size: int = 10, pinned: bool = False) -> Artifact:
    return Artifact(name=name, created_at=when, size_bytes=size, pinned=pinned)


def names(items) -> set[str]:
    return {a.name for a in items}


# --- Artifact / RetentionPolicy validation -------------------------------


def test_artifact_rejects_naive_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        Artifact("a", datetime(2026, 1, 1), 1)


def test_artifact_rejects_empty_name():
    with pytest.raises(ValueError, match="non-empty"):
        Artifact("", utc(2026, 1, 1), 1)


def test_artifact_rejects_negative_size():
    with pytest.raises(ValueError, match="non-negative"):
        Artifact("a", utc(2026, 1, 1), -1)


def test_artifact_rejects_non_int_size():
    with pytest.raises(TypeError):
        Artifact("a", utc(2026, 1, 1), 1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        Artifact("a", utc(2026, 1, 1), True)  # type: ignore[arg-type]


def test_policy_defaults():
    policy = RetentionPolicy()
    assert (policy.hourly, policy.daily, policy.weekly, policy.monthly, policy.min_latest) == (0, 0, 0, 0, 1)


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_policy_rejects_negative(field):
    with pytest.raises(ValueError, match="non-negative"):
        RetentionPolicy(**{field: -1})


@pytest.mark.parametrize("field", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_policy_rejects_non_int(field):
    with pytest.raises(TypeError):
        RetentionPolicy(**{field: 1.0})


def test_plan_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        plan_retention([art("a", utc(2026, 1, 1)), art("a", utc(2026, 1, 2))], RetentionPolicy())


# --- Basic classification and empty input --------------------------------


def test_empty_input_gives_empty_plan():
    plan = plan_retention([], RetentionPolicy(hourly=5, daily=5))
    assert plan == RetentionPlan(keep=(), prune=())
    assert plan.reclaimed_bytes == 0


def test_zero_counts_keep_only_latest_floor():
    items = [art(f"a{i}", utc(2026, 1, i + 1), size=i + 1) for i in range(5)]
    plan = plan_retention(items, RetentionPolicy())
    assert names(plan.keep) == {"a4"}
    assert names(plan.prune) == {"a0", "a1", "a2", "a3"}


def test_keep_and_prune_are_disjoint_and_cover_input():
    items = [art(f"a{i}", utc(2026, 1, 1) + timedelta(hours=i * 7)) for i in range(40)]
    plan = plan_retention(items, RetentionPolicy(hourly=2, daily=3, weekly=2, monthly=1))
    assert names(plan.keep).isdisjoint(names(plan.prune))
    assert names(plan.keep) | names(plan.prune) == names(items)


def test_output_sorted_oldest_first():
    items = [art("c", utc(2026, 1, 3)), art("a", utc(2026, 1, 1)), art("b", utc(2026, 1, 2))]
    plan = plan_retention(items, RetentionPolicy(min_latest=3))
    assert [a.name for a in plan.keep] == ["a", "b", "c"]


def test_input_not_mutated_and_result_is_deterministic():
    items = [art("x", utc(2026, 2, 1)), art("y", utc(2026, 1, 1))]
    snapshot = list(items)
    first = plan_retention(items, RetentionPolicy(daily=1))
    second = plan_retention(list(reversed(items)), RetentionPolicy(daily=1))
    assert items == snapshot
    assert first == second


def test_accepts_tuple_input():
    plan = plan_retention((art("a", utc(2026, 1, 1)),), RetentionPolicy())
    assert names(plan.keep) == {"a"}


# --- GFS bucket behaviour and boundaries --------------------------------


def test_hourly_keeps_newest_per_hour():
    items = [
        art("h10a", utc(2026, 3, 1, 10, 5)),
        art("h10b", utc(2026, 3, 1, 10, 50)),  # newest in 10:xx bucket
        art("h09", utc(2026, 3, 1, 9, 30)),
        art("h08", utc(2026, 3, 1, 8, 0)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"h10b", "h09"}
    assert names(plan.prune) == {"h10a", "h08"}


def test_hour_boundary_last_second_vs_next_hour():
    items = [
        art("early", utc(2026, 3, 1, 10, 59, 59)),
        art("late", utc(2026, 3, 1, 11, 0, 0)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=2, min_latest=0))
    assert names(plan.keep) == {"early", "late"}


def test_daily_boundary_midnight_utc():
    items = [
        art("day1_end", utc(2026, 3, 1, 23, 59, 59)),
        art("day2_start", utc(2026, 3, 2, 0, 0, 0)),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"day1_end", "day2_start"}
    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"day2_start"}


def test_weekly_uses_iso_weeks_starting_monday():
    # 2026-03-01 is a Sunday (ISO week 9); 2026-03-02 is Monday (ISO week 10).
    items = [
        art("sun", utc(2026, 3, 1, 12)),
        art("mon", utc(2026, 3, 2, 0, 0)),
        art("mon_late", utc(2026, 3, 2, 18)),
    ]
    plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"sun", "mon_late"}


def test_weekly_year_boundary_uses_iso_year():
    # 2027-01-01 (Friday) belongs to ISO week 2026-W53; 2027-01-04 is 2027-W01.
    items = [
        art("w53", utc(2027, 1, 1, 12)),
        art("w53_later", utc(2027, 1, 3, 12)),
        art("w1", utc(2027, 1, 4, 12)),
    ]
    plan = plan_retention(items, RetentionPolicy(weekly=2, min_latest=0))
    assert names(plan.keep) == {"w53_later", "w1"}


def test_monthly_boundary_and_year_rollover():
    items = [
        art("dec", utc(2026, 12, 31, 23, 59)),
        art("jan", utc(2027, 1, 1, 0, 0)),
        art("jan_late", utc(2027, 1, 31, 23)),
    ]
    plan = plan_retention(items, RetentionPolicy(monthly=2, min_latest=0))
    assert names(plan.keep) == {"dec", "jan_late"}


def test_counts_limit_number_of_buckets_not_artifacts():
    # Many artifacts on the same day count as one daily bucket.
    items = [art(f"d{i}", utc(2026, 5, 1, i)) for i in range(10)]
    items.append(art("old", utc(2026, 4, 1, 0)))
    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"d9"}


def test_combined_gfs_rules_union_of_keeps():
    # Hourly keeps the newest per hour; monthly keeps the old January artifact.
    items = [
        art("jan", utc(2026, 1, 15, 12)),
        art("feb", utc(2026, 2, 10, 12)),
        art("mar1", utc(2026, 3, 1, 1)),
        art("mar2", utc(2026, 3, 1, 2)),
    ]
    plan = plan_retention(items, RetentionPolicy(hourly=1, monthly=3, min_latest=0))
    assert names(plan.keep) == {"mar2", "feb", "jan"}


# --- Timezone handling ---------------------------------------------------


def test_non_utc_offsets_are_bucketed_in_utc():
    plus2 = timezone(timedelta(hours=2))
    # 2026-03-02 01:00 at +02:00 is 2026-03-01 23:00 UTC, so "b" is UTC day 1 Mar.
    items = [
        art("a", utc(2026, 2, 28, 12)),
        Artifact("b", datetime(2026, 3, 2, 1, 0, tzinfo=plus2), 10),
    ]
    plan = plan_retention(items, RetentionPolicy(daily=2, min_latest=0))
    assert names(plan.keep) == {"a", "b"}
    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"b"}


def test_ordering_uses_instants_across_offsets():
    minus5 = timezone(timedelta(hours=-5))
    # 2026-03-01 20:00 at -05:00 is 2026-03-02 01:00 UTC, newer than 12:00 UTC.
    later = Artifact("later_local", datetime(2026, 3, 1, 20, 0, tzinfo=minus5), 1)
    earlier = art("earlier_utc", utc(2026, 3, 2, 12))
    plan = plan_retention([later, earlier], RetentionPolicy(min_latest=1))
    assert names(plan.keep) == {"earlier_utc"}


# --- Pinned overrides and safety floor ----------------------------------


def test_pinned_always_kept_with_zero_counts():
    items = [
        art("old_pin", utc(2025, 1, 1), pinned=True),
        art("old", utc(2025, 1, 2)),
        art("new", utc(2026, 1, 1)),
    ]
    plan = plan_retention(items, RetentionPolicy(min_latest=0))
    assert names(plan.keep) == {"old_pin"}
    assert names(plan.prune) == {"old", "new"}


def test_pinned_never_in_prune_even_when_gfs_would_drop_it():
    items = [art(f"p{i}", utc(2026, 1, i + 1), pinned=(i == 0)) for i in range(6)]
    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=1))
    assert "p0" in names(plan.keep)
    assert names(plan.prune).isdisjoint({"p0"})


def test_min_latest_floor_applies_with_zero_counts():
    items = [art(f"a{i}", utc(2026, 1, i + 1)) for i in range(5)]
    plan = plan_retention(items, RetentionPolicy(min_latest=3))
    assert names(plan.keep) == {"a2", "a3", "a4"}


def test_min_latest_larger_than_input_keeps_everything():
    items = [art("a", utc(2026, 1, 1)), art("b", utc(2026, 1, 2))]
    plan = plan_retention(items, RetentionPolicy(min_latest=10))
    assert names(plan.keep) == {"a", "b"}
    assert plan.prune == ()


def test_min_latest_zero_allows_full_prune():
    items = [art("a", utc(2026, 1, 1))]
    plan = plan_retention(items, RetentionPolicy(min_latest=0))
    assert plan.keep == ()
    assert names(plan.prune) == {"a"}


def test_pinned_and_floor_combine_with_gfs():
    items = [art("pin", utc(2020, 1, 1), pinned=True), art("n1", utc(2026, 6, 1)), art("n2", utc(2026, 6, 2))]
    plan = plan_retention(items, RetentionPolicy(daily=1, min_latest=0))
    assert names(plan.keep) == {"pin", "n2"}
    assert names(plan.prune) == {"n1"}


# --- Byte reclamation ----------------------------------------------------


def test_reclaimed_bytes_sums_pruned_sizes_only():
    items = [
        art("a", utc(2026, 1, 1), size=100),
        art("b", utc(2026, 1, 2), size=250),
        art("c", utc(2026, 1, 3), size=1000, pinned=True),
        art("d", utc(2026, 1, 4), size=5000),
    ]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"a", "b"}
    assert plan.reclaimed_bytes == 350


def test_reclaimed_bytes_zero_when_nothing_pruned():
    items = [art("a", utc(2026, 1, 1), size=42)]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_reclaimed_bytes_with_zero_sized_artifacts():
    items = [art("a", utc(2026, 1, 1), size=0), art("b", utc(2026, 1, 2), size=0)]
    plan = plan_retention(items, RetentionPolicy(min_latest=1))
    assert names(plan.prune) == {"a"}
    assert plan.reclaimed_bytes == 0


# --- Safety invariant ----------------------------------------------------


def test_no_pinned_or_floor_artifact_ever_pruned():
    items = [
        art(f"x{i}", utc(2025, 1, 1) + timedelta(days=i * 3), size=i, pinned=(i % 4 == 0))
        for i in range(60)
    ]
    policy = RetentionPolicy(hourly=0, daily=1, weekly=0, monthly=0, min_latest=2)
    plan = plan_retention(items, policy)
    pinned_names = {a.name for a in items if a.pinned}
    newest_two = {a.name for a in sorted(items, key=lambda a: a.created_at)[-2:]}
    assert pinned_names <= names(plan.keep)
    assert newest_two <= names(plan.keep)
    assert names(plan.prune).isdisjoint(pinned_names | newest_two)
