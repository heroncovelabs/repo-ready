"""Tests for the GFS retention planner."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d24a6_234 import (
    Artifact,
    RetentionPlan,
    RetentionPlanError,
    RetentionPolicy,
    RetentionSafetyError,
    plan_retention,
    verify_retention_plan,
)

UTC = timezone.utc


def _at(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


def _art(name: str, when: datetime, size: int = 1, pinned: bool = False) -> Artifact:
    return Artifact(name, when, size, pinned)


def _names(artifacts: tuple[Artifact, ...]) -> list[str]:
    return [a.name for a in artifacts]


def _policy(**counts: int) -> RetentionPolicy:
    counts.setdefault("keep_latest", 0)
    return RetentionPolicy(**counts)


def test_hourly_boundary_keeps_newest_per_bucket() -> None:
    artifacts = [
        _art("a", _at(2026, 3, 1, 9, 59, 59)),
        _art("b", _at(2026, 3, 1, 10, 0, 0)),
        _art("c", _at(2026, 3, 1, 10, 59, 59)),
    ]
    plan = plan_retention(artifacts, _policy(hourly=2))
    assert _names(plan.keep) == ["c", "a"]
    assert _names(plan.prune) == ["b"]


def test_daily_boundary_and_gaps_do_not_use_up_counts() -> None:
    artifacts = [
        _art("old", _at(2026, 1, 1, 12)),
        _art("before", _at(2026, 3, 1, 23, 59, 59)),
        _art("midnight", _at(2026, 3, 2, 0, 0)),
    ]
    plan = plan_retention(artifacts, _policy(daily=3))
    assert _names(plan.keep) == ["midnight", "before", "old"]
    assert plan.prune == ()


def test_weekly_uses_iso_weeks_across_year_end() -> None:
    artifacts = [
        _art("sun", _at(2025, 12, 28)),  # 2025-W52
        _art("mon", _at(2025, 12, 29)),  # 2026-W01
        _art("thu", _at(2026, 1, 1)),  # 2026-W01
    ]
    plan = plan_retention(artifacts, _policy(weekly=2))
    assert _names(plan.keep) == ["thu", "sun"]
    assert _names(plan.prune) == ["mon"]


def test_monthly_boundary_and_limit() -> None:
    artifacts = [
        _art("jan", _at(2026, 1, 31, 23, 59)),
        _art("feb1", _at(2026, 2, 1)),
        _art("feb2", _at(2026, 2, 28)),
        _art("mar", _at(2026, 3, 1)),
    ]
    plan = plan_retention(artifacts, _policy(monthly=2))
    assert _names(plan.keep) == ["mar", "feb2"]
    assert _names(plan.prune) == ["feb1", "jan"]


def test_offsets_are_bucketed_in_utc() -> None:
    plus_two = timezone(timedelta(hours=2))
    artifacts = [
        # 2026-03-01 23:30 UTC, although the local date is 2 March.
        _art("offset", datetime(2026, 3, 2, 1, 30, tzinfo=plus_two)),
        _art("utc", _at(2026, 3, 1, 8)),
    ]
    plan = plan_retention(artifacts, _policy(daily=2))
    assert _names(plan.keep) == ["offset"]
    assert _names(plan.prune) == ["utc"]


def test_reasons_are_combined_in_order() -> None:
    plan = plan_retention(
        [_art("a", _at(2026, 3, 1), pinned=True)],
        RetentionPolicy(hourly=1, daily=1, weekly=1, monthly=1),
    )
    assert plan.reasons == (
        ("a", ("pinned", "latest", "hourly", "daily", "weekly", "monthly")),
    )


def test_pins_and_floor_survive_zero_counts_and_bytes_are_reclaimed() -> None:
    artifacts = [
        _art("pin", _at(2026, 1, 1), 1000, pinned=True),
        _art("p1", _at(2026, 1, 2), 10),
        _art("p2", _at(2026, 1, 3), 20),
        _art("n2", _at(2026, 1, 4), 300),
        _art("n1", _at(2026, 1, 5), 400),
    ]
    plan = plan_retention(artifacts, RetentionPolicy(keep_latest=2))
    assert _names(plan.keep) == ["n1", "n2", "pin"]
    assert _names(plan.prune) == ["p2", "p1"]
    assert plan.reclaimed_bytes == 30
    assert plan.reasons == (
        ("n1", ("latest",)),
        ("n2", ("latest",)),
        ("pin", ("pinned",)),
    )


def test_default_floor_keeps_one_and_explicit_zero_prunes_all() -> None:
    artifacts = [_art("a", _at(2026, 1, 1), 5), _art("b", _at(2026, 1, 2), 7)]
    assert _names(plan_retention(artifacts, RetentionPolicy()).keep) == ["b"]
    plan = plan_retention(artifacts, _policy())
    assert plan.keep == ()
    assert plan.reclaimed_bytes == 12


def test_floor_larger_than_input_and_empty_input() -> None:
    plan = plan_retention([_art("a", _at(2026, 1, 1))], RetentionPolicy(keep_latest=9))
    assert _names(plan.keep) == ["a"]
    empty = plan_retention([], RetentionPolicy())
    assert (empty.keep, empty.prune, empty.reclaimed_bytes) == ((), (), 0)


def test_ties_break_by_name_regardless_of_input_order() -> None:
    a = _art("a", _at(2026, 1, 1))
    b = _art("b", _at(2026, 1, 1))
    first = plan_retention([a, b], RetentionPolicy())
    assert first == plan_retention(iter([b, a]), RetentionPolicy())
    assert _names(first.keep) == ["a"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": ""},
        {"created_at": datetime(2026, 1, 1)},
        {"created_at": "2026-01-01"},
        {"size_bytes": -1},
        {"size_bytes": True},
        {"pinned": "yes"},
    ],
)
def test_invalid_artifact(kwargs: dict[str, object]) -> None:
    values = {"name": "a", "created_at": _at(2026, 1, 1), "size_bytes": 0}
    with pytest.raises(RetentionPlanError):
        Artifact(**{**values, **kwargs})


@pytest.mark.parametrize(
    "field", ["hourly", "daily", "weekly", "monthly", "keep_latest"]
)
@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_policy(field: str, value: object) -> None:
    with pytest.raises(RetentionPlanError):
        RetentionPolicy(**{field: value})


def test_invalid_plan_inputs() -> None:
    a = _art("a", _at(2026, 1, 1))
    with pytest.raises(RetentionPlanError, match="duplicate"):
        plan_retention([a, a], RetentionPolicy())
    with pytest.raises(RetentionPlanError):
        plan_retention(["a"], RetentionPolicy())
    with pytest.raises(RetentionPlanError):
        plan_retention([a], None)


def _unsafe(policy: RetentionPolicy, artifact: Artifact) -> RetentionPlan:
    return RetentionPlan(policy, (), (artifact,), (), artifact.size_bytes)


@pytest.mark.parametrize(
    ("policy", "pinned"),
    [(_policy(), True), (RetentionPolicy(), False), (_policy(daily=1), False)],
)
def test_verify_rejects_pruned_protected_artifact(
    policy: RetentionPolicy, pinned: bool
) -> None:
    artifact = _art("a", _at(2026, 1, 1), 3, pinned)
    with pytest.raises(RetentionSafetyError, match="protected"):
        verify_retention_plan(_unsafe(policy, artifact))


def test_verify_rejects_bad_accounting_and_overlap() -> None:
    plan = plan_retention(
        [_art("a", _at(2026, 1, 1), 3), _art("b", _at(2026, 1, 2), 4)],
        RetentionPolicy(),
    )
    verify_retention_plan(plan)
    with pytest.raises(RetentionSafetyError, match="reclaimed_bytes"):
        verify_retention_plan(replace(plan, reclaimed_bytes=4))
    with pytest.raises(RetentionSafetyError, match="duplicate"):
        verify_retention_plan(replace(plan, keep=plan.keep + plan.prune))
