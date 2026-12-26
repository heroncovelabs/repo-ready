from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from repo_ready.retention_planner_d26o7a_028 import Artifact, plan_retention

UTC = timezone.utc


def _at(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def _names(artifacts) -> list[str]:
    return [a.name for a in artifacts]


def test_empty_input_yields_empty_plan():
    plan = plan_retention([], daily=3)
    assert plan.keep == ()
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_daily_keeps_newest_per_utc_day():
    arts = [
        Artifact("a", _at(2026, 3, 1, 9), 10),
        Artifact("b", _at(2026, 3, 1, 18), 20),
        Artifact("c", _at(2026, 3, 2, 8), 30),
        Artifact("d", _at(2026, 3, 3, 8), 40),
    ]
    plan = plan_retention(arts, daily=2)
    assert _names(plan.keep) == ["d", "c"]
    assert _names(plan.prune) == ["b", "a"]
    assert plan.reclaimed_bytes == 30


def test_hourly_buckets_are_hour_precise():
    arts = [
        Artifact("h10a", _at(2026, 1, 1, 10, 5)),
        Artifact("h10b", _at(2026, 1, 1, 10, 50)),
        Artifact("h11", _at(2026, 1, 1, 11, 0)),
    ]
    plan = plan_retention(arts, hourly=2)
    assert _names(plan.keep) == ["h11", "h10b"]
    assert _names(plan.prune) == ["h10a"]


def test_bucket_boundary_midnight_utc_splits_days():
    arts = [
        Artifact("end-of-day", _at(2026, 5, 9, 23, 59, 59)),
        Artifact("start-of-day", _at(2026, 5, 10, 0, 0, 0)),
    ]
    plan = plan_retention(arts, daily=1)
    assert _names(plan.keep) == ["start-of-day"]
    assert _names(plan.prune) == ["end-of-day"]
    plan = plan_retention(arts, daily=2)
    assert _names(plan.keep) == ["start-of-day", "end-of-day"]


def test_month_boundary_and_year_boundary():
    arts = [
        Artifact("dec31", _at(2025, 12, 31, 12)),
        Artifact("jan1", _at(2026, 1, 1, 0)),
        Artifact("jan31", _at(2026, 1, 31, 23)),
    ]
    plan = plan_retention(arts, monthly=2)
    assert _names(plan.keep) == ["jan31", "dec31"]
    assert _names(plan.prune) == ["jan1"]


def test_weekly_uses_iso_weeks_across_year_end():
    # 2025-12-29 (Mon) and 2026-01-01 (Thu) share ISO week 2026-W01.
    arts = [
        Artifact("mon-w01", _at(2025, 12, 29, 6)),
        Artifact("thu-w01", _at(2026, 1, 1, 6)),
        Artifact("sun-w52", _at(2025, 12, 28, 6)),
    ]
    plan = plan_retention(arts, weekly=2)
    assert _names(plan.keep) == ["thu-w01", "sun-w52"]
    assert _names(plan.prune) == ["mon-w01"]


def test_granularities_are_unioned():
    arts = [
        Artifact("new", _at(2026, 6, 10, 12), 1),
        Artifact("same-day-old", _at(2026, 6, 10, 1), 2),
        Artifact("last-month", _at(2026, 5, 20, 12), 4),
        Artifact("ancient", _at(2025, 1, 1, 0), 8),
    ]
    plan = plan_retention(arts, daily=1, monthly=2)
    assert _names(plan.keep) == ["new", "last-month"]
    assert _names(plan.prune) == ["same-day-old", "ancient"]
    assert plan.reclaimed_bytes == 10


def test_timezone_aware_non_utc_offsets_are_normalised_to_utc():
    plus_nine = timezone(timedelta(hours=9))
    # 2026-03-02 01:00 at UTC+9 is 2026-03-01 16:00 UTC, the same UTC day as
    # 2026-03-01 20:00 UTC, so daily=1 must keep only the later instant.
    arts = [
        Artifact("tokyo", datetime(2026, 3, 2, 1, 0, tzinfo=plus_nine)),
        Artifact("utc-evening", _at(2026, 3, 1, 20)),
    ]
    plan = plan_retention(arts, daily=1)
    assert _names(plan.keep) == ["utc-evening"]
    assert _names(plan.prune) == ["tokyo"]


def test_naive_timestamp_is_rejected():
    arts = [Artifact("naive", datetime(2026, 1, 1, 0, 0))]
    with pytest.raises(ValueError, match="naive"):
        plan_retention(arts, daily=1)


def test_pinned_artifacts_survive_zero_retention():
    arts = [
        Artifact("old-pinned", _at(2020, 1, 1), 100, pinned=True),
        Artifact("old", _at(2020, 1, 2), 50),
    ]
    plan = plan_retention(arts)
    assert _names(plan.keep) == ["old-pinned"]
    assert _names(plan.prune) == ["old"]
    assert plan.reclaimed_bytes == 50


def test_min_latest_floor_survives_zero_retention():
    arts = [
        Artifact("a", _at(2026, 1, 1), 1),
        Artifact("b", _at(2026, 1, 2), 2),
        Artifact("c", _at(2026, 1, 3), 4),
    ]
    plan = plan_retention(arts, min_latest=2)
    assert _names(plan.keep) == ["c", "b"]
    assert _names(plan.prune) == ["a"]
    assert plan.reclaimed_bytes == 1


def test_min_latest_larger_than_input_keeps_everything():
    arts = [Artifact("only", _at(2026, 1, 1), 9)]
    plan = plan_retention(arts, min_latest=5)
    assert _names(plan.keep) == ["only"]
    assert plan.prune == ()
    assert plan.reclaimed_bytes == 0


def test_pinned_is_kept_even_when_outside_all_buckets():
    arts = [
        Artifact("pinned-old", _at(2019, 7, 4), 1000, pinned=True),
        Artifact("new", _at(2026, 1, 1), 1),
    ]
    plan = plan_retention(arts, daily=1, min_latest=0)
    assert "pinned-old" in _names(plan.keep)
    assert plan.reclaimed_bytes == 0


def test_no_pinned_artifact_is_ever_pruned():
    arts = [
        Artifact(f"p{i}", _at(2026, 1, 1 + i), 1, pinned=(i % 2 == 0))
        for i in range(10)
    ]
    plan = plan_retention(arts, daily=1, weekly=1, monthly=1, min_latest=1)
    pruned = set(_names(plan.prune))
    for artifact in arts:
        if artifact.pinned:
            assert artifact.name not in pruned
    assert set(_names(plan.keep)) | pruned == {a.name for a in arts}
    assert set(_names(plan.keep)) & pruned == set()


def test_reclaimed_bytes_sums_only_pruned_sizes():
    arts = [
        Artifact("a", _at(2026, 1, 1), 100),
        Artifact("b", _at(2026, 1, 2), 200, pinned=True),
        Artifact("c", _at(2026, 1, 3), 400),
        Artifact("d", _at(2026, 1, 4), 800),
    ]
    plan = plan_retention(arts, min_latest=1)
    assert _names(plan.keep) == ["d", "b"]
    assert plan.reclaimed_bytes == 500


def test_zero_size_artifacts_reclaim_nothing():
    arts = [Artifact("a", _at(2026, 1, 1)), Artifact("b", _at(2026, 1, 2))]
    plan = plan_retention(arts)
    assert plan.reclaimed_bytes == 0
    assert len(plan.prune) == 2


def test_plan_is_deterministic_for_equal_timestamps():
    t = _at(2026, 4, 4, 4)
    arts = [Artifact("y", t, 1), Artifact("x", t, 1)]
    first = plan_retention(arts, daily=1)
    second = plan_retention(list(reversed(arts)), daily=1)
    assert first == second
    assert _names(first.keep) == ["y"]


@pytest.mark.parametrize("label", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_negative_counts_rejected(label):
    with pytest.raises(ValueError, match=label):
        plan_retention([], **{label: -1})


@pytest.mark.parametrize("label", ["hourly", "daily", "weekly", "monthly", "min_latest"])
def test_non_int_counts_rejected(label):
    with pytest.raises(TypeError, match=label):
        plan_retention([], **{label: 1.5})
    with pytest.raises(TypeError, match=label):
        plan_retention([], **{label: True})


def test_negative_size_rejected():
    with pytest.raises(ValueError, match="negative size"):
        plan_retention([Artifact("bad", _at(2026, 1, 1), -1)])


def test_duplicate_names_rejected():
    arts = [Artifact("dup", _at(2026, 1, 1)), Artifact("dup", _at(2026, 1, 2))]
    with pytest.raises(ValueError, match="duplicate"):
        plan_retention(arts)
