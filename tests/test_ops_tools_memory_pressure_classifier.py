"""Deterministic unit tests for the memory pressure classifier.

The Ormas team
"""

from __future__ import annotations

import math

import pytest

from repo_ready.ops_tools_memory_pressure_classifier import (
    DEFAULT_POLICY,
    NOMINAL,
    OOM_RISK,
    TIERS,
    WARNING,
    MemoryPolicy,
    MemorySample,
    SeriesVerdict,
    classify_sample,
    classify_samples,
)

MIB = 1024 * 1024


def sample(name: str, used_mib: float, limit_mib: float = 100.0) -> MemorySample:
    return MemorySample(name, used_mib * MIB, limit_mib * MIB)


# --- policy ---------------------------------------------------------------


def test_default_policy_thresholds() -> None:
    assert DEFAULT_POLICY.warning_ratio == 0.75
    assert DEFAULT_POLICY.oom_risk_ratio == 0.9
    assert DEFAULT_POLICY.to_dict() == {"warning_ratio": 0.75, "oom_risk_ratio": 0.9}


def test_policy_accepts_custom_thresholds() -> None:
    policy = MemoryPolicy(warning_ratio=0.5, oom_risk_ratio=0.6)
    assert policy.warning_ratio == 0.5
    assert policy.oom_risk_ratio == 0.6


@pytest.mark.parametrize(
    ("warning", "oom"),
    [(0.9, 0.9), (0.95, 0.9), (0.0, 0.9), (-0.1, 0.5), (0.5, 1.5), (0.5, 0.0)],
)
def test_policy_rejects_invalid_ratios(warning: float, oom: float) -> None:
    with pytest.raises(ValueError):
        MemoryPolicy(warning_ratio=warning, oom_risk_ratio=oom)


@pytest.mark.parametrize("field", ["warning_ratio", "oom_risk_ratio"])
def test_policy_rejects_non_numeric_ratios(field: str) -> None:
    kwargs = {"warning_ratio": 0.5, "oom_risk_ratio": 0.9}
    kwargs[field] = "0.5"
    with pytest.raises(TypeError):
        MemoryPolicy(**kwargs)


@pytest.mark.parametrize("field", ["warning_ratio", "oom_risk_ratio"])
def test_policy_rejects_bool_and_non_finite_ratios(field: str) -> None:
    kwargs = {"warning_ratio": 0.5, "oom_risk_ratio": 0.9}
    kwargs[field] = True
    with pytest.raises(TypeError):
        MemoryPolicy(**kwargs)
    kwargs[field] = math.inf
    with pytest.raises(ValueError):
        MemoryPolicy(**kwargs)


# --- sample validation ----------------------------------------------------


def test_sample_usage_ratio() -> None:
    assert sample("public repo", 25, 100).usage_ratio == pytest.approx(0.25)


@pytest.mark.parametrize("name", ["", "   ", None, 7])
def test_sample_rejects_bad_name(name: object) -> None:
    with pytest.raises(ValueError):
        MemorySample(name, 1.0, 2.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("used", [-1.0, -0.001])
def test_sample_rejects_negative_usage(used: float) -> None:
    with pytest.raises(ValueError):
        MemorySample("private repo", used, 100.0)


@pytest.mark.parametrize("limit", [0.0, -5.0])
def test_sample_rejects_non_positive_limit(limit: float) -> None:
    with pytest.raises(ValueError):
        MemorySample("private repo", 1.0, limit)


@pytest.mark.parametrize("value", ["1", None, True])
def test_sample_rejects_non_numeric_values(value: object) -> None:
    with pytest.raises(TypeError):
        MemorySample("Graded", value, 100.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        MemorySample("Graded", 1.0, value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_sample_rejects_non_finite_values(value: float) -> None:
    with pytest.raises(ValueError):
        MemorySample("Graded", value, 100.0)
    with pytest.raises(ValueError):
        MemorySample("Graded", 1.0, value)


def test_sample_accepts_zero_usage() -> None:
    assert sample("public repo", 0).usage_ratio == 0.0


def test_sample_to_dict_is_deterministic() -> None:
    assert sample("public repo", 50, 100).to_dict() == {
        "name": "public repo",
        "used_bytes": 50 * MIB,
        "limit_bytes": 100 * MIB,
        "usage_ratio": 0.5,
    }


# --- single sample classification ----------------------------------------


@pytest.mark.parametrize(
    ("used_mib", "expected"),
    [
        (0.0, NOMINAL),
        (10.0, NOMINAL),
        (74.9, NOMINAL),
        (75.0, WARNING),
        (80.0, WARNING),
        (89.9, WARNING),
        (90.0, OOM_RISK),
        (99.0, OOM_RISK),
        (100.0, OOM_RISK),
        (150.0, OOM_RISK),
    ],
)
def test_classify_sample_tiers(used_mib: float, expected: str) -> None:
    verdict = classify_sample(sample("public repo", used_mib))
    assert verdict.tier == expected
    assert verdict.name == "public repo"
    assert verdict.usage_ratio == pytest.approx(used_mib / 100.0)


def test_classify_sample_reasons_mention_thresholds() -> None:
    nominal = classify_sample(sample("public repo", 10))
    warning = classify_sample(sample("private repo", 80))
    risk = classify_sample(sample("Graded", 95))
    assert "below the warning ratio" in nominal.reasons[0]
    assert "warning ratio" in warning.reasons[0]
    assert "OOM-risk ratio" in risk.reasons[0]
    assert len(nominal.reasons) == len(warning.reasons) == len(risk.reasons) == 1


def test_classify_sample_at_risk_flag() -> None:
    assert classify_sample(sample("Graded", 95)).at_risk is True
    assert classify_sample(sample("Graded", 80)).at_risk is False
    assert classify_sample(sample("Graded", 10)).at_risk is False


def test_classify_sample_honours_custom_policy() -> None:
    policy = MemoryPolicy(warning_ratio=0.5, oom_risk_ratio=0.6)
    assert classify_sample(sample("public repo", 40), policy=policy).tier == NOMINAL
    assert classify_sample(sample("public repo", 55), policy=policy).tier == WARNING
    assert classify_sample(sample("public repo", 60), policy=policy).tier == OOM_RISK


def test_classify_sample_is_pure() -> None:
    item = sample("public repo", 80)
    first = classify_sample(item)
    second = classify_sample(item)
    assert first == second
    assert item.used_bytes == 80 * MIB


def test_classify_sample_rejects_wrong_types() -> None:
    with pytest.raises(TypeError):
        classify_sample("public repo")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        classify_sample(sample("public repo", 10), policy="strict")  # type: ignore[arg-type]


def test_sample_verdict_to_dict() -> None:
    payload = classify_sample(sample("private repo", 80)).to_dict()
    assert payload["name"] == "private repo"
    assert payload["tier"] == WARNING
    assert payload["usage_ratio"] == pytest.approx(0.8)
    assert isinstance(payload["reasons"], list)


# --- series classification ------------------------------------------------


def test_classify_samples_empty_series_is_nominal() -> None:
    verdict = classify_samples([])
    assert isinstance(verdict, SeriesVerdict)
    assert verdict.tier == NOMINAL
    assert verdict.samples == ()
    assert verdict.reasons == ("no samples reported",)
    assert verdict.at_risk is False
    assert verdict.counts == {NOMINAL: 0, WARNING: 0, OOM_RISK: 0}


def test_classify_samples_all_nominal() -> None:
    verdict = classify_samples([sample("a", 10), sample("b", 20)])
    assert verdict.tier == NOMINAL
    assert verdict.reasons == ()
    assert verdict.counts == {NOMINAL: 2, WARNING: 0, OOM_RISK: 0}


def test_classify_samples_worst_tier_wins() -> None:
    verdict = classify_samples([sample("a", 10), sample("b", 80), sample("c", 95)])
    assert verdict.tier == OOM_RISK
    assert verdict.at_risk is True
    assert verdict.counts == {NOMINAL: 1, WARNING: 1, OOM_RISK: 1}


def test_classify_samples_warning_only() -> None:
    verdict = classify_samples([sample("a", 10), sample("b", 80)])
    assert verdict.tier == WARNING
    assert verdict.at_risk is False
    assert verdict.reasons == (
        "b: usage ratio 0.8000 reached the warning ratio 0.75",
    )


def test_classify_samples_sorted_by_name() -> None:
    verdict = classify_samples([sample("zeta", 10), sample("alpha", 95), sample("mid", 80)])
    assert [item.name for item in verdict.samples] == ["alpha", "mid", "zeta"]
    assert [item.tier for item in verdict.samples] == [OOM_RISK, WARNING, NOMINAL]


def test_classify_samples_order_independent() -> None:
    items = [sample("a", 10), sample("b", 80), sample("c", 95)]
    assert classify_samples(items) == classify_samples(list(reversed(items)))


def test_classify_samples_accepts_generator() -> None:
    verdict = classify_samples(sample(name, 10) for name in ("a", "b"))
    assert [item.name for item in verdict.samples] == ["a", "b"]


def test_classify_samples_rejects_duplicate_names() -> None:
    with pytest.raises(ValueError):
        classify_samples([sample("a", 10), sample("a", 20)])


def test_classify_samples_rejects_non_samples() -> None:
    with pytest.raises(TypeError):
        classify_samples([sample("a", 10), "b"])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        classify_samples("public repo")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        classify_samples(42)  # type: ignore[arg-type]


def test_classify_samples_rejects_bad_policy() -> None:
    with pytest.raises(TypeError):
        classify_samples([sample("a", 10)], policy=None)  # type: ignore[arg-type]


def test_classify_samples_honours_custom_policy() -> None:
    policy = MemoryPolicy(warning_ratio=0.5, oom_risk_ratio=0.6)
    verdict = classify_samples([sample("a", 55)], policy=policy)
    assert verdict.tier == WARNING
    assert verdict.policy == policy


def test_series_verdict_to_dict() -> None:
    payload = classify_samples([sample("public repo", 95)]).to_dict()
    assert payload["tier"] == OOM_RISK
    assert payload["policy"] == {"warning_ratio": 0.75, "oom_risk_ratio": 0.9}
    assert payload["counts"] == {NOMINAL: 0, WARNING: 0, OOM_RISK: 1}
    assert payload["samples"][0]["name"] == "public repo"
    assert payload["reasons"] == [
        "public repo: usage ratio 0.9500 reached the OOM-risk ratio 0.9"
    ]


def test_tiers_constant_is_ordered() -> None:
    assert TIERS == (NOMINAL, WARNING, OOM_RISK)
