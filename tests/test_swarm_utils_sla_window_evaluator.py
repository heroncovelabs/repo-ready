"""Deterministic unit tests for the SLA window evaluator."""

from __future__ import annotations

import pytest

from repo_ready.swarm_utils_sla_window_evaluator import (
    BATCH,
    DEFAULT_TARGETS,
    GRADED,
    INTERACTIVE,
    PRIVATE_REPO,
    PUBLIC_REPO,
    JobSample,
    SlaWindowError,
    evaluate_sla_windows,
)


def sample(
    job_id: str,
    queue: str = INTERACTIVE,
    turnaround_s: float = 1.0,
    scope: str = PUBLIC_REPO,
) -> JobSample:
    return JobSample(job_id, queue, turnaround_s, scope)


class TestJobSample:
    def test_accepts_valid_sample(self) -> None:
        job = sample("job-1", BATCH, 12, PRIVATE_REPO)
        assert job.job_id == "job-1"
        assert job.queue == BATCH
        assert job.turnaround_s == 12.0
        assert isinstance(job.turnaround_s, float)
        assert job.scope == PRIVATE_REPO

    def test_default_scope_is_public_repo(self) -> None:
        assert JobSample("job-1", INTERACTIVE, 0.5).scope == PUBLIC_REPO

    def test_graded_scope_allowed(self) -> None:
        assert sample("job-1", scope=GRADED).scope == GRADED

    @pytest.mark.parametrize("job_id", ["", "   ", None, 7])
    def test_rejects_bad_job_id(self, job_id: object) -> None:
        with pytest.raises(SlaWindowError):
            JobSample(job_id, INTERACTIVE, 1.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("queue", ["", "Batch", "streaming", None])
    def test_rejects_unknown_queue(self, queue: object) -> None:
        with pytest.raises(SlaWindowError):
            JobSample("job-1", queue, 1.0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("scope", ["", "public", "graded", None])
    def test_rejects_unknown_scope(self, scope: object) -> None:
        with pytest.raises(SlaWindowError):
            JobSample("job-1", INTERACTIVE, 1.0, scope)  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [-0.001, float("nan"), float("inf"), True, "1.0", None])
    def test_rejects_bad_turnaround(self, value: object) -> None:
        with pytest.raises(SlaWindowError):
            JobSample("job-1", INTERACTIVE, value)  # type: ignore[arg-type]

    def test_zero_turnaround_allowed(self) -> None:
        assert sample("job-1", turnaround_s=0).turnaround_s == 0.0


class TestEvaluateCleanPass:
    def test_all_jobs_within_targets(self) -> None:
        report = evaluate_sla_windows(
            [
                sample("job-1", INTERACTIVE, 0.5),
                sample("job-2", BATCH, 100.0, PRIVATE_REPO),
            ]
        )
        assert report.passed is True
        assert report.breach_count == 0
        assert report.breaches == ()
        assert report.job_count == 2

    def test_job_exactly_on_target_passes(self) -> None:
        report = evaluate_sla_windows(
            [sample("job-1", INTERACTIVE, DEFAULT_TARGETS[INTERACTIVE])]
        )
        assert report.passed is True
        assert report.breaches == ()

    def test_empty_input_passes(self) -> None:
        report = evaluate_sla_windows([])
        assert report.passed is True
        assert report.job_count == 0
        assert report.summaries == ()
        assert report.breaches == ()

    def test_custom_targets(self) -> None:
        report = evaluate_sla_windows(
            [sample("job-1", BATCH, 30.0)],
            targets={BATCH: 60.0},
        )
        assert report.passed is True
        assert report.targets == ((BATCH, 60.0),)


class TestEvaluateBreaches:
    def test_interactive_breach_detected(self) -> None:
        report = evaluate_sla_windows([sample("job-1", INTERACTIVE, 5.0)])
        assert report.passed is False
        assert report.breach_count == 1
        breach = report.breaches[0]
        assert breach.job_id == "job-1"
        assert breach.queue == INTERACTIVE
        assert breach.target_s == DEFAULT_TARGETS[INTERACTIVE]
        assert breach.overrun_s == pytest.approx(3.0)

    def test_batch_breach_detected(self) -> None:
        report = evaluate_sla_windows([sample("job-1", BATCH, 900.0, PRIVATE_REPO)])
        assert report.passed is False
        assert report.breaches[0].scope == PRIVATE_REPO

    def test_breaches_sorted_worst_overrun_first(self) -> None:
        report = evaluate_sla_windows(
            [
                sample("job-a", INTERACTIVE, 3.0),
                sample("job-b", BATCH, 5000.0),
                sample("job-c", INTERACTIVE, 10.0),
            ]
        )
        assert [breach.job_id for breach in report.breaches] == ["job-b", "job-c", "job-a"]

    def test_breach_order_independent_of_input_order(self) -> None:
        jobs = [
            sample("job-a", INTERACTIVE, 3.0),
            sample("job-b", BATCH, 5000.0),
            sample("job-c", INTERACTIVE, 10.0),
        ]
        forward = evaluate_sla_windows(jobs)
        backward = evaluate_sla_windows(list(reversed(jobs)))
        assert forward == backward

    def test_breach_describe_and_to_dict(self) -> None:
        report = evaluate_sla_windows([sample("job-1", INTERACTIVE, 4.0, GRADED)])
        breach = report.breaches[0]
        text = breach.describe()
        assert "job-1" in text
        assert "interactive" in text
        assert GRADED in text
        payload = breach.to_dict()
        assert payload["job_id"] == "job-1"
        assert payload["overrun_s"] == pytest.approx(2.0)


class TestSummaries:
    def test_summary_statistics(self) -> None:
        report = evaluate_sla_windows(
            [
                sample("job-1", INTERACTIVE, 1.0),
                sample("job-2", INTERACTIVE, 2.0),
                sample("job-3", INTERACTIVE, 6.0),
            ]
        )
        summary = report.summary_for(INTERACTIVE)
        assert summary is not None
        assert summary.job_count == 3
        assert summary.breach_count == 1
        assert summary.worst_s == 6.0
        assert summary.mean_s == pytest.approx(3.0)
        assert summary.within_target_ratio == pytest.approx(2 / 3)
        assert summary.passed is False

    def test_summaries_ordered_batch_then_interactive(self) -> None:
        report = evaluate_sla_windows(
            [sample("job-1", INTERACTIVE, 1.0), sample("job-2", BATCH, 1.0)]
        )
        assert [summary.queue for summary in report.summaries] == [BATCH, INTERACTIVE]

    def test_missing_queue_summary_is_none(self) -> None:
        report = evaluate_sla_windows([sample("job-1", INTERACTIVE, 1.0)])
        assert report.summary_for(BATCH) is None

    def test_summary_to_dict(self) -> None:
        report = evaluate_sla_windows([sample("job-1", BATCH, 10.0)])
        payload = report.summary_for(BATCH).to_dict()  # type: ignore[union-attr]
        assert payload["queue"] == BATCH
        assert payload["passed"] is True
        assert payload["within_target_ratio"] == 1.0


class TestReportRendering:
    def test_to_dict_round_trip_shape(self) -> None:
        report = evaluate_sla_windows(
            [sample("job-1", INTERACTIVE, 5.0, PRIVATE_REPO), sample("job-2", BATCH, 1.0)]
        )
        payload = report.to_dict()
        assert payload["passed"] is False
        assert payload["job_count"] == 2
        assert payload["breach_count"] == 1
        assert payload["targets"] == dict(DEFAULT_TARGETS)
        assert len(payload["summaries"]) == 2
        assert len(payload["breaches"]) == 1

    def test_render_text_is_deterministic_and_signed(self) -> None:
        jobs = [sample("job-1", INTERACTIVE, 5.0), sample("job-2", BATCH, 1.0)]
        first = evaluate_sla_windows(jobs).render_text()
        second = evaluate_sla_windows(list(reversed(jobs))).render_text()
        assert first == second
        assert "verdict: fail" in first
        assert "The Ormas team" in first
        assert "public repo" in first or "private repo" in first or GRADED in first

    def test_render_text_pass_verdict(self) -> None:
        text = evaluate_sla_windows([sample("job-1", INTERACTIVE, 0.1)]).render_text()
        assert "verdict: pass" in text


class TestInvalidInputs:
    def test_rejects_non_sample_items(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows([{"job_id": "job-1"}])  # type: ignore[list-item]

    def test_rejects_string_input(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows("job-1")  # type: ignore[arg-type]

    def test_rejects_duplicate_job_ids(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows([sample("job-1"), sample("job-1", BATCH, 1.0)])

    def test_rejects_unknown_target_queue(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows([sample("job-1")], targets={"streaming": 1.0})

    def test_rejects_missing_target_for_used_queue(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows([sample("job-1", BATCH, 1.0)], targets={INTERACTIVE: 1.0})

    @pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf"), True, "5"])
    def test_rejects_bad_target_values(self, value: object) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows(
                [sample("job-1")], targets={INTERACTIVE: value}  # type: ignore[dict-item]
            )

    def test_rejects_non_mapping_targets(self) -> None:
        with pytest.raises(SlaWindowError):
            evaluate_sla_windows([sample("job-1")], targets=[(INTERACTIVE, 1.0)])  # type: ignore[arg-type]

    def test_zero_target_breaches_any_positive_job(self) -> None:
        report = evaluate_sla_windows([sample("job-1", turnaround_s=0.5)], targets={INTERACTIVE: 0.0})
        assert report.passed is False
        assert report.breaches[0].overrun_s == pytest.approx(0.5)
