import json
import unittest
from decimal import Decimal

from repo_ready.harness_eval_cost_per_accept_calculator import (
    AttemptRecord,
    calculate_cost_per_accept,
    render_cost_per_accept_markdown,
)


def attempt(**overrides: object) -> AttemptRecord:
    values: dict[str, object] = {
        "task_id": "task-1",
        "repo_visibility": "public repo",
        "attempt_number": 1,
        "status": "accepted",
        "execution_cost": "3",
        "verification_cost": "1",
    }
    values.update(overrides)
    return AttemptRecord(**values)


def sample_attempts() -> list[AttemptRecord]:
    return [
        attempt(task_id="pub-1", attempt_number=1, status="failed",
                execution_cost="2", verification_cost="0.5"),
        attempt(task_id="pub-1", attempt_number=2, status="accepted",
                execution_cost="3", verification_cost="1"),
        attempt(task_id="priv-1", repo_visibility="private repo", attempt_number=1,
                status="rejected", execution_cost="4", verification_cost="1"),
        attempt(task_id="priv-1", repo_visibility="private repo", attempt_number=2,
                status="rejected", execution_cost="4", verification_cost="1"),
        attempt(task_id="priv-2", repo_visibility="private repo", attempt_number=1,
                status="accepted", execution_cost="5", verification_cost="1.5"),
    ]


class TestAttemptRecord(unittest.TestCase):
    def test_normalizes_costs_to_decimal(self) -> None:
        record = attempt(execution_cost=3, verification_cost=Decimal("0.25"))
        self.assertEqual(record.execution_cost, Decimal("3"))
        self.assertEqual(record.verification_cost, Decimal("0.25"))
        self.assertEqual(record.total_cost, Decimal("3.25"))

    def test_verification_cost_defaults_to_zero(self) -> None:
        record = AttemptRecord("task-1", "public repo", 1, "accepted", "2")
        self.assertEqual(record.verification_cost, Decimal("0"))

    def test_rejects_float_and_bool_costs(self) -> None:
        with self.assertRaises(TypeError):
            attempt(execution_cost=1.5)
        with self.assertRaises(TypeError):
            attempt(verification_cost=True)

    def test_rejects_invalid_cost_values(self) -> None:
        for bad in ("-1", "abc", "NaN", "Infinity"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                attempt(execution_cost=bad)

    def test_rejects_unknown_visibility_and_status(self) -> None:
        with self.assertRaises(ValueError):
            attempt(repo_visibility="internal repo")
        with self.assertRaises(ValueError):
            attempt(status="pending")

    def test_rejects_empty_task_id(self) -> None:
        with self.assertRaises(ValueError):
            attempt(task_id="  ")

    def test_rejects_non_str_text_fields(self) -> None:
        for name in ("task_id", "repo_visibility", "status"):
            with self.subTest(name=name), self.assertRaises(TypeError):
                attempt(**{name: 1})

    def test_rejects_bad_attempt_number(self) -> None:
        with self.assertRaises(TypeError):
            attempt(attempt_number=True)
        with self.assertRaises(TypeError):
            attempt(attempt_number="1")
        with self.assertRaises(ValueError):
            attempt(attempt_number=0)


class TestCalculateCostPerAccept(unittest.TestCase):
    def test_overall_includes_retries_verification_and_failures(self) -> None:
        overall = calculate_cost_per_accept(sample_attempts()).overall
        self.assertEqual(overall.tasks, 3)
        self.assertEqual(overall.attempts, 5)
        self.assertEqual(overall.retries, 2)
        self.assertEqual(overall.accepted_outcomes, 2)
        self.assertEqual(overall.rejected_attempts, 2)
        self.assertEqual(overall.failed_attempts, 1)
        self.assertEqual(overall.acceptance_rate, Decimal("0.6667"))
        self.assertEqual(overall.execution_cost, Decimal("18.00"))
        self.assertEqual(overall.verification_cost, Decimal("5.00"))
        self.assertEqual(overall.total_cost, Decimal("23.00"))
        self.assertEqual(overall.accepted_attempt_cost, Decimal("10.50"))
        self.assertEqual(overall.wasted_cost, Decimal("12.50"))
        self.assertEqual(overall.cost_per_accepted_outcome, Decimal("11.50"))
        self.assertEqual(overall.overhead_multiplier, Decimal("2.1905"))

    def test_breakdown_by_visibility(self) -> None:
        report = calculate_cost_per_accept(sample_attempts())
        public = report.by_visibility["public repo"]
        self.assertEqual((public.tasks, public.attempts, public.retries), (1, 2, 1))
        self.assertEqual(public.acceptance_rate, Decimal("1.0000"))
        self.assertEqual(public.total_cost, Decimal("6.50"))
        self.assertEqual(public.wasted_cost, Decimal("2.50"))
        self.assertEqual(public.cost_per_accepted_outcome, Decimal("6.50"))
        self.assertEqual(public.overhead_multiplier, Decimal("1.6250"))
        private = report.by_visibility["private repo"]
        self.assertEqual((private.tasks, private.attempts, private.retries), (2, 3, 1))
        self.assertEqual(private.acceptance_rate, Decimal("0.5000"))
        self.assertEqual(private.total_cost, Decimal("16.50"))
        self.assertEqual(private.wasted_cost, Decimal("10.00"))
        self.assertEqual(private.cost_per_accepted_outcome, Decimal("16.50"))
        self.assertEqual(private.overhead_multiplier, Decimal("2.5385"))

    def test_empty_input_yields_none_ratios(self) -> None:
        report = calculate_cost_per_accept([])
        for breakdown in (report.overall, *report.by_visibility.values()):
            self.assertEqual(breakdown.attempts, 0)
            self.assertEqual(breakdown.total_cost, Decimal("0.00"))
            self.assertIsNone(breakdown.acceptance_rate)
            self.assertIsNone(breakdown.cost_per_accepted_outcome)
            self.assertIsNone(breakdown.overhead_multiplier)

    def test_no_accepted_outcomes_means_all_spend_is_wasted(self) -> None:
        report = calculate_cost_per_accept([attempt(status="failed")])
        self.assertEqual(report.overall.wasted_cost, Decimal("4.00"))
        self.assertIsNone(report.overall.cost_per_accepted_outcome)
        self.assertIsNone(report.overall.overhead_multiplier)
        self.assertEqual(report.overall.acceptance_rate, Decimal("0.0000"))

    def test_zero_cost_accept_has_no_overhead_multiplier(self) -> None:
        report = calculate_cost_per_accept(
            [attempt(execution_cost="0", verification_cost="0")]
        )
        self.assertEqual(report.overall.cost_per_accepted_outcome, Decimal("0.00"))
        self.assertIsNone(report.overall.overhead_multiplier)

    def test_rounds_half_up_to_cents(self) -> None:
        records = [
            attempt(task_id="a", execution_cost="0.005", verification_cost="0"),
            attempt(task_id="b", execution_cost="0", verification_cost="0"),
        ]
        overall = calculate_cost_per_accept(records).overall
        self.assertEqual(overall.total_cost, Decimal("0.01"))
        self.assertEqual(overall.cost_per_accepted_outcome, Decimal("0.00"))

    def test_attempt_order_does_not_change_result(self) -> None:
        forward = calculate_cost_per_accept(sample_attempts())
        backward = calculate_cost_per_accept(reversed(sample_attempts()))
        self.assertEqual(forward, backward)

    def test_rejects_non_record_items(self) -> None:
        with self.assertRaises(TypeError):
            calculate_cost_per_accept([{"task_id": "task-1"}])  # type: ignore[list-item]

    def test_rejects_duplicate_attempt_numbers(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cost_per_accept([attempt(status="failed"), attempt()])

    def test_rejects_multiple_accepted_attempts(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cost_per_accept([attempt(), attempt(attempt_number=2)])

    def test_rejects_attempts_after_acceptance(self) -> None:
        with self.assertRaises(ValueError):
            calculate_cost_per_accept([attempt(), attempt(attempt_number=2, status="failed")])

    def test_rejects_task_mixing_visibilities(self) -> None:
        records = [
            attempt(status="failed"),
            attempt(attempt_number=2, repo_visibility="private repo"),
        ]
        with self.assertRaises(ValueError):
            calculate_cost_per_accept(records)

    def test_to_dict_is_json_serializable(self) -> None:
        data = calculate_cost_per_accept(sample_attempts()).to_dict()
        payload = json.loads(json.dumps(data))
        self.assertEqual(payload["overall"]["cost_per_accepted_outcome"], "11.50")
        self.assertEqual(payload["by_visibility"]["private repo"]["retries"], 1)
        self.assertIsNone(
            calculate_cost_per_accept([]).to_dict()["overall"]["overhead_multiplier"]
        )


class TestRenderMarkdown(unittest.TestCase):
    def test_renders_table_with_signature(self) -> None:
        text = render_cost_per_accept_markdown(calculate_cost_per_accept(sample_attempts()))
        self.assertTrue(text.startswith("# Graded harness eval cost per accepted outcome\n"))
        self.assertIn("| Metric | Overall | Public repo | Private repo |", text)
        self.assertIn("| Cost per accepted outcome | 11.50 | 6.50 | 16.50 |", text)
        self.assertIn("| Acceptance rate | 66.67% | 100.00% | 50.00% |", text)
        self.assertIn("| Overhead multiplier | 2.1905x | 1.6250x | 2.5385x |", text)
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_renders_none_as_not_applicable(self) -> None:
        text = render_cost_per_accept_markdown(calculate_cost_per_accept([]))
        self.assertIn("| Cost per accepted outcome | n/a | n/a | n/a |", text)

    def test_rendering_is_deterministic(self) -> None:
        report = calculate_cost_per_accept(sample_attempts())
        self.assertEqual(
            render_cost_per_accept_markdown(report), render_cost_per_accept_markdown(report)
        )


if __name__ == "__main__":
    unittest.main()
