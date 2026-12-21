import json
import unittest

from repo_ready.harness_eval_harness_promotion_gate import (
    ACCEPTANCE_REGRESSED,
    COST_PER_ACCEPT_NOT_LOWER,
    NO_CANDIDATE_ACCEPTS,
    REASONS,
    SIGNATURE,
    EvalRun,
    HarnessSummary,
    evaluate_promotion,
    render_markdown,
    summarize,
)


def _runs(*specs: tuple[str, bool, float]) -> list[EvalRun]:
    return [EvalRun(task_id, accepted, cost) for task_id, accepted, cost in specs]


BASELINE = _runs(
    ("public-repo-1", True, 4.0),
    ("public-repo-2", False, 2.0),
    ("private-repo-1", True, 4.0),
    ("private-repo-2", False, 2.0),
)


class TestEvalRun(unittest.TestCase):
    def test_valid_run(self) -> None:
        run = EvalRun("public-repo-1", True, 0)
        self.assertEqual(run.cost, 0)

    def test_rejects_blank_task_id(self) -> None:
        for task_id in ("", "   ", None, 7):
            with self.subTest(task_id=task_id), self.assertRaises(ValueError):
                EvalRun(task_id, True, 1.0)  # type: ignore[arg-type]

    def test_rejects_non_bool_accepted(self) -> None:
        for accepted in (1, 0, "yes", None):
            with self.subTest(accepted=accepted), self.assertRaises(TypeError):
                EvalRun("t", accepted, 1.0)  # type: ignore[arg-type]

    def test_rejects_non_numeric_cost(self) -> None:
        for cost in (True, "1.0", None):
            with self.subTest(cost=cost), self.assertRaises(TypeError):
                EvalRun("t", True, cost)  # type: ignore[arg-type]

    def test_rejects_negative_or_non_finite_cost(self) -> None:
        for cost in (-0.01, float("nan"), float("inf"), float("-inf")):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                EvalRun("t", True, cost)


class TestSummarize(unittest.TestCase):
    def test_aggregates(self) -> None:
        summary = summarize(BASELINE)
        self.assertEqual(summary, HarnessSummary(runs=4, accepts=2, total_cost=12.0))
        self.assertEqual(summary.acceptance_rate, 0.5)
        self.assertEqual(summary.cost_per_accept, 6.0)

    def test_cost_per_accept_none_without_accepts(self) -> None:
        summary = summarize(_runs(("t", False, 3.0)))
        self.assertIsNone(summary.cost_per_accept)
        self.assertEqual(summary.acceptance_rate, 0.0)

    def test_order_independent(self) -> None:
        runs = _runs(("a", True, 0.1), ("b", True, 0.2), ("c", False, 0.3))
        self.assertEqual(summarize(runs), summarize(list(reversed(runs))))

    def test_rejects_empty(self) -> None:
        with self.assertRaises(ValueError):
            summarize([])

    def test_rejects_non_sequence(self) -> None:
        with self.assertRaises(TypeError):
            summarize(iter(BASELINE))  # type: ignore[arg-type]

    def test_rejects_non_run_entries(self) -> None:
        with self.assertRaises(TypeError):
            summarize([{"task_id": "t", "accepted": True, "cost": 1.0}])  # type: ignore[list-item]

    def test_rejects_duplicate_task_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize(_runs(("t", True, 1.0), ("t", False, 1.0)))


class TestEvaluatePromotion(unittest.TestCase):
    def test_promotes_same_rate_lower_cost(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 3.0),
            ("public-repo-2", False, 2.0),
            ("private-repo-1", True, 3.0),
            ("private-repo-2", False, 2.0),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertTrue(decision.promote)
        self.assertEqual(decision.reasons, ())

    def test_promotes_higher_rate_lower_cost(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 4.0),
            ("public-repo-2", True, 4.0),
            ("private-repo-1", True, 4.0),
            ("private-repo-2", False, 2.0),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertTrue(decision.promote)
        self.assertAlmostEqual(decision.candidate.cost_per_accept, 14.0 / 3)

    def test_holds_on_equal_cost_per_accept(self) -> None:
        decision = evaluate_promotion(BASELINE, list(BASELINE))
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reasons, (COST_PER_ACCEPT_NOT_LOWER,))

    def test_holds_on_higher_cost_per_accept(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 5.0),
            ("public-repo-2", False, 2.0),
            ("private-repo-1", True, 4.0),
            ("private-repo-2", False, 2.0),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertEqual(decision.reasons, (COST_PER_ACCEPT_NOT_LOWER,))

    def test_holds_on_acceptance_regression_even_if_cheaper(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 0.5),
            ("public-repo-2", False, 0.5),
            ("private-repo-1", False, 0.5),
            ("private-repo-2", False, 0.5),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertFalse(decision.promote)
        self.assertEqual(decision.reasons, (ACCEPTANCE_REGRESSED,))

    def test_holds_on_regression_and_higher_cost(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 9.0),
            ("public-repo-2", False, 2.0),
            ("private-repo-1", False, 2.0),
            ("private-repo-2", False, 2.0),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertEqual(decision.reasons, (ACCEPTANCE_REGRESSED, COST_PER_ACCEPT_NOT_LOWER))

    def test_holds_when_candidate_accepts_nothing(self) -> None:
        candidate = _runs(
            ("public-repo-1", False, 0.0),
            ("public-repo-2", False, 0.0),
            ("private-repo-1", False, 0.0),
            ("private-repo-2", False, 0.0),
        )
        decision = evaluate_promotion(BASELINE, candidate)
        self.assertEqual(decision.reasons, REASONS)

    def test_holds_when_neither_side_accepts(self) -> None:
        runs = _runs(("t", False, 1.0))
        decision = evaluate_promotion(runs, _runs(("t", False, 0.5)))
        self.assertEqual(decision.reasons, (NO_CANDIDATE_ACCEPTS, COST_PER_ACCEPT_NOT_LOWER))

    def test_promotes_over_baseline_without_accepts(self) -> None:
        decision = evaluate_promotion(_runs(("t", False, 1.0)), _runs(("t", True, 50.0)))
        self.assertTrue(decision.promote)

    def test_zero_cost_candidate_beats_paid_baseline(self) -> None:
        decision = evaluate_promotion(_runs(("t", True, 1.0)), _runs(("t", True, 0.0)))
        self.assertTrue(decision.promote)

    def test_zero_cost_on_both_sides_is_not_lower(self) -> None:
        decision = evaluate_promotion(_runs(("t", True, 0.0)), _runs(("t", True, 0.0)))
        self.assertEqual(decision.reasons, (COST_PER_ACCEPT_NOT_LOWER,))

    def test_rejects_unpaired_task_sets(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 1.0),
            ("public-repo-2", True, 1.0),
            ("private-repo-1", True, 1.0),
            ("private-repo-3", True, 1.0),
        )
        with self.assertRaisesRegex(ValueError, "private-repo-2.*private-repo-3"):
            evaluate_promotion(BASELINE, candidate)

    def test_rejects_subset_candidate(self) -> None:
        with self.assertRaisesRegex(ValueError, "not paired"):
            evaluate_promotion(BASELINE, BASELINE[:3])

    def test_rejects_invalid_sides(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_promotion([], BASELINE)
        with self.assertRaises(TypeError):
            evaluate_promotion(BASELINE, None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "candidate has duplicate"):
            evaluate_promotion(BASELINE, BASELINE + BASELINE[:1])

    def test_deterministic_regardless_of_order(self) -> None:
        candidate = _runs(
            ("public-repo-1", True, 0.1),
            ("public-repo-2", True, 0.2),
            ("private-repo-1", True, 0.3),
            ("private-repo-2", False, 0.7),
        )
        first = evaluate_promotion(BASELINE, candidate)
        second = evaluate_promotion(list(reversed(BASELINE)), list(reversed(candidate)))
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_to_dict_is_json_serialisable(self) -> None:
        decision = evaluate_promotion(BASELINE, list(BASELINE))
        payload = json.loads(json.dumps(decision.to_dict()))
        self.assertEqual(
            payload,
            {
                "promote": False,
                "reasons": [COST_PER_ACCEPT_NOT_LOWER],
                "baseline": {
                    "runs": 4,
                    "accepts": 2,
                    "total_cost": 12.0,
                    "acceptance_rate": 0.5,
                    "cost_per_accept": 6.0,
                },
                "candidate": {
                    "runs": 4,
                    "accepts": 2,
                    "total_cost": 12.0,
                    "acceptance_rate": 0.5,
                    "cost_per_accept": 6.0,
                },
            },
        )


class TestRenderMarkdown(unittest.TestCase):
    def test_promote_report(self) -> None:
        decision = evaluate_promotion(_runs(("t", True, 2.0)), _runs(("t", True, 1.0)))
        self.assertEqual(
            render_markdown(decision),
            "## Graded harness promotion gate: PROMOTE\n"
            "\n"
            "| Harness | Runs | Accepts | Acceptance rate | Cost per accept |\n"
            "| --- | ---: | ---: | ---: | ---: |\n"
            "| baseline | 1 | 1 | 100.00% | 2.0000 |\n"
            "| candidate | 1 | 1 | 100.00% | 1.0000 |\n"
            "\n"
            "All paired promotion criteria passed.\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_hold_report_lists_reasons_and_signs(self) -> None:
        decision = evaluate_promotion(_runs(("t", True, 2.0)), _runs(("t", False, 1.0)))
        report = render_markdown(decision)
        self.assertIn("gate: HOLD", report)
        self.assertIn("| candidate | 1 | 0 | 0.00% | n/a |", report)
        for reason in REASONS:
            self.assertIn(f"- `{reason}`", report)
        self.assertTrue(report.endswith(f"-- {SIGNATURE}\n"))


if __name__ == "__main__":
    unittest.main()
