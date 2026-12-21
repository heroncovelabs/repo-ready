import math
import unittest

from repo_ready.test_runtime_budget_allocator import (
    LOW_SIGNAL,
    NOT_AFFECTED,
    OVER_BUDGET,
    CandidateTest,
    allocate_test_budget,
    build_test_command,
    render_allocation_summary,
)


def _candidates() -> list[CandidateTest]:
    return [
        CandidateTest("tests/test_public_repo_api.py", 30.0, 0.9),
        CandidateTest("tests/test_private_repo_sync.py", 50.0, 0.8),
        CandidateTest("tests/test_graded_report.py", 20.0, 0.7),
        CandidateTest("tests/test_docs.py", 5.0, 0.2),
        CandidateTest("tests/test_unrelated.py", 1.0, 1.0, affected=False),
    ]


class TestSelection(unittest.TestCase):
    def test_selects_highest_signal_set_within_budget(self) -> None:
        result = allocate_test_budget(_candidates(), 60.0)
        self.assertEqual(
            result.selected_ids,
            ("tests/test_graded_report.py", "tests/test_public_repo_api.py"),
        )
        self.assertLessEqual(result.total_runtime_s, 60.0)
        self.assertTrue(math.isclose(result.total_signal, 1.6))

    def test_skip_reasons_are_sorted_and_classified(self) -> None:
        result = allocate_test_budget(_candidates(), 60.0)
        self.assertEqual(
            [(entry.test_id, entry.reason) for entry in result.skipped],
            [
                ("tests/test_docs.py", LOW_SIGNAL),
                ("tests/test_private_repo_sync.py", OVER_BUDGET),
                ("tests/test_unrelated.py", NOT_AFFECTED),
            ],
        )

    def test_knapsack_beats_greedy_by_signal(self) -> None:
        # Greedy by signal would take "a" alone (0.9); the pair is worth 1.4.
        candidates = [
            CandidateTest("a", 10.0, 0.9),
            CandidateTest("b", 5.0, 0.7),
            CandidateTest("c", 5.0, 0.7),
        ]
        result = allocate_test_budget(candidates, 10.0)
        self.assertEqual(result.selected_ids, ("b", "c"))

    def test_equal_signal_prefers_more_tests_then_less_runtime(self) -> None:
        candidates = [
            CandidateTest("big", 8.0, 1.0),
            CandidateTest("half1", 3.0, 0.5),
            CandidateTest("half2", 3.0, 0.5),
        ]
        self.assertEqual(
            allocate_test_budget(candidates, 8.0).selected_ids, ("half1", "half2")
        )
        faster = [CandidateTest("slow", 6.0, 0.8), CandidateTest("fast", 2.0, 0.8)]
        self.assertEqual(allocate_test_budget(faster, 6.0).selected_ids, ("fast",))

    def test_everything_fits(self) -> None:
        candidates = [CandidateTest("a", 1.0, 0.6), CandidateTest("b", 2.0, 0.6)]
        result = allocate_test_budget(candidates, 100.0)
        self.assertEqual(result.selected_ids, ("a", "b"))
        self.assertEqual(result.skipped, ())

    def test_test_longer_than_budget_is_over_budget(self) -> None:
        result = allocate_test_budget([CandidateTest("long", 120.0, 1.0)], 60.0)
        self.assertEqual(result.selected, ())
        self.assertEqual(result.skipped[0].reason, OVER_BUDGET)

    def test_zero_runtime_tests_are_always_selected(self) -> None:
        candidates = [CandidateTest("free", 0.0, 0.5), CandidateTest("full", 1.0, 0.9)]
        result = allocate_test_budget(candidates, 1.0)
        self.assertEqual(result.selected_ids, ("free", "full"))

    def test_min_signal_threshold_is_inclusive(self) -> None:
        candidates = [CandidateTest("edge", 1.0, 0.3), CandidateTest("below", 1.0, 0.29)]
        result = allocate_test_budget(candidates, 10.0, min_signal=0.3)
        self.assertEqual(result.selected_ids, ("edge",))
        self.assertEqual(result.skipped[0].reason, LOW_SIGNAL)

    def test_runtime_is_rounded_up_to_resolution(self) -> None:
        # 2.1s rounds up to 3 one-second steps, so two of them exceed 5s.
        candidates = [CandidateTest("a", 2.1, 0.9), CandidateTest("b", 2.1, 0.8)]
        self.assertEqual(allocate_test_budget(candidates, 5.0).selected_ids, ("a",))
        fine = allocate_test_budget(candidates, 5.0, resolution_s=0.1)
        self.assertEqual(fine.selected_ids, ("a", "b"))

    def test_result_is_independent_of_input_order(self) -> None:
        candidates = _candidates()
        forward = allocate_test_budget(candidates, 60.0)
        backward = allocate_test_budget(list(reversed(candidates)), 60.0)
        self.assertEqual(forward, backward)

    def test_empty_candidates(self) -> None:
        result = allocate_test_budget([], 10.0)
        self.assertEqual((result.selected, result.skipped), ((), ()))
        self.assertEqual(result.total_runtime_s, 0.0)


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_budget(self) -> None:
        for budget in (0, -1.0, math.inf, math.nan, True, "60"):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                allocate_test_budget([], budget)  # type: ignore[arg-type]

    def test_rejects_invalid_min_signal_and_resolution(self) -> None:
        with self.assertRaises(ValueError):
            allocate_test_budget([], 10.0, min_signal=1.5)
        with self.assertRaises(ValueError):
            allocate_test_budget([], 10.0, resolution_s=0.0)
        with self.assertRaises(ValueError):
            allocate_test_budget([], 10.0**9, resolution_s=0.001)

    def test_rejects_invalid_candidates(self) -> None:
        bad = [
            CandidateTest("", 1.0, 0.5),
            CandidateTest("a", -1.0, 0.5),
            CandidateTest("a", math.nan, 0.5),
            CandidateTest("a", 1.0, 1.1),
            CandidateTest("a", 1.0, -0.1),
        ]
        for candidate in bad:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                allocate_test_budget([candidate], 10.0)

    def test_rejects_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            allocate_test_budget([CandidateTest("a", 1.0, 0.5)] * 2, 10.0)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            allocate_test_budget([("a", 1.0, 0.5)], 10.0)  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            allocate_test_budget([CandidateTest("a", 1.0, 0.5, affected=1)], 10.0)  # type: ignore[arg-type]


class TestOutput(unittest.TestCase):
    def test_build_test_command_quotes_ids(self) -> None:
        result = allocate_test_budget(
            [CandidateTest("tests/test_a.py::test_x[1 2]", 1.0, 0.9)], 5.0
        )
        self.assertEqual(
            build_test_command("pytest -q", result),
            "pytest -q 'tests/test_a.py::test_x[1 2]'",
        )

    def test_build_test_command_empty_selection_and_invalid_base(self) -> None:
        empty = allocate_test_budget([], 5.0)
        self.assertEqual(build_test_command("pytest -q", empty), "")
        with self.assertRaises(ValueError):
            build_test_command("  ", empty)

    def test_summary_is_signed_and_lists_skips(self) -> None:
        summary = render_allocation_summary(
            allocate_test_budget(_candidates(), 60.0), "pytest -q"
        )
        self.assertIn("## Graded verification test budget", summary)
        self.assertIn(
            "pytest -q tests/test_graded_report.py tests/test_public_repo_api.py",
            summary,
        )
        self.assertIn("- `tests/test_docs.py`: low_signal", summary)
        self.assertTrue(summary.endswith("-- The Ormas team\n"))

    def test_summary_without_selection(self) -> None:
        summary = render_allocation_summary(allocate_test_budget([], 5.0), "pytest")
        self.assertIn("No affected high-signal tests fit within the budget.", summary)


if __name__ == "__main__":
    unittest.main()
