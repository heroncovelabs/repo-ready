import json
import unittest

from repo_ready.harness_eval_retry_budget_optimizer import (
    ALL_REPOS,
    DIMINISHING_RETURNS,
    FULLY_ACCEPTED,
    INSUFFICIENT_DATA,
    MAX_REPAIR_ROUNDS,
    PRIVATE_REPO,
    PUBLIC_REPO,
    STILL_CLIMBING,
    TaskHistory,
    evaluate_curve,
    evaluate_histories,
    parse_jsonl,
    render_markdown,
)


def histories(
    *groups: tuple[int, int, bool], visibility: str = PUBLIC_REPO, prefix: str = "t"
) -> list[TaskHistory]:
    """Expand ``(count, repair_rounds, accepted)`` groups into histories."""
    items: list[TaskHistory] = []
    for count, rounds, accepted in groups:
        for _ in range(count):
            items.append(TaskHistory(f"{prefix}{len(items)}", visibility, rounds, accepted))
    return items


def record(**overrides: object) -> str:
    data = {"task_id": "t1", "visibility": PUBLIC_REPO, "repair_rounds": 1, "accepted": True}
    data.update(overrides)
    return json.dumps(data)


class TestEvaluateCurve(unittest.TestCase):
    def test_gains_and_expected_rounds(self) -> None:
        result = evaluate_curve([0.5, 0.8, 0.9, 0.91], min_marginal_gain=0.05)
        self.assertEqual([c.cap for c in result.caps], [0, 1, 2, 3])
        for actual, expected in zip([c.marginal_gain for c in result.caps], [0.5, 0.3, 0.1, 0.01]):
            self.assertAlmostEqual(actual, expected)
        for actual, expected in zip(
            [c.expected_repair_rounds for c in result.caps], [0.0, 0.5, 0.7, 0.8]
        ):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(result.recommended_cap, 2)
        self.assertEqual(result.status, DIMINISHING_RETURNS)
        self.assertIsNone(result.tasks)
        self.assertIsNone(result.caps[0].at_risk)

    def test_threshold_is_inclusive(self) -> None:
        result = evaluate_curve([0.5, 0.6, 0.61], min_marginal_gain=0.1)
        self.assertEqual(result.recommended_cap, 1)

    def test_plateau_does_not_hide_later_jump(self) -> None:
        result = evaluate_curve([0.4, 0.4, 0.7, 0.7], min_marginal_gain=0.05)
        self.assertEqual(result.recommended_cap, 2)

    def test_still_climbing_returns_largest_cap(self) -> None:
        result = evaluate_curve([0.2, 0.4, 0.6])
        self.assertEqual((result.recommended_cap, result.status), (2, STILL_CLIMBING))

    def test_fully_accepted(self) -> None:
        for curve, cap in (([1.0], 0), ([0.5, 1.0], 1), ([0.5, 1.0, 1.0], 1)):
            with self.subTest(curve=curve):
                result = evaluate_curve(curve)
                self.assertEqual((result.recommended_cap, result.status), (cap, FULLY_ACCEPTED))

    def test_single_round_and_empty_curve_are_insufficient(self) -> None:
        single = evaluate_curve([0.5])
        self.assertEqual((single.recommended_cap, single.status), (0, INSUFFICIENT_DATA))
        empty = evaluate_curve([])
        self.assertEqual((empty.recommended_cap, empty.status), (None, INSUFFICIENT_DATA))

    def test_invalid_curves_and_thresholds(self) -> None:
        for curve in ([0.5, 0.4], [-0.1], [1.1], [float("nan")], [True], ["0.5"]):
            with self.subTest(curve=curve), self.assertRaises(ValueError):
                evaluate_curve(curve)
        for gain in (0, -0.1, 1.5, float("inf"), None):
            with self.subTest(gain=gain), self.assertRaises(ValueError):
                evaluate_curve([0.5], min_marginal_gain=gain)


class TestEvaluateHistories(unittest.TestCase):
    def test_stopped_tasks_are_not_counted_as_later_failures(self) -> None:
        # 10 tasks: 4 pass at once, 2 stop unaccepted, 4 repair and 2 of them pass.
        items = histories((4, 0, True), (2, 0, False), (2, 1, True), (2, 1, False))
        result = evaluate_histories(items, min_at_risk=1)[0]
        self.assertEqual([(c.at_risk, c.accepted) for c in result.caps], [(10, 4), (4, 2)])
        self.assertAlmostEqual(result.caps[0].acceptance_rate, 0.4)
        self.assertAlmostEqual(result.caps[1].acceptance_rate, 0.7)

    def test_thin_rounds_are_dropped(self) -> None:
        items = histories((5, 0, True), (4, 1, False), (1, 7, True))
        result = evaluate_histories(items, min_at_risk=5)[0]
        self.assertEqual(len(result.caps), 2)
        self.assertEqual(result.tasks, 10)

    def test_segments_are_evaluated_separately(self) -> None:
        public = histories((10, 0, True), prefix="a")
        private = histories(
            (5, 0, True), (3, 1, True), (2, 2, False), visibility=PRIVATE_REPO, prefix="b"
        )
        overall, pub, priv = evaluate_histories(public + private, min_at_risk=2)
        self.assertEqual(
            [e.segment for e in (overall, pub, priv)], [ALL_REPOS, PUBLIC_REPO, PRIVATE_REPO]
        )
        self.assertEqual([e.tasks for e in (overall, pub, priv)], [20, 10, 10])
        self.assertEqual((pub.recommended_cap, pub.status), (0, FULLY_ACCEPTED))
        self.assertEqual((priv.recommended_cap, priv.status), (1, DIMINISHING_RETURNS))

    def test_no_histories(self) -> None:
        for result in evaluate_histories([]):
            self.assertEqual(result.caps, ())
            self.assertIsNone(result.recommended_cap)
            self.assertEqual(result.status, INSUFFICIENT_DATA)

    def test_input_order_does_not_matter(self) -> None:
        items = histories((6, 0, True), (3, 1, True), (3, 2, False))
        self.assertEqual(evaluate_histories(items), evaluate_histories(reversed(items)))

    def test_invalid_arguments(self) -> None:
        items = histories((1, 0, True))
        with self.assertRaises(ValueError):
            evaluate_histories(items * 2)
        for min_at_risk in (0, 1.5, True):
            with self.subTest(min_at_risk=min_at_risk), self.assertRaises(ValueError):
                evaluate_histories(items, min_at_risk=min_at_risk)


class TestParse(unittest.TestCase):
    def test_valid_records_and_blank_lines(self) -> None:
        result = parse_jsonl("\n" + record() + "\n  \n")
        self.assertEqual(result.histories, (TaskHistory("t1", PUBLIC_REPO, 1, True),))
        self.assertEqual(result.errors, ())

    def test_bad_lines_are_reported_and_skipped(self) -> None:
        lines = [
            "{oops",
            "[]",
            record(task_id=" "),
            record(visibility="internal"),
            record(repair_rounds=-1),
            record(repair_rounds=MAX_REPAIR_ROUNDS + 1),
            record(repair_rounds=1.0),
            record(accepted="yes"),
            record(),
            record(accepted=False),
        ]
        result = parse_jsonl("\n".join(lines), source="runs.jsonl")
        self.assertEqual(len(result.histories), 1)
        self.assertTrue(result.histories[0].accepted)
        self.assertEqual(
            [error.split(":")[1] for error in result.errors],
            ["1", "2", "3", "4", "5", "6", "7", "8", "10"],
        )
        self.assertEqual(result.errors[-1], "runs.jsonl:10: duplicate task_id")


class TestOutput(unittest.TestCase):
    def test_to_dict_rounds_and_serialises(self) -> None:
        result = evaluate_histories(histories((2, 0, True), (1, 0, False)), min_at_risk=1)[0]
        data = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(data["caps"][0]["acceptance_rate"], 0.6667)
        self.assertEqual(data["tasks"], 3)

    def test_markdown_is_signed_and_uses_terminology(self) -> None:
        items = histories((5, 0, True), (5, 1, False))
        markdown = render_markdown(evaluate_histories(items))
        self.assertIn("Graded acceptance", markdown)
        self.assertIn(f"## {PUBLIC_REPO}", markdown)
        self.assertIn(f"## {PRIVATE_REPO}", markdown)
        self.assertIn("Recommended cap: 0 (diminishing_returns)", markdown)
        self.assertIn("| 1 | 50.0% | 0.0% | 0.50 |", markdown)
        self.assertIn("Recommended cap: none (insufficient_data)", markdown)
        self.assertTrue(markdown.endswith("\nThe Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
