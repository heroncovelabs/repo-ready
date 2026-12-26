import json
import unittest

from repo_ready.junit_flakiness_d26o7c_082 import (
    FLAKY,
    NEWLY_REGRESSED,
    ONLY_SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    classify,
    flakiness_score,
    nearest_rank_p95,
    rank_histories,
    to_json,
    to_markdown,
)


def run(*cases: str) -> str:
    """Build a JUnit report from (name, status, time) shorthand strings.

    Each case is ``name:status:time`` where status is p, f or s.
    """
    parts = []
    for case in cases:
        name, status, seconds = case.split(":")
        body = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
        parts.append(
            f'<testcase classname="suite" name="{name}" time="{seconds}">{body}</testcase>'
        )
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


class TestClassify(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        self.assertEqual(classify(["passed", "passed", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["failed", "failed"]), STABLE_FAIL)

    def test_skipped_runs_do_not_count_as_executions(self) -> None:
        self.assertEqual(classify(["passed", "skipped", "passed"]), STABLE_PASS)
        self.assertEqual(classify(["skipped", "failed"]), STABLE_FAIL)
        self.assertEqual(classify(["skipped", "skipped"]), ONLY_SKIPPED)

    def test_newly_regressed_when_latest_run_fails_after_passes(self) -> None:
        self.assertEqual(classify(["passed", "passed", "failed"]), NEWLY_REGRESSED)
        self.assertEqual(classify(["passed", "failed"]), NEWLY_REGRESSED)
        self.assertEqual(classify(["passed", "skipped", "failed"]), NEWLY_REGRESSED)

    def test_flaky_when_outcomes_both_pass_and_fail(self) -> None:
        self.assertEqual(classify(["failed", "passed", "failed"]), FLAKY)
        self.assertEqual(classify(["passed", "failed", "passed"]), FLAKY)
        self.assertEqual(classify(["failed", "passed"]), FLAKY)

    def test_empty_and_unknown_outcomes_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify([])
        with self.assertRaises(ValueError):
            classify(["passed", "error"])


class TestNearestRankP95(unittest.TestCase):
    def test_empty_is_none(self) -> None:
        self.assertIsNone(nearest_rank_p95([]))

    def test_single_value(self) -> None:
        self.assertEqual(nearest_rank_p95([4.5]), 4.5)

    def test_nearest_rank_boundaries(self) -> None:
        self.assertEqual(nearest_rank_p95([3.0, 1.0, 2.0]), 3.0)
        self.assertEqual(nearest_rank_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(nearest_rank_p95([float(i) for i in range(1, 11)]), 10.0)


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions_and_pass_rates(self) -> None:
        histories = aggregate_runs(
            [
                run("steady:p:0.1", "flip:f:0.2", "bad:p:0.3", "always:f:0.4"),
                run("steady:p:0.1", "flip:p:0.2", "bad:p:0.3", "always:f:0.4"),
                run("steady:p:0.1", "flip:f:0.2", "bad:f:0.9", "always:f:0.4"),
            ]
        )
        by_name = {h.identifier: h for h in histories}
        self.assertEqual(by_name["suite.steady"].classification, STABLE_PASS)
        self.assertEqual(by_name["suite.steady"].pass_rate, 1.0)
        self.assertEqual(by_name["suite.flip"].classification, FLAKY)
        self.assertEqual(by_name["suite.flip"].passes, 1)
        self.assertEqual(by_name["suite.flip"].failures, 2)
        self.assertAlmostEqual(by_name["suite.flip"].pass_rate, 1 / 3)
        self.assertEqual(by_name["suite.bad"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["suite.bad"].duration_p95, 0.9)
        self.assertEqual(by_name["suite.always"].classification, STABLE_FAIL)
        self.assertEqual(by_name["suite.always"].pass_rate, 0.0)

    def test_results_are_sorted_by_identifier(self) -> None:
        histories = aggregate_runs([run("b:p:0", "a:p:0")])
        self.assertEqual([h.identifier for h in histories], ["suite.a", "suite.b"])

    def test_skipped_only_test_has_no_pass_rate(self) -> None:
        (history,) = aggregate_runs([run("t:s:0.5"), run("t:s:0.5")])
        self.assertEqual(history.classification, ONLY_SKIPPED)
        self.assertEqual((history.passes, history.failures, history.skipped), (0, 0, 2))
        self.assertIsNone(history.pass_rate)
        self.assertEqual(history.duration_p95, 0.5)

    def test_absent_runs_are_not_counted(self) -> None:
        (history,) = aggregate_runs([run("t:p:0"), "<testsuites/>", run("t:f:0")])
        self.assertEqual(history.outcomes, ("passed", "failed"))
        self.assertEqual(history.classification, NEWLY_REGRESSED)

    def test_empty_suite_run_is_accepted(self) -> None:
        self.assertEqual(aggregate_runs(["<testsuites/>"]), ())

    def test_no_runs_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs([])

    def test_string_instead_of_iterable_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs(run("t:p:0"))

    def test_non_string_run_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            aggregate_runs([run("t:p:0"), None])

    def test_doctype_run_is_rejected(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            aggregate_runs([run("t:p:0"), bad])

    def test_malformed_run_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            aggregate_runs(["<testsuites>"])

    def test_flakiness_score(self) -> None:
        histories = aggregate_runs(
            [run("even:p:0", "stable:p:0"), run("even:f:0", "stable:p:0")]
        )
        by_name = {h.identifier: h for h in histories}
        self.assertEqual(flakiness_score(by_name["suite.even"]), 0.5)
        self.assertEqual(flakiness_score(by_name["suite.stable"]), 0.0)


class TestRenderingAndRanking(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = aggregate_runs(
            [
                run("calm:p:0.1", "wobbly:p:0.2", "broken:f:0.3", "rare:p:0.1"),
                run("calm:p:0.1", "wobbly:f:0.2", "broken:f:0.3", "rare:p:0.1"),
                run("calm:p:0.1", "wobbly:p:0.2", "broken:f:0.3", "rare:p:0.1"),
            ]
        )

    def test_ranking_uses_flakiness_then_failures(self) -> None:
        ranked = [h.identifier for h in rank_histories(self.histories)]
        # wobbly: score 1/3 ; broken: score 0 with 3 failures ; calm and rare: score 0, no failures, identifier order
        self.assertEqual(ranked, ["suite.wobbly", "suite.broken", "suite.calm", "suite.rare"])

    def test_json_is_deterministic_and_exact(self) -> None:
        first = to_json(self.histories)
        self.assertEqual(first, to_json(reversed(self.histories)))
        data = json.loads(first)
        self.assertEqual(data["tests"][0]["identifier"], "suite.wobbly")
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertAlmostEqual(data["tests"][0]["pass_rate"], 2 / 3)
        broken = [t for t in data["tests"] if t["identifier"] == "suite.broken"][0]
        self.assertEqual(broken["classification"], STABLE_FAIL)
        self.assertEqual(broken["duration_p95"], 0.3)

    def test_markdown_table_rows_follow_ranking(self) -> None:
        lines = to_markdown(self.histories).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(len(lines), 2 + 4)
        self.assertIn("| 1 | suite.wobbly | flaky | 2 | 1 |", lines[2])
        self.assertIn("| 4 | suite.rare | stable_pass |", lines[-1])

    def test_empty_histories_render(self) -> None:
        self.assertEqual(json.loads(to_json([])), {"tests": []})
        self.assertEqual(len(to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
