import json
import unittest

from repo_ready.junit_flakiness_d25o4_131 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    STABLE_SKIP,
    classify_history,
    parse_run_observations,
    to_json,
    to_markdown,
)


def run(*cases: str) -> str:
    return "<testsuite>" + "".join(cases) + "</testsuite>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}"><failure/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="C" name="{name}"><skipped/></testcase>'


class TestClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        history = classify_history([run(ok("a")), run(ok("a")), run(ok("a"))])
        self.assertEqual(history["C.a"].classification, STABLE_PASS)
        self.assertEqual(history["C.a"].pass_rate, 1.0)

        history = classify_history([run(bad("b")), run(bad("b"))])
        self.assertEqual(history["C.b"].classification, STABLE_FAIL)
        self.assertEqual(history["C.b"].pass_rate, 0.0)
        self.assertEqual(history["C.b"].failure_count, 2)

    def test_flaky_when_outcomes_alternate(self) -> None:
        history = classify_history(
            [run(ok("a")), run(bad("a")), run(ok("a")), run(bad("a"))]
        )
        entry = history["C.a"]
        self.assertEqual(entry.classification, FLAKY)
        self.assertEqual((entry.passed, entry.failed, entry.runs), (2, 2, 4))
        self.assertEqual(entry.pass_rate, 0.5)

    def test_newly_regressed_when_latest_run_fails_after_passes(self) -> None:
        history = classify_history([run(ok("a")), run(ok("a")), run(bad("a"))])
        self.assertEqual(history["C.a"].classification, NEWLY_REGRESSED)

    def test_failure_then_recovery_is_flaky_not_regressed(self) -> None:
        history = classify_history([run(bad("a")), run(ok("a"))])
        self.assertEqual(history["C.a"].classification, FLAKY)

    def test_pass_rate_is_exact_fraction(self) -> None:
        history = classify_history(
            [run(ok("a")), run(ok("a")), run(bad("a"))]
        )
        self.assertEqual(history["C.a"].pass_rate, round(2 / 3, 6))

    def test_single_failing_run_is_stable_fail_not_regressed(self) -> None:
        history = classify_history([run(bad("a"))])
        self.assertEqual(history["C.a"].classification, STABLE_FAIL)


class TestSkipped(unittest.TestCase):
    def test_skipped_runs_do_not_count_towards_pass_rate(self) -> None:
        history = classify_history([run(ok("a")), run(skip("a")), run(ok("a"))])
        entry = history["C.a"]
        self.assertEqual(entry.classification, STABLE_PASS)
        self.assertEqual((entry.passed, entry.skipped, entry.runs), (2, 1, 3))
        self.assertEqual(entry.pass_rate, 1.0)

    def test_always_skipped_has_no_pass_rate(self) -> None:
        history = classify_history([run(skip("a")), run(skip("a"))])
        entry = history["C.a"]
        self.assertEqual(entry.classification, STABLE_SKIP)
        self.assertIsNone(entry.pass_rate)
        self.assertEqual(entry.skipped, 2)

    def test_skip_between_fail_and_pass_is_flaky(self) -> None:
        history = classify_history([run(bad("a")), run(skip("a")), run(ok("a"))])
        self.assertEqual(history["C.a"].classification, FLAKY)


class TestRunsAndEmpty(unittest.TestCase):
    def test_test_absent_from_some_runs(self) -> None:
        history = classify_history([run(ok("a")), run(ok("b")), run(bad("a"))])
        self.assertEqual(history["C.a"].runs, 2)
        self.assertEqual(history["C.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(history["C.b"].classification, STABLE_PASS)

    def test_empty_suites_are_allowed_and_yield_no_tests(self) -> None:
        self.assertEqual(classify_history(["<testsuites/>", "  "]), {})

    def test_empty_run_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_history([])

    def test_non_sequence_and_non_string_runs_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_history("<testsuite/>")
        with self.assertRaises(TypeError):
            classify_history([run(ok("a")), None])  # type: ignore[list-item]

    def test_doctype_in_a_run_is_rejected(self) -> None:
        payload = '<!DOCTYPE t [<!ENTITY x "y">]><testsuite/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            classify_history([run(ok("a")), payload])

    def test_malformed_run_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_history(["<testsuite>"])

    def test_result_keys_are_sorted(self) -> None:
        history = classify_history([run(ok("z"), ok("a"), ok("m"))])
        self.assertEqual(list(history), ["C.a", "C.m", "C.z"])


class TestDurations(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        times = [str(value) for value in range(1, 21)]
        runs = [run(ok("a", time=t)) for t in times]
        # ceil(0.95 * 20) = 19, so the 19th smallest value is returned.
        self.assertEqual(classify_history(runs)["C.a"].duration_p95, 19.0)

    def test_p95_of_single_run_is_that_run(self) -> None:
        history = classify_history([run(ok("a", time="0.25"))])
        self.assertEqual(history["C.a"].duration_p95, 0.25)

    def test_missing_or_bad_time_is_ignored(self) -> None:
        no_time = '<testcase classname="C" name="a"/>'
        bad_time = '<testcase classname="C" name="a" time="soon"/>'
        history = classify_history([run(no_time), run(bad_time)])
        self.assertIsNone(history["C.a"].duration_p95)

    def test_observations_pair_durations_by_position(self) -> None:
        observations = parse_run_observations(run(ok("a", "2.5"), bad("a", "9")))
        self.assertEqual(
            [(o.status, o.duration) for o in observations],
            [("passed", 2.5), ("failed", 9.0)],
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.history = classify_history(
            [
                run(ok("steady"), bad("broken"), ok("flip")),
                run(ok("steady"), bad("broken"), bad("flip")),
                run(ok("steady"), bad("broken"), ok("flip")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = to_json(self.history)
        self.assertEqual(first, to_json(self.history))
        data = json.loads(first)
        self.assertEqual(
            [test["identifier"] for test in data["tests"]],
            ["C.broken", "C.flip", "C.steady"],
        )
        self.assertEqual(
            data["summary"],
            {
                "stable_pass": 1,
                "stable_fail": 1,
                "stable_skip": 0,
                "flaky": 1,
                "newly_regressed": 0,
            },
        )

    def test_markdown_ranks_flaky_before_failures(self) -> None:
        lines = to_markdown(self.history).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("| 1 | C.flip | flaky | 3 | 1 | 0.666667 |", lines[2])
        self.assertIn("| 2 | C.broken | stable_fail | 3 | 3 | 0.000000 |", lines[3])

    def test_markdown_for_no_tests_has_only_header(self) -> None:
        self.assertEqual(len(to_markdown({}).splitlines()), 2)

    def test_markdown_escapes_pipes(self) -> None:
        history = classify_history([run(bad("a|b"))])
        self.assertIn("C.a\\|b", to_markdown(history))


if __name__ == "__main__":
    unittest.main()
