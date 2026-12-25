import json
import unittest

from repo_ready.junit_flakiness_d25o5_143 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    duration_p95,
    parse_run,
    report_to_json,
    report_to_markdown,
)


def run(*cases: str) -> str:
    """Build a JUnit XML run from (name, status, time) shorthand strings."""
    parts = []
    for case in cases:
        name, status, seconds = case.split(":")
        body = {
            "pass": "",
            "fail": "<failure/>",
            "skip": "<skipped/>",
        }[status]
        parts.append(
            f'<testcase classname="suite" name="{name}" time="{seconds}">{body}</testcase>'
        )
    return "<testsuites><testsuite>" + "".join(parts) + "</testsuite></testsuites>"


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([1.0, 2.0, 3.0, 4.0]), 4.0)
        self.assertEqual(duration_p95(range(1, 21)), 19)
        self.assertEqual(duration_p95([5.0]), 5.0)

    def test_empty_is_none(self) -> None:
        self.assertIsNone(duration_p95([]))


class TestParseRun(unittest.TestCase):
    def test_observations_carry_status_and_duration(self) -> None:
        observations = parse_run(run("a:pass:0.5", "b:fail:1.25", "c:skip:0"))
        self.assertEqual(
            [(o.status, o.duration) for o in observations],
            [("passed", 0.5), ("failed", 1.25), ("skipped", 0.0)],
        )

    def test_missing_time_is_zero(self) -> None:
        observations = parse_run('<testsuite><testcase name="a"/></testsuite>')
        self.assertEqual(observations[0].duration, 0.0)

    def test_bad_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{bad}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_run(xml)

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t [<!ENTITY e "x">]><testsuite><testcase name="&e;"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run(xml)

    def test_empty_run_has_no_observations(self) -> None:
        self.assertEqual(parse_run("<testsuites/>"), ())
        self.assertEqual(parse_run(""), ())


class TestClassifyTransitions(unittest.TestCase):
    def classification_of(self, runs: list[str], name: str = "t") -> str:
        report = classify_runs(runs)
        matches = [t for t in report.tests if t.identifier == f"suite.{name}"]
        self.assertEqual(len(matches), 1)
        return matches[0].classification

    def test_stable_pass(self) -> None:
        runs = [run("t:pass:1"), run("t:pass:1"), run("t:pass:1")]
        self.assertEqual(self.classification_of(runs), STABLE_PASS)

    def test_stable_fail(self) -> None:
        runs = [run("t:fail:1"), run("t:fail:1")]
        self.assertEqual(self.classification_of(runs), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        runs = [run("t:pass:1"), run("t:pass:1"), run("t:fail:1")]
        self.assertEqual(self.classification_of(runs), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        runs = [run("t:fail:1"), run("t:pass:1")]
        self.assertEqual(self.classification_of(runs), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        runs = [run("t:pass:1"), run("t:fail:1"), run("t:pass:1"), run("t:fail:1")]
        self.assertEqual(self.classification_of(runs), FLAKY)

    def test_pass_fail_pass_is_flaky_not_regressed(self) -> None:
        runs = [run("t:pass:1"), run("t:fail:1"), run("t:pass:1")]
        self.assertEqual(self.classification_of(runs), FLAKY)

    def test_single_failing_run_is_stable_fail_not_regressed(self) -> None:
        self.assertEqual(self.classification_of([run("t:fail:1")]), STABLE_FAIL)

    def test_skips_do_not_count_as_decisive(self) -> None:
        runs = [run("t:skip:0"), run("t:pass:1"), run("t:skip:0")]
        self.assertEqual(self.classification_of(runs), STABLE_PASS)

    def test_skipped_only_test(self) -> None:
        runs = [run("t:skip:0"), run("t:skip:0")]
        self.assertEqual(self.classification_of(runs), SKIPPED_ONLY)

    def test_fail_skip_pass_is_flaky(self) -> None:
        runs = [run("t:fail:1"), run("t:skip:0"), run("t:pass:1")]
        self.assertEqual(self.classification_of(runs), FLAKY)

    def test_pass_skip_fail_is_newly_regressed(self) -> None:
        runs = [run("t:pass:1"), run("t:skip:0"), run("t:fail:1")]
        self.assertEqual(self.classification_of(runs), NEWLY_REGRESSED)


class TestAggregation(unittest.TestCase):
    def test_exact_counts_pass_rate_and_p95(self) -> None:
        runs = [
            run("t:pass:1.0"),
            run("t:fail:2.0"),
            run("t:pass:3.0"),
            run("t:skip:0"),
        ]
        report = classify_runs(runs)
        self.assertEqual(report.run_count, 4)
        (test,) = report.tests
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 1, 1))
        self.assertEqual(test.runs_observed, 4)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.duration_p95, 3.0)
        self.assertEqual(test.classification, FLAKY)

    def test_pass_rate_is_none_when_only_skipped(self) -> None:
        (test,) = classify_runs([run("t:skip:0")]).tests
        self.assertIsNone(test.pass_rate)
        self.assertEqual(test.flakiness, 0.0)

    def test_flakiness_scores(self) -> None:
        (even,) = classify_runs([run("t:pass:1"), run("t:fail:1")]).tests
        self.assertEqual(even.flakiness, 1.0)
        (stable,) = classify_runs([run("t:pass:1"), run("t:pass:1")]).tests
        self.assertEqual(stable.flakiness, 0.0)

    def test_tests_missing_from_some_runs(self) -> None:
        runs = [run("a:pass:1"), run("a:pass:1", "b:fail:1")]
        report = classify_runs(runs)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["suite.a"].runs_observed, 2)
        self.assertEqual(by_name["suite.b"].runs_observed, 1)
        self.assertEqual(by_name["suite.b"].classification, STABLE_FAIL)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run("flaky:pass:1", "stablefail:fail:1", "zz:pass:1", "aa:pass:1"),
            run("flaky:fail:1", "stablefail:fail:1", "zz:pass:1", "aa:pass:1"),
        ]
        report = classify_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["suite.flaky", "suite.stablefail", "suite.aa", "suite.zz"],
        )

    def test_by_classification(self) -> None:
        runs = [run("p:pass:1", "f:fail:1"), run("p:pass:1", "f:fail:1")]
        report = classify_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.by_classification(STABLE_PASS)],
            ["suite.p"],
        )

    def test_empty_run_list_and_empty_suites(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))
        report = classify_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")
        with self.assertRaises(TypeError):
            classify_runs([run("a:pass:1"), b"<testsuite/>"])
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            classify_runs(['<!DOCTYPE x [<!ENTITY e "y">]><testsuite/>'])

    def test_deterministic(self) -> None:
        runs = [run("a:pass:1", "b:fail:2"), run("a:fail:1", "b:fail:2")]
        self.assertEqual(report_to_json(classify_runs(runs)),
                         report_to_json(classify_runs(runs)))


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                run("flaky:pass:1.5", "bad:fail:2", "good:pass:0.5", "skip:skip:0"),
                run("flaky:fail:1.5", "bad:fail:2", "good:pass:0.5", "skip:skip:0"),
            ]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        data = json.loads(report_to_json(self.report))
        self.assertEqual(data["run_count"], 2)
        flaky, bad, good, skip = data["tests"]
        self.assertEqual(flaky["identifier"], "suite.flaky")
        # pass in run 1 then fail in run 2 is a pass-to-fail transition
        self.assertEqual(flaky["classification"], NEWLY_REGRESSED)
        self.assertEqual(flaky["pass_rate"], 0.5)
        self.assertEqual(flaky["flakiness"], 1.0)
        self.assertEqual(bad["classification"], STABLE_FAIL)
        self.assertEqual(bad["failed"], 2)
        self.assertEqual(good["classification"], STABLE_PASS)
        self.assertEqual(skip["classification"], SKIPPED_ONLY)
        self.assertIsNone(skip["pass_rate"])
        # skipped runs still have a recorded duration (0 seconds here)
        self.assertEqual(skip["duration_p95"], 0.0)
        text = report_to_json(self.report)
        self.assertEqual(text, json.dumps(json.loads(text), sort_keys=True, indent=2) + "\n")

    def test_markdown_table_ranked(self) -> None:
        lines = report_to_markdown(self.report).splitlines()
        self.assertEqual(len(lines), 2 + 4)
        self.assertEqual(
            lines[2],
            "| 1 | suite.flaky | newly_regressed | 1 | 1 | 0 | 0.5000 | 1.5000 | 1.0000 |",
        )
        self.assertTrue(lines[3].startswith("| 2 | suite.bad | stable_fail | 2 | 0 | 0 |"))

    def test_markdown_limit(self) -> None:
        lines = report_to_markdown(self.report, limit=1).splitlines()
        self.assertEqual(len(lines), 3)
        self.assertEqual(report_to_markdown(self.report, limit=0).count("\n"), 2)

    def test_markdown_limit_validation(self) -> None:
        with self.assertRaises(TypeError):
            report_to_markdown(self.report, limit=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            report_to_markdown(self.report, limit=-1)


if __name__ == "__main__":
    unittest.main()
