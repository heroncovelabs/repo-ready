import json
import unittest

from repo_ready.junit_flakiness_d27o9a_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    to_json,
    to_markdown,
)


def _case(name, status="pass", time=None, classname="suite"):
    attrs = f' classname="{classname}" name="{name}"'
    if time is not None:
        attrs += f' time="{time}"'
    if status == "fail":
        return f"<testcase{attrs}><failure message=\"x\"/></testcase>"
    if status == "skip":
        return f"<testcase{attrs}><skipped/></testcase>"
    return f"<testcase{attrs}/>"


def _run(*cases):
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ClassificationTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [
            _run(_case("a", time=1), _case("b", "fail", time=2)),
            _run(_case("a", time=1), _case("b", "fail", time=2)),
        ]
        report = analyze_runs(runs)
        tests = _by_id(report)
        self.assertEqual(report.run_count, 2)
        self.assertEqual(tests["suite.a"].category, STABLE_PASS)
        self.assertEqual(tests["suite.a"].pass_rate, 1.0)
        self.assertEqual(tests["suite.a"].flakiness, 0.0)
        self.assertEqual(tests["suite.b"].category, STABLE_FAIL)
        self.assertEqual(tests["suite.b"].pass_rate, 0.0)
        self.assertEqual(tests["suite.b"].failed, 2)

    def test_flaky_alternating_runs(self):
        runs = [
            _run(_case("a", "fail")),
            _run(_case("a")),
            _run(_case("a", "fail")),
            _run(_case("a")),
        ]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.passed, 2)

    def test_pass_rate_is_exact_fraction(self):
        runs = [_run(_case("a")), _run(_case("a")), _run(_case("a", "fail"))]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.flakiness, 0.5)

    def test_newly_regressed_pass_then_fail(self):
        runs = [_run(_case("a")), _run(_case("a")), _run(_case("a", "fail")), _run(_case("a", "fail"))]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.failed, 2)

    def test_fail_then_pass_is_flaky_not_regression(self):
        runs = [_run(_case("a", "fail")), _run(_case("a"))]
        self.assertEqual(_by_id(analyze_runs(runs))["suite.a"].category, FLAKY)

    def test_single_run_has_zero_flakiness(self):
        test = _by_id(analyze_runs([_run(_case("a", "fail"))]))["suite.a"]
        self.assertEqual(test.category, STABLE_FAIL)
        self.assertEqual(test.flakiness, 0.0)

    def test_test_absent_from_some_runs(self):
        runs = [_run(_case("a")), _run(), _run(_case("a", "fail"))]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.category, NEWLY_REGRESSED)


class SkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_affect_pass_rate(self):
        runs = [_run(_case("a", "skip")), _run(_case("a")), _run(_case("a", "skip"))]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.runs, 3)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.passed, 1)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skipped_between_fail_and_pass_is_ignored_for_transitions(self):
        runs = [_run(_case("a", "fail")), _run(_case("a", "skip")), _run(_case("a", "fail"))]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.category, STABLE_FAIL)
        self.assertEqual(test.flakiness, 0.0)

    def test_always_skipped_is_listed_separately(self):
        report = analyze_runs([_run(_case("a", "skip")), _run(_case("a", "skip"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("suite.a",))

    def test_duplicate_identifier_in_run_merges_status(self):
        run = _run(_case("a", "skip"), _case("a", "fail"))
        test = _by_id(analyze_runs([run]))["suite.a"]
        self.assertEqual(test.category, STABLE_FAIL)


class DurationTests(unittest.TestCase):
    def test_p95_is_nearest_rank_observed_value(self):
        runs = [_run(_case("a", time=t)) for t in range(1, 21)]
        test = _by_id(analyze_runs(runs))["suite.a"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_single_value(self):
        test = _by_id(analyze_runs([_run(_case("a", time=0.25))]))["suite.a"]
        self.assertEqual(test.duration_p95, 0.25)

    def test_missing_time_counts_as_zero(self):
        test = _by_id(analyze_runs([_run(_case("a"))]))["suite.a"]
        self.assertEqual(test.duration_p95, 0.0)

    def test_invalid_time_is_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                run = f'<testsuites><testcase name="a" time="{bad}"/></testsuites>'
                with self.assertRaises(ValueError):
                    analyze_runs([run])


class EmptyAndErrorTests(unittest.TestCase):
    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertIn("_No classified tests._", to_markdown(report))

    def test_empty_suites(self):
        report = analyze_runs(["<testsuites/>", "", "  \n", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 4)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_doctype_entity_payload_is_rejected(self):
        payload = (
            '<?xml version="1.0"?><!DOCTYPE testsuites [<!ENTITY x "y">]>'
            "<testsuites><testcase name='&x;'/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([_run(_case("a")), payload])
        self.assertIn("DOCTYPE", str(ctx.exception))
        self.assertNotIn("<!ENTITY", str(ctx.exception))

    def test_doctype_without_entities_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<!DOCTYPE testsuites><testsuites/>"])

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites><testcase></testsuites>"])

    def test_non_string_run_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs([None])


class RenderingTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run(_case("a"), _case("b", "fail"), _case("c", "skip"), _case("d", time=2)),
            _run(_case("a", "fail"), _case("b", "fail"), _case("c", "skip"), _case("d", time=3)),
            _run(_case("a"), _case("b", "fail"), _case("c", "skip"), _case("d", time=4)),
        ]

    def test_ranking_by_flakiness_then_failures(self):
        report = analyze_runs(self.runs)
        order = [test.identifier for test in report.tests]
        self.assertEqual(order, ["suite.a", "suite.b", "suite.d"])
        self.assertEqual(report.tests[0].category, FLAKY)

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(self.runs))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["tests"][0]["identifier"], "suite.a")
        self.assertEqual(payload["tests"][0]["pass_rate"], 2 / 3)
        self.assertEqual(payload["skipped_only"], ["suite.c"])
        keys = list(payload["tests"][0].keys())
        self.assertEqual(keys, sorted(keys))

    def test_markdown_table(self):
        text = to_markdown(analyze_runs(self.runs))
        self.assertIn("| Rank | Test | Category |", text)
        self.assertIn("| 1 | suite.a | flaky | 0.6667 | 1.0000 | 1 | 0 | 0.000 |", text)
        self.assertIn("| 2 | suite.b | stable_fail |", text)
        self.assertIn("## Skipped only", text)
        self.assertIn("- suite.c", text)

    def test_markdown_escapes_pipes(self):
        report = analyze_runs([_run(_case("x|y", "fail"))])
        self.assertIn("suite.x\\|y", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
