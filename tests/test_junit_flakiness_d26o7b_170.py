import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_170 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    classify_statuses,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _pass(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="{time}">'
        '<failure message="boom"/></testcase>'
    )


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}"><skipped/></testcase>'


def _run(**outcomes: str) -> str:
    """Build one run; ``outcomes`` maps test name to 'pass', 'fail' or 'skip'."""
    cases = []
    for name, outcome in outcomes.items():
        cases.append({"pass": _pass, "fail": _fail, "skip": _skip}[outcome](name))
    return _suite(*cases)


def _history(report, name: str):
    matches = [t for t in report.tests if t.identifier == f"pkg.mod.{name}"]
    assert len(matches) == 1, name
    return matches[0]


class TestXmlParsing(unittest.TestCase):
    def test_parses_all_testcases_with_status_and_duration(self):
        cases = parse_junit_xml(
            _suite(_pass("a", "1.5"), _fail("b", "2"), _skip("c"))
        )
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.mod.a", "passed", 1.5),
                ("pkg.mod.b", "failed", 2.0),
                ("pkg.mod.c", "skipped", 0.0),
            ],
        )

    def test_doctype_is_rejected(self):
        payload = (
            '<?xml version="1.0"?>\n<!DOCTYPE testsuites [\n]>\n'
            "<testsuites/>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_entity_declaration_is_rejected(self):
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY x "expanded">]>\n'
            '<testsuites><testsuite><testcase name="&x;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(payload)
        self.assertNotIn("expanded", str(ctx.exception))

    def test_entity_declaration_after_root_is_rejected(self):
        payload = _suite(_pass("a")) + '<!ENTITY x "y">'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_doctype_rejected_inside_aggregate(self):
        with self.assertRaises(ValueError):
            aggregate_runs([_run(a="pass"), "<!DOCTYPE testsuites>"])

    def test_malformed_xml_is_rejected_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]

    def test_invalid_time_attribute_is_rejected(self):
        for bad in ("abc", "nan", "inf", "-1"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(_suite(_pass("a", bad)))


class TestEmptyInput(unittest.TestCase):
    def test_empty_string_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_suite_without_testcases_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='x'/></testsuites>"), ())

    def test_no_runs_gives_empty_report(self):
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())

    def test_empty_runs_count_toward_run_count_only(self):
        report = aggregate_runs([_suite(), _run(a="pass")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(_history(report, "a").runs_seen, 1)


class TestClassification(unittest.TestCase):
    def test_stable_pass(self):
        report = aggregate_runs([_run(a="pass"), _run(a="pass"), _run(a="pass")])
        test = _history(report, "a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1, 1))
        self.assertEqual(test.flips, 0)

    def test_stable_fail(self):
        report = aggregate_runs([_run(a="fail"), _run(a="fail")])
        self.assertEqual(_history(report, "a").classification, STABLE_FAIL)

    def test_newly_regressed_after_clean_passing_history(self):
        report = aggregate_runs([_run(a="pass"), _run(a="pass"), _run(a="fail")])
        test = _history(report, "a")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)

    def test_single_failing_run_is_stable_fail_not_regression(self):
        report = aggregate_runs([_run(a="fail")])
        self.assertEqual(_history(report, "a").classification, STABLE_FAIL)

    def test_pass_then_fail_then_pass_is_flaky(self):
        report = aggregate_runs([_run(a="pass"), _run(a="fail"), _run(a="pass")])
        test = _history(report, "a")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 2)

    def test_recovery_after_failure_is_flaky(self):
        report = aggregate_runs([_run(a="fail"), _run(a="pass")])
        self.assertEqual(_history(report, "a").classification, FLAKY)

    def test_failure_that_persists_after_flip_is_flaky_not_regressed(self):
        report = aggregate_runs(
            [_run(a="pass"), _run(a="fail"), _run(a="fail"), _run(a="fail")]
        )
        self.assertEqual(_history(report, "a").classification, FLAKY)

    def test_classify_statuses_rejects_empty_and_unknown(self):
        with self.assertRaises(ValueError):
            classify_statuses([])
        with self.assertRaises(ValueError):
            classify_statuses(["skipped"])

    def test_classification_counts(self):
        report = aggregate_runs(
            [
                _run(a="pass", b="fail", c="pass", d="fail"),
                _run(a="pass", b="fail", c="fail", d="pass"),
            ]
        )
        self.assertEqual(
            report.classification_counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_are_excluded_from_pass_rate(self):
        report = aggregate_runs(
            [_run(a="pass"), _run(a="skip"), _run(a="pass"), _run(a="fail")]
        )
        test = _history(report, "a")
        self.assertEqual(test.runs_seen, 4)
        self.assertEqual(test.executed, 3)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skip_does_not_break_a_flip_sequence(self):
        report = aggregate_runs([_run(a="pass"), _run(a="skip"), _run(a="pass")])
        test = _history(report, "a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.flips, 0)

    def test_only_skipped_test_is_not_classified(self):
        report = aggregate_runs([_run(a="skip", b="pass"), _run(a="skip", b="pass")])
        self.assertEqual(report.not_executed, ("pkg.mod.a",))
        self.assertEqual([t.identifier for t in report.tests], ["pkg.mod.b"])

    def test_test_absent_from_some_runs_is_still_counted_from_seen_runs(self):
        report = aggregate_runs([_run(a="fail"), _suite(), _run(a="fail")])
        test = _history(report, "a")
        self.assertEqual(test.runs_seen, 2)
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_duplicate_identifier_in_one_run_fails_if_any_failed(self):
        run = _suite(_pass("a"), _fail("a"))
        report = aggregate_runs([run])
        test = _history(report, "a")
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.passed, 0)


class TestPassRateAndP95(unittest.TestCase):
    def test_pass_rate_is_exact_fraction(self):
        runs = [_run(a="pass")] * 2 + [_run(a="fail")]
        test = _history(aggregate_runs(runs), "a")
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1, 2))

    def test_p95_uses_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20 seconds
        runs = [_suite(_pass("a", d)) for d in durations]
        test = _history(aggregate_runs(runs), "a")
        # ceil(0.95 * 20) = 19th smallest value
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_of_single_run_is_that_duration(self):
        test = _history(aggregate_runs([_suite(_pass("a", "0.25"))]), "a")
        self.assertEqual(test.duration_p95, 0.25)

    def test_p95_excludes_skipped_runs(self):
        runs = [_suite(_pass("a", "9")), _suite(_skip("a"))]
        test = _history(aggregate_runs(runs), "a")
        self.assertEqual(test.duration_p95, 9.0)


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_name(self):
        report = aggregate_runs(
            [
                _run(stable="pass", flaky="pass", heavy="fail", light="fail"),
                _run(stable="pass", flaky="fail", heavy="fail", light="pass"),
                _run(stable="pass", flaky="pass", heavy="fail", light="fail"),
            ]
        )
        order = [t.identifier for t in report.tests]
        self.assertEqual(
            order,
            ["pkg.mod.light", "pkg.mod.flaky", "pkg.mod.heavy", "pkg.mod.stable"],
        )

    def test_ranking_is_independent_of_input_order_of_identical_keys(self):
        a = aggregate_runs([_run(x="fail", y="fail")])
        b = aggregate_runs([_run(y="fail", x="fail")])
        self.assertEqual(to_json(a), to_json(b))


class TestDeterministicOutput(unittest.TestCase):
    RUNS = [
        _run(a="pass", b="fail", c="skip"),
        _run(a="fail", b="fail", c="pass"),
        _run(a="pass", b="fail"),
    ]

    def test_json_is_sorted_and_stable(self):
        first = to_json(aggregate_runs(self.RUNS))
        second = to_json(aggregate_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["rank"], 1)

    def test_json_contains_exact_rates(self):
        data = json.loads(to_json(aggregate_runs(self.RUNS)))
        by_name = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_name["pkg.mod.a"]["pass_rate"], "2/3")
        self.assertEqual(by_name["pkg.mod.a"]["classification"], FLAKY)
        self.assertEqual(by_name["pkg.mod.c"]["pass_rate"], "1/1")
        self.assertEqual(by_name["pkg.mod.c"]["skipped"], 1)

    def test_markdown_table_is_stable_and_ranked(self):
        report = aggregate_runs(self.RUNS)
        first = to_markdown(report)
        self.assertEqual(first, to_markdown(aggregate_runs(list(self.RUNS))))
        self.assertIn("| Rank | Test | Classification |", first)
        rows = [line for line in first.splitlines() if line.startswith("| ") and "pkg.mod." in line]
        self.assertTrue(rows[0].startswith("| 1 | pkg.mod.a |"))

    def test_markdown_lists_not_executed_tests(self):
        md = to_markdown(aggregate_runs([_run(a="skip", b="pass")]))
        self.assertIn("## Not executed", md)
        self.assertIn("- pkg.mod.a", md)

    def test_markdown_escapes_pipes_in_names(self):
        xml = _suite('<testcase classname="x" name="a|b" time="0"/>')
        md = to_markdown(aggregate_runs([xml]))
        self.assertIn("x.a\\|b", md)


if __name__ == "__main__":
    unittest.main()
