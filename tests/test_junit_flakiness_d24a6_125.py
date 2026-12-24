import json
import unittest

from repo_ready.junit_flakiness_d24a6_125 import (
    CLASSIFICATIONS,
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def _case(name, outcome=None, time="0.1"):
    body = {
        None: "",
        "fail": '<failure message="boom">trace</failure>',
        "error": '<error message="oops"/>',
        "skip": "<skipped/>",
    }[outcome]
    if body:
        return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def _suite(*cases):
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_internal_entity_is_rejected(self):
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY xxe "boom">]>\n'
            '<testsuites><testsuite><testcase name="a">&xxe;</testcase></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError):
            analyze_runs([payload])

    def test_doctype_after_bom_and_comment_is_rejected(self):
        payload = BOM + "<!-- c --><!DOCTYPE testsuites SYSTEM 'http://x/y.dtd'><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([payload])

    def test_rejection_happens_for_any_run_in_sequence(self):
        good = _suite(_case("a"))
        bad = "<!DOCTYPE x [<!ENTITY e 'v'>]><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([good, bad])

    def test_error_message_does_not_leak_document_content(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_runs(["<!DOCTYPE t [<!ENTITY s 'SECRET-TOKEN'>]><t/>"])
        self.assertNotIn("SECRET-TOKEN", str(ctx.exception))


class TestClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [_suite(_case("ok"), _case("bad", "fail")) for _ in range(3)]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.mod.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.mod.ok"].pass_rate, 1.0)
        self.assertEqual(tests["pkg.mod.bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.mod.bad"].pass_rate, 0.0)

    def test_newly_regressed_when_passing_then_failing(self):
        runs = [
            _suite(_case("t", None)),
            _suite(_case("t", None)),
            _suite(_case("t", "fail")),
            _suite(_case("t", "error")),
        ]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_failing_first_then_passing_is_flaky(self):
        runs = [_suite(_case("t", "fail")), _suite(_case("t"))]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)

    def test_alternating_outcomes_are_flaky_with_exact_rates(self):
        outcomes = [None, "fail", None, "fail", None]
        runs = [_suite(_case("t", o)) for o in outcomes]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.executed_runs, 5)
        self.assertEqual(test.pass_rate, 0.6)
        self.assertEqual(test.flakiness, 1.0)

    def test_pass_fail_pass_is_flaky_not_regression(self):
        runs = [_suite(_case("t")), _suite(_case("t", "fail")), _suite(_case("t"))]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.6667)

    def test_flakiness_is_fraction_of_transitions(self):
        outcomes = [None, None, "fail", "fail", None]
        runs = [_suite(_case("t", o)) for o in outcomes]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.flakiness, 0.5)

    def test_test_appearing_in_some_runs_only(self):
        runs = [_suite(_case("a")), _suite(_case("a"), _case("b", "fail"))]
        tests = _by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.mod.a"].executed_runs, 2)
        self.assertEqual(tests["pkg.mod.b"].executed_runs, 1)
        self.assertEqual(tests["pkg.mod.b"].classification, STABLE_FAIL)


class TestSkipped(unittest.TestCase):
    def test_skipped_runs_do_not_count_towards_pass_rate(self):
        outcomes = [None, "skip", "fail", "skip"]
        runs = [_suite(_case("t", o)) for o in outcomes]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skipped_durations_are_ignored_for_p95(self):
        runs = [_suite(_case("t", None, "1.0")), _suite(_case("t", "skip", "99"))]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.duration_p95, 1.0)

    def test_only_skipped_tests_are_left_out(self):
        report = analyze_runs([_suite(_case("s", "skip")), _suite(_case("s", "skip"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)


class TestEmptyInput(unittest.TestCase):
    def test_empty_suites_give_empty_report(self):
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>", ""])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())

    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_empty_report_renders(self):
        report = analyze_runs([])
        payload = json.loads(to_json(report))
        self.assertEqual(payload["tests"], [])
        self.assertEqual(set(payload["classifications"]), set(CLASSIFICATIONS))
        self.assertIn("_No executed tests found._", to_markdown(report))


class TestDuration(unittest.TestCase):
    def test_p95_nearest_rank_over_twenty_runs(self):
        runs = [_suite(_case("t", None, str(i))) for i in range(1, 21)]
        test = _by_id(analyze_runs(runs))["pkg.mod.t"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_missing_time_counts_as_zero(self):
        xml = '<testsuites><testsuite><testcase name="t"/></testsuite></testsuites>'
        test = _by_id(analyze_runs([xml]))["t"]
        self.assertEqual(test.duration_p95, 0.0)

    def test_invalid_time_is_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                analyze_runs([_suite(_case("t", None, bad))])


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                _suite(_case("steady"), _case("flip", None), _case("broken", "fail")),
                _suite(_case("steady"), _case("flip", "fail"), _case("broken", "fail")),
                _suite(_case("steady"), _case("flip", None), _case("broken", "fail")),
            ]
        )

    def test_ranking_by_flakiness_then_failures(self):
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.mod.flip", "pkg.mod.broken", "pkg.mod.steady"],
        )

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(analyze_runs(
            [_suite(_case("steady"), _case("flip", None), _case("broken", "fail")),
             _suite(_case("steady"), _case("flip", "fail"), _case("broken", "fail")),
             _suite(_case("steady"), _case("flip", None), _case("broken", "fail"))]
        )))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["classifications"][FLAKY], 1)
        self.assertEqual(payload["classifications"][STABLE_FAIL], 1)
        self.assertEqual(payload["classifications"][STABLE_PASS], 1)
        self.assertEqual(payload["tests"][0]["identifier"], "pkg.mod.flip")
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table_rows_are_ranked(self):
        lines = to_markdown(self.report).splitlines()
        rows = [line for line in lines if line.startswith("| ") and "pkg.mod" in line]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("| 1 | pkg.mod.flip | flaky |"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.mod.broken | stable_fail |"))

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs([_suite(_case("a|b"))])
        self.assertIn("pkg.mod.a\\|b", to_markdown(report))


class TestInputValidation(unittest.TestCase):
    def test_string_instead_of_sequence_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_non_string_report_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs([None])

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites><testsuite>"])

    def test_bom_prefixed_report_is_accepted(self):
        report = analyze_runs([BOM + _suite(_case("t"))])
        self.assertEqual(len(report.tests), 1)

    def test_namespaced_testcases_are_counted(self):
        xml = (
            '<ts:testsuites xmlns:ts="urn:x"><ts:testcase name="n" time="2"/></ts:testsuites>'
        )
        test = _by_id(analyze_runs([xml]))["n"]
        self.assertEqual(test.duration_p95, 2.0)


if __name__ == "__main__":
    unittest.main()
