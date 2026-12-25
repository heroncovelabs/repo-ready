import json
import unittest

from repo_ready.junit_flakiness_d25o5_119 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestCaseRecord,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _rec(name: str, status: str, duration: float = 1.0) -> TestCaseRecord:
    return TestCaseRecord(identifier=name, status=status, duration=duration)


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(
        cases
    ) + "</testsuite></testsuites>"


PASS_CASE = '<testcase classname="m" name="{name}" time="{time}"/>'
FAIL_CASE = '<testcase classname="m" name="{name}" time="{time}"><failure message="x"/></testcase>'
SKIP_CASE = '<testcase classname="m" name="{name}" time="{time}"><skipped/></testcase>'


def _case(template: str, name: str, time: str = "1.0") -> str:
    return template.format(name=name, time=time)


class TestParseJUnitXml(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _suite(
            _case(PASS_CASE, "a", "0.5"),
            _case(FAIL_CASE, "b", "2"),
            _case(SKIP_CASE, "c"),
        )
        records = parse_junit_xml(xml)
        self.assertEqual(
            [(r.identifier, r.status, r.duration) for r in records],
            [("m.a", PASSED, 0.5), ("m.b", FAILED, 2.0), ("m.c", SKIPPED, 1.0)],
        )

    def test_error_child_counts_as_failure(self) -> None:
        xml = '<testsuite><testcase name="e"><error type="E"/></testcase></testsuite>'
        self.assertEqual(parse_junit_xml(xml)[0].status, FAILED)

    def test_missing_time_is_zero_and_unnamed_case_is_labelled(self) -> None:
        records = parse_junit_xml("<testsuite><testcase/></testsuite>")
        self.assertEqual(records, (TestCaseRecord("<unnamed>", PASSED, 0.0),))

    def test_namespaced_document_is_parsed(self) -> None:
        xml = '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="n"/></ns:testsuites>'
        self.assertEqual([r.identifier for r in parse_junit_xml(xml)], ["n"])

    def test_empty_and_whitespace_input_yield_no_records(self) -> None:
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("  \n\t"), ())

    def test_empty_suites_yield_no_records(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_rejects_doctype_fail_closed(self) -> None:
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declarations_billion_laughs_style(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_external_entity_even_after_bom(self) -> None:
        xml = (
            "\ufeff<!DOCTYPE t [<!ENTITY x SYSTEM 'file:///etc/passwd'>]>"
            "<testsuites><testcase name='&x;'/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'></testsuites>")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_unexpected_root(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<report><testcase name='a'/></report>")

    def test_rejects_invalid_time(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(f'<testsuite><testcase name="a" time="{bad}"/></testsuite>')

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def _by_id(self, report):
        return {t.identifier: t for t in report.tests}

    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            [_rec("ok", PASSED), _rec("bad", FAILED)],
            [_rec("ok", PASSED), _rec("bad", FAILED)],
        ]
        tests = self._by_id(classify_runs(runs))
        self.assertEqual(tests["ok"].classification, STABLE_PASS)
        self.assertEqual(tests["ok"].pass_rate, 1.0)
        self.assertEqual(tests["bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["bad"].pass_rate, 0.0)

    def test_newly_regressed_when_passing_history_then_persistent_failure(self) -> None:
        statuses = [PASSED, PASSED, FAILED, FAILED]
        report = classify_runs([[_rec("t", s)] for s in statuses])
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.pass_rate, 0.5)

    def test_single_failing_run_after_pass_is_newly_regressed(self) -> None:
        report = classify_runs([[_rec("t", PASSED)], [_rec("t", FAILED)]])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_recovery_is_flaky_not_regressed(self) -> None:
        statuses = [PASSED, FAILED, PASSED]
        report = classify_runs([[_rec("t", s)] for s in statuses])
        test = report.tests[0]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.flakiness, 1.0)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)

    def test_failure_then_pass_is_flaky(self) -> None:
        report = classify_runs([[_rec("t", FAILED)], [_rec("t", PASSED)]])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_order_of_runs_matters(self) -> None:
        forward = classify_runs([[_rec("t", PASSED)], [_rec("t", FAILED)]])
        reverse = classify_runs([[_rec("t", FAILED)], [_rec("t", PASSED)]])
        self.assertEqual(forward.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(reverse.tests[0].classification, FLAKY)

    def test_skipped_outcomes_are_excluded_from_rates(self) -> None:
        runs = [
            [_rec("t", PASSED)],
            [_rec("t", SKIPPED)],
            [_rec("t", FAILED)],
        ]
        report = classify_runs(runs)
        test = report.tests[0]
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.skipped_only, ())

    def test_skipped_only_tests_are_reported_separately(self) -> None:
        runs = [[_rec("never", SKIPPED)], [_rec("never", SKIPPED), _rec("ran", PASSED)]]
        report = classify_runs(runs)
        self.assertEqual(report.skipped_only, ("never",))
        self.assertEqual([t.identifier for t in report.tests], ["ran"])

    def test_test_absent_from_some_runs_uses_only_present_runs(self) -> None:
        runs = [[_rec("t", FAILED)], [], [_rec("t", FAILED)]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_duplicate_identifiers_in_one_run_are_merged(self) -> None:
        run = [_rec("t", PASSED, 1.0), _rec("t", FAILED, 2.0)]
        test = classify_runs([run]).tests[0]
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.passed, 0)
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[_rec("t", PASSED, d)] for d in durations]
        runs.append([_rec("t", SKIPPED, 999.0)])  # ignored
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_single_run(self) -> None:
        self.assertEqual(classify_runs([[_rec("t", PASSED, 3.5)]]).tests[0].duration_p95, 3.5)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_runs_with_empty_suites_only(self) -> None:
        report = classify_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            [_rec("steady_fail", FAILED), _rec("flip", PASSED), _rec("zflip", PASSED), _rec("aa", PASSED)],
            [_rec("steady_fail", FAILED), _rec("flip", FAILED), _rec("zflip", FAILED), _rec("aa", PASSED)],
            [_rec("steady_fail", FAILED), _rec("flip", PASSED), _rec("zflip", FAILED), _rec("aa", PASSED)],
        ]
        ids = [t.identifier for t in classify_runs(runs).tests]
        self.assertEqual(ids, ["flip", "zflip", "steady_fail", "aa"])


class TestAnalyzeAndRender(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            _suite(_case(PASS_CASE, "stable"), _case(PASS_CASE, "flip", "2.0"), _case(SKIP_CASE, "skip")),
            _suite(_case(PASS_CASE, "stable"), _case(FAIL_CASE, "flip", "1.0"), _case(SKIP_CASE, "skip")),
            _suite(_case(PASS_CASE, "stable"), _case(PASS_CASE, "flip", "3.0"), _case(SKIP_CASE, "skip")),
        ]

    def test_analyze_end_to_end(self) -> None:
        report = analyze_junit_runs(self.docs)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.skipped_only, ("m.skip",))
        flip = report.tests[0]
        self.assertEqual(flip.identifier, "m.flip")
        self.assertEqual(flip.classification, FLAKY)
        self.assertEqual(flip.duration_p95, 3.0)

    def test_analyze_propagates_rejection(self) -> None:
        with self.assertRaises(ValueError):
            analyze_junit_runs(self.docs + ["<!DOCTYPE x><testsuites/>"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.docs)
        first = to_json(report)
        self.assertEqual(first, to_json(analyze_junit_runs(self.docs)))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual([t["rank"] for t in payload["tests"]], [1, 2])
        self.assertEqual(payload["tests"][0]["identifier"], "m.flip")
        self.assertEqual(list(payload["tests"][0].keys()), sorted(payload["tests"][0].keys()))

    def test_markdown_table_ranked_with_skipped_section(self) -> None:
        md = to_markdown(analyze_junit_runs(self.docs))
        lines = md.splitlines()
        self.assertIn("Runs analysed: 3", lines)
        rows = [line for line in lines if line.startswith("| ") and "m." in line]
        self.assertTrue(rows[0].startswith("| 1 | m.flip | flaky |"))
        self.assertTrue(rows[1].startswith("| 2 | m.stable | stable_pass |"))
        self.assertIn("## Skipped only", lines)
        self.assertIn("- m.skip", lines)

    def test_markdown_escapes_pipes_and_newlines(self) -> None:
        report = classify_runs([[_rec("a|b\nc", PASSED)]])
        md = to_markdown(report)
        self.assertIn("a\\|b c", md)

    def test_markdown_for_empty_report(self) -> None:
        md = to_markdown(classify_runs([]))
        self.assertIn("Runs analysed: 0", md)
        self.assertNotIn("Skipped only", md)


if __name__ == "__main__":
    unittest.main()
