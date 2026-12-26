import json
import unittest

from repo_ready.junit_flakiness_d26o8b_182 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    parse_junit_runs,
    to_dict,
    to_json,
    to_markdown,
)


def case(identifier: str, status: str, duration: float = 1.0) -> CaseResult:
    return CaseResult(identifier, status, duration)


def only(report, identifier):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = (
            '<testsuites><testsuite name="s">'
            '<testcase classname="C" name="ok" time="0.5"/>'
            '<testcase classname="C" name="bad" time="1.25"><failure/></testcase>'
            '<testcase classname="C" name="err"><error/></testcase>'
            '<testcase classname="C" name="skip" time="2"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("C.ok", "passed", 0.5),
                CaseResult("C.bad", "failed", 1.25),
                CaseResult("C.err", "failed", 0.0),
                CaseResult("C.skip", "skipped", 2.0),
            ),
        )

    def test_empty_and_whitespace_input(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(" \n\t"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_entity_and_doctype_rejected(self) -> None:
        bomb = (
            '<!DOCTYPE t [<!ENTITY a "x">]>'
            "<testsuite><testcase name='&a;'/></testsuite>"
        )
        entity_only = '<!ENTITY a "x"><testsuite/>'
        for text in (bomb, entity_only):
            with self.assertRaises(ValueError):
                parse_junit_run(text)

    def test_malformed_xml_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_bad_time_attribute_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_wrong_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestParseJunitRuns(unittest.TestCase):
    def test_parses_each_run_in_order(self) -> None:
        first = '<testsuite><testcase name="a"/></testsuite>'
        second = '<testsuite><testcase name="a"><failure/></testcase></testsuite>'
        self.assertEqual(
            parse_junit_runs([first, second]),
            (
                (CaseResult("a", "passed", 0.0),),
                (CaseResult("a", "failed", 0.0),),
            ),
        )

    def test_empty_sequence_and_empty_report(self) -> None:
        self.assertEqual(parse_junit_runs([]), ())
        self.assertEqual(parse_junit_runs(["<testsuites/>"]), ((),))

    def test_entity_rejected_in_any_run(self) -> None:
        good = '<testsuite><testcase name="a"/></testsuite>'
        bad = '<!DOCTYPE t [<!ENTITY a "x">]><testsuite/>'
        with self.assertRaises(ValueError):
            parse_junit_runs([good, bad])

    def test_invalid_container_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_runs([b"<testsuite/>"])  # type: ignore[list-item]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            [case("a", "passed"), case("b", "failed")],
            [case("a", "passed"), case("b", "failed")],
        ]
        report = classify_runs(runs)
        self.assertEqual(report.run_count, 2)
        a = only(report, "a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.executed, a.passed, a.failed, a.transitions), (2, 2, 0, 0))
        self.assertEqual(a.pass_rate, 1.0)
        b = only(report, "b")
        self.assertEqual(b.classification, STABLE_FAIL)
        self.assertEqual(b.pass_rate, 0.0)

    def test_newly_regressed_pass_then_fail(self) -> None:
        runs = [[case("a", "passed")], [case("a", "passed")], [case("a", "failed")]]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.transitions, 1)
        self.assertAlmostEqual(a.pass_rate, 2 / 3)

    def test_fail_then_pass_is_flaky(self) -> None:
        runs = [[case("a", "failed")], [case("a", "passed")]]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual(a.transitions, 1)

    def test_alternating_is_flaky_with_exact_transitions(self) -> None:
        statuses = ["passed", "failed", "passed", "passed", "failed"]
        runs = [[case("a", s)] for s in statuses]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual(a.transitions, 3)
        self.assertEqual((a.passed, a.failed), (3, 2))
        self.assertEqual(a.pass_rate, 0.6)

    def test_regression_then_recovery_is_flaky(self) -> None:
        runs = [[case("a", "passed")], [case("a", "failed")], [case("a", "passed")]]
        self.assertEqual(only(classify_runs(runs), "a").classification, FLAKY)

    def test_skipped_runs_do_not_count(self) -> None:
        runs = [
            [case("a", "skipped")],
            [case("a", "passed")],
            [case("a", "skipped")],
            [case("a", "passed")],
        ]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.executed, a.skipped, a.passed), (2, 2, 2))
        self.assertEqual(a.transitions, 0)

    def test_skipped_only_test_is_omitted(self) -> None:
        runs = [[case("a", "skipped")], [case("a", "skipped")]]
        report = classify_runs(runs)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)

    def test_absent_runs_are_not_executions(self) -> None:
        runs = [[case("a", "failed")], [], [case("a", "passed")]]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, FLAKY)
        self.assertEqual(a.executed, 2)

    def test_duplicate_case_in_one_run_takes_worst_status(self) -> None:
        runs = [[case("a", "passed", 1.0), case("a", "failed", 2.0)]]
        a = only(classify_runs(runs), "a")
        self.assertEqual(a.classification, STABLE_FAIL)
        self.assertEqual(a.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [float(d) for d in range(1, 21)]
        runs = [[case("a", "passed", d)] for d in durations]
        self.assertEqual(only(classify_runs(runs), "a").duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))
        report = classify_runs([[], []])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("abc")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([{"a": 1}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            classify_runs([[("a", "passed", 1.0)]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs([[case("a", "weird")]])
        with self.assertRaises(ValueError):
            classify_runs([[case("a", "passed", -1.0)]])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                [case("z.flaky", "passed"), case("a.stable", "passed"), case("m", "failed")],
                [case("z.flaky", "failed"), case("a.stable", "passed"), case("m", "failed")],
                [case("z.flaky", "passed"), case("a.stable", "passed"), case("m", "failed")],
            ]
        )

    def test_dict_sorted_by_identifier_with_counts(self) -> None:
        data = to_dict(self.report)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["a.stable", "m", "z.flaky"])
        self.assertEqual(
            data["counts"],
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 0},
        )

    def test_json_is_deterministic_and_parses(self) -> None:
        text = to_json(self.report)
        self.assertEqual(text, to_json(self.report))
        self.assertEqual(json.loads(text)["run_count"], 3)

    def test_markdown_ranked_by_flakiness_then_failures(self) -> None:
        lines = to_markdown(self.report).splitlines()
        rows = [line for line in lines if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | z.flaky | flaky |", rows[0])
        self.assertIn("| 2 | m | stable_fail |", rows[1])
        self.assertIn("| 3 | a.stable | stable_pass |", rows[2])

    def test_markdown_empty_report(self) -> None:
        text = to_markdown(classify_runs([]))
        self.assertIn("(no executed tests)", text)


if __name__ == "__main__":
    unittest.main()
