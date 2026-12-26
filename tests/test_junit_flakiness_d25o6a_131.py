import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_131 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_run_cases,
    ranked,
    render_json,
    render_markdown,
)


def _run(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit document from (name, kind, time) tuples in package ``pkg``.

    ``kind`` is ``pass``, ``fail``, ``error`` or ``skip``.
    """
    parts = []
    for name, kind, time in cases:
        attrs = f'classname="pkg" name="{name}" time="{time}"'
        if kind == "pass":
            parts.append(f"<testcase {attrs}/>")
        elif kind == "fail":
            parts.append(f"<testcase {attrs}><failure/></testcase>")
        elif kind == "error":
            parts.append(f"<testcase {attrs}><error/></testcase>")
        elif kind == "skip":
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
        else:
            raise AssertionError(kind)
    return "<testsuites><testsuite name=\"s\">" + "".join(parts) + "</testsuite></testsuites>"


def _one(report, identifier="pkg.t"):
    matches = [test for test in report.tests if test.identifier == identifier]
    assert len(matches) == 1, matches
    return matches[0]


class TestParseRunCases(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        cases = parse_run_cases(
            _run(("a", "pass", "0.5"), ("b", "fail", "1.25"), ("c", "skip", "0"))
        )
        self.assertEqual(
            cases,
            (
                CaseResult("pkg.a", "passed", 0.5),
                CaseResult("pkg.b", "failed", 1.25),
                CaseResult("pkg.c", "skipped", 0.0),
            ),
        )

    def test_error_child_counts_as_failure(self) -> None:
        cases = parse_run_cases(_run(("e", "error", "2")))
        self.assertEqual(cases[0].status, "failed")

    def test_missing_time_is_zero(self) -> None:
        cases = parse_run_cases('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(cases, (CaseResult("x", "passed", 0.0),))

    def test_empty_and_whitespace_documents_yield_nothing(self) -> None:
        self.assertEqual(parse_run_cases(""), ())
        self.assertEqual(parse_run_cases(" \n\t"), ())
        self.assertEqual(parse_run_cases("<testsuites/>"), ())
        self.assertEqual(parse_run_cases('<testsuite name="empty"></testsuite>'), ())

    def test_doctype_is_rejected(self) -> None:
        xml = '<!DOCTYPE t><testsuite><testcase name="a"/></testsuite>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_run_cases(xml)

    def test_entity_declaration_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaises(ValueError):
            parse_run_cases(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_run_cases("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_run_cases(f'<testsuite><testcase name="a" time="{bad}"/></testsuite>')

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_run_cases(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        runs = [_run(("t", "pass", "1")), _run(("t", "pass", "2")), _run(("t", "pass", "3"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executions, 3)
        self.assertEqual(test.passes, 3)
        self.assertEqual(test.failures, 0)
        self.assertEqual(test.transitions, 0)
        self.assertEqual(test.pass_rate, Fraction(1, 1))
        self.assertEqual(test.duration_p95, 3.0)

    def test_stable_fail(self) -> None:
        runs = [_run(("t", "fail", "1")), _run(("t", "error", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, Fraction(0, 1))
        self.assertEqual(test.failures, 2)

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        test = _one(classify_runs([_run(("t", "fail", "1"))]))
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_newly_regressed_after_passing_history(self) -> None:
        runs = [_run(("t", "pass", "1")), _run(("t", "pass", "1")), _run(("t", "fail", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_flaky_pass_fail_pass(self) -> None:
        runs = [_run(("t", "pass", "1")), _run(("t", "fail", "1")), _run(("t", "pass", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_flaky_fail_then_recovery(self) -> None:
        runs = [_run(("t", "fail", "1")), _run(("t", "pass", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_regression_then_recovery_is_flaky(self) -> None:
        runs = [_run(("t", "pass", "1")), _run(("t", "fail", "1")), _run(("t", "pass", "1")), _run(("t", "fail", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 3)


class TestSkippedAndAggregation(unittest.TestCase):
    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [_run(("t", "skip", "0")), _run(("t", "pass", "2")), _run(("t", "skip", "0"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.appearances, 3)
        self.assertEqual(test.executions, 1)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 1))

    def test_skipped_between_pass_and_fail_does_not_add_transition(self) -> None:
        runs = [_run(("t", "pass", "1")), _run(("t", "skip", "0")), _run(("t", "fail", "1"))]
        test = _one(classify_runs(runs))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_only_skipped_is_skipped_only(self) -> None:
        test = _one(classify_runs([_run(("t", "skip", "0.5")), _run(("t", "skip", "1.5"))]))
        self.assertEqual(test.classification, SKIPPED_ONLY)
        self.assertEqual(test.executions, 0)
        self.assertIsNone(test.pass_rate)
        self.assertEqual(test.skipped, 2)

    def test_test_absent_from_some_runs(self) -> None:
        runs = [_run(("a", "pass", "1")), _run(("b", "fail", "1"))]
        report = classify_runs(runs)
        self.assertEqual(_one(report, "pkg.a").appearances, 1)
        self.assertEqual(_one(report, "pkg.b").classification, STABLE_FAIL)

    def test_duplicate_identifier_in_one_run_is_collapsed(self) -> None:
        run = _run(("t", "pass", "0.5"), ("t", "fail", "0.25"))
        test = _one(classify_runs([run]))
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.appearances, 1)
        self.assertEqual(test.duration_p95, 0.75)

    def test_empty_suite_run_counts_as_run_with_no_tests(self) -> None:
        report = classify_runs(["<testsuites/>", _run(("t", "pass", "1"))])
        self.assertEqual(report.run_count, 2)
        self.assertEqual([test.identifier for test in report.tests], ["pkg.t"])

    def test_all_empty_runs(self) -> None:
        report = classify_runs(["", "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_over_twenty_runs(self) -> None:
        runs = [_run(("t", "pass", str(value))) for value in range(1, 21)]
        self.assertEqual(_one(classify_runs(runs)).duration_p95, 19.0)

    def test_small_sample_uses_maximum(self) -> None:
        runs = [_run(("t", "pass", "0.1")), _run(("t", "pass", "0.2")), _run(("t", "pass", "0.3"))]
        self.assertEqual(_one(classify_runs(runs)).duration_p95, 0.3)


class TestInputValidation(unittest.TestCase):
    def test_no_runs_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])

    def test_string_instead_of_sequence_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")  # type: ignore[arg-type]

    def test_non_string_run_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs([_run(("t", "pass", "1")), None])  # type: ignore[list-item]

    def test_entity_in_any_run_fails_closed(self) -> None:
        bad = '<!ENTITY a "x"><testsuite/>'
        with self.assertRaises(ValueError):
            classify_runs([_run(("t", "pass", "1")), bad])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                _run(("steady", "pass", "1"), ("flip", "pass", "1"), ("broke", "pass", "1")),
                _run(("steady", "pass", "1"), ("flip", "fail", "1"), ("broke", "pass", "1")),
                _run(("steady", "pass", "1"), ("flip", "pass", "1"), ("broke", "fail", "1")),
            ]
        )

    def test_ranking_by_transitions_then_failures_then_identifier(self) -> None:
        order = [test.identifier for test in ranked(self.report)]
        self.assertEqual(order, ["pkg.flip", "pkg.broke", "pkg.steady"])

    def test_ranking_breaks_transition_ties_by_failure_count(self) -> None:
        report = classify_runs(
            [
                _run(("many", "fail", "1"), ("one", "fail", "1")),
                _run(("many", "fail", "1")),
            ]
        )
        self.assertEqual(
            [test.identifier for test in ranked(report)], ["pkg.many", "pkg.one"]
        )

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 3)
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.flip")
        self.assertEqual(first["classification"], FLAKY)
        self.assertEqual(first["transitions"], 2)
        self.assertAlmostEqual(first["pass_rate"], 2 / 3)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table_rows(self) -> None:
        text = render_markdown(self.report)
        self.assertIn("# Flaky test triage (3 runs)", text)
        self.assertIn("| 1 | pkg.flip | flaky | 66.67% | 1 | 2 | 1.000 |", text)
        self.assertIn("| 2 | pkg.broke | newly_regressed | 66.67% | 1 | 1 | 1.000 |", text)
        self.assertIn("| 3 | pkg.steady | stable_pass | 100.00% | 0 | 0 | 1.000 |", text)


if __name__ == "__main__":
    unittest.main()
