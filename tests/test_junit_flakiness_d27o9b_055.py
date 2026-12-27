"""Unit tests for repo_ready.junit_flakiness_d27o9b_055."""

from __future__ import annotations

import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_055 import (
    FLAKY,
    NEWLY_REGRESSED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    classify_runs,
    p95,
    parse_junit_run,
)

ENTITY_DOC = (
    '<!DOCTYPE testsuites [<!ENTITY boom "x">]>'
    '<testsuites><testsuite name="s"><testcase classname="c" name="t" time="1"/>'
    "</testsuite></testsuites>"
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str, time: str = "0.0") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><skipped/></testcase>'


def run_of(**outcomes: str) -> str:
    """Build a run where each name maps to 'p', 'f', or 's'."""
    cases = []
    for name, code in outcomes.items():
        cases.append({"p": ok, "f": bad, "s": skip}[code](name))
    return suite(*cases)


def classification(report, name: str) -> str:
    matches = [t for t in report.tests if t.identifier == f"pkg.mod.{name}"]
    assert len(matches) == 1, name
    return matches[0].classification


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_is_refused_by_parser(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(ENTITY_DOC)

    def test_doctype_bytes_utf8_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(ENTITY_DOC.encode("utf-8"))

    def test_doctype_utf16_with_bom_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(ENTITY_DOC.encode("utf-16"))

    def test_doctype_utf16_le_without_bom_refused(self) -> None:
        # No BOM: a text search over bytes or UTF-8 text cannot see "<!DOCTYPE";
        # only the parser's own encoding detection recognises it.
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(ENTITY_DOC.encode("utf-16-le"))

    def test_doctype_utf16_be_without_bom_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(ENTITY_DOC.encode("utf-16-be"))

    def test_doctype_as_text_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("\ufeff" + ENTITY_DOC)

    def test_doctype_after_comment_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run("<!-- hi --><!DOCTYPE testsuites><testsuites/>")

    def test_malformed_xml_rejected_without_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML"):
            parse_junit_run("<testsuites><testcase name='secret-token'")

    def test_non_text_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]

    def test_plain_report_accepted_in_utf16_without_bom(self) -> None:
        cases = parse_junit_run(suite(ok("a")).encode("utf-16-le"))
        self.assertEqual(cases, (CaseRun("pkg.mod.a", "pass", 1.0),))


class TestParseRun(unittest.TestCase):
    def test_outcomes_in_report_order(self) -> None:
        cases = parse_junit_run(suite(ok("a", "0.5"), bad("b", "2"), skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("pkg.mod.a", "pass", 0.5), ("pkg.mod.b", "fail", 2.0), ("pkg.mod.c", "skip", 0.0)],
        )

    def test_error_child_is_failure(self) -> None:
        xml = suite('<testcase classname="c" name="e"><error type="E"/></testcase>')
        self.assertEqual(parse_junit_run(xml)[0].status, "fail")

    def test_invalid_time_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(suite(ok("a", "nan")))
        with self.assertRaises(ValueError):
            parse_junit_run(suite(ok("a", "-1")))
        with self.assertRaises(ValueError):
            parse_junit_run(suite(ok("a", "soon")))

    def test_missing_time_has_no_duration(self) -> None:
        cases = parse_junit_run(suite('<testcase classname="c" name="n"/>'))
        self.assertIsNone(cases[0].duration)


class TestTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="p"), run_of(a="p")])
        self.assertEqual(classification(report, "a"), STABLE_PASS)

    def test_always_failing_is_stable_fail(self) -> None:
        report = classify_runs([run_of(a="f"), run_of(a="f")])
        self.assertEqual(classification(report, "a"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="p"), run_of(a="f")])
        self.assertEqual(classification(report, "a"), NEWLY_REGRESSED)

    def test_pass_fail_pass_is_flaky(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="f"), run_of(a="p")])
        self.assertEqual(classification(report, "a"), FLAKY)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        report = classify_runs([run_of(a="f"), run_of(a="p")])
        self.assertEqual(classification(report, "a"), FLAKY)

    def test_regression_then_recovery_then_failure_is_flaky(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="f"), run_of(a="p"), run_of(a="f")])
        self.assertEqual(classification(report, "a"), FLAKY)

    def test_test_absent_from_some_runs_uses_observed_runs_only(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(b="f"), run_of(a="f")])
        self.assertEqual(classification(report, "a"), NEWLY_REGRESSED)
        self.assertEqual(classification(report, "b"), STABLE_FAIL)
        a = next(t for t in report.tests if t.identifier == "pkg.mod.a")
        self.assertEqual(a.runs_observed, 2)
        self.assertEqual(report.runs, 3)

    def test_exact_pass_rate_and_flip_rate(self) -> None:
        report = classify_runs(
            [run_of(a="p"), run_of(a="f"), run_of(a="p"), run_of(a="p"), run_of(a="f"), run_of(a="p")]
        )
        test = report.tests[0]
        self.assertEqual(test.passed, 4)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flip_rate, Fraction(4, 5))
        self.assertEqual(test.to_dict()["pass_rate"], "2/3")

    def test_duration_p95_over_observed_runs(self) -> None:
        runs = [suite(ok("a", str(t / 10))) for t in range(1, 21)]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 1.9)


class TestSkipped(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_pass_or_fail(self) -> None:
        report = classify_runs([run_of(a="f"), run_of(a="s"), run_of(a="f")])
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual((test.passed, test.failed, test.skipped), (0, 2, 1))
        self.assertEqual(test.pass_rate, Fraction(0, 2))

    def test_skip_between_pass_and_fail_still_regressed(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="s"), run_of(a="f")])
        self.assertEqual(classification(report, "a"), NEWLY_REGRESSED)

    def test_skipped_only_test_is_not_classified(self) -> None:
        report = classify_runs([run_of(a="s"), run_of(a="s")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.mod.a",))
        self.assertEqual(report.counts()[SKIPPED_ONLY], 1)

    def test_skip_only_duration_excluded_from_p95(self) -> None:
        report = classify_runs([run_of(a="p"), run_of(a="s")])
        self.assertEqual(report.tests[0].duration_p95, 1.0)


class TestEmptySuites(unittest.TestCase):
    def test_empty_string_and_bytes_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run(" \n"), ())
        self.assertEqual(parse_junit_run(b""), ())

    def test_suite_without_testcases(self) -> None:
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="x"/></testsuites>'), ())

    def test_no_runs_gives_empty_report(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts()[STABLE_PASS], 0)

    def test_empty_runs_count_as_runs_without_tests(self) -> None:
        report = classify_runs(["", suite(), run_of(a="p")])
        self.assertEqual(report.runs, 3)
        self.assertEqual(report.tests[0].runs_observed, 1)

    def test_p95_empty_is_none(self) -> None:
        self.assertIsNone(p95([]))

    def test_p95_nearest_rank(self) -> None:
        self.assertEqual(p95([1.0]), 1.0)
        self.assertEqual(p95([3.0, 1.0, 2.0]), 3.0)


class TestOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                run_of(a="p", b="p", c="f", d="p", e="s"),
                run_of(a="f", b="p", c="f", d="p", e="s"),
                run_of(a="p", b="f", c="f", d="f", e="s"),
            ]
        )

    def test_ranking_by_flip_rate_then_failures_then_name(self) -> None:
        self.assertEqual(
            [t.identifier for t in self.report.tests],
            ["pkg.mod.a", "pkg.mod.b", "pkg.mod.d", "pkg.mod.c"],
        )
        self.assertEqual(
            [t.classification for t in self.report.tests],
            [FLAKY, NEWLY_REGRESSED, NEWLY_REGRESSED, STABLE_FAIL],
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = self.report.to_json()
        self.assertEqual(text, classify_runs(self.report_runs()).to_json())
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["counts"][NEWLY_REGRESSED], 2)
        self.assertEqual(data["skipped_only"], ["pkg.mod.e"])
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["flip_rate_value"], 1.0)

    def test_markdown_table_rows_in_rank_order(self) -> None:
        lines = self.report.to_markdown().splitlines()
        rows = [line for line in lines if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | pkg.mod.a | flaky |", rows[0])
        self.assertIn("| 4 | pkg.mod.c | stable_fail |", rows[3])
        self.assertIn("pkg.mod.e", self.report.to_markdown())

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([suite(ok("a|b"))])
        self.assertIn("pkg.mod.a\\|b", report.to_markdown())

    def report_runs(self) -> list[str]:
        return [
            run_of(a="p", b="p", c="f", d="p", e="s"),
            run_of(a="f", b="p", c="f", d="p", e="s"),
            run_of(a="p", b="f", c="f", d="f", e="s"),
        ]


if __name__ == "__main__":
    unittest.main()
