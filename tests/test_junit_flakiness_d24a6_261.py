import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_261 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    UnsafeXMLError,
    classify_junit_reports,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def case(name: str, status: str, time: float = 0.0) -> str:
    """Return a ``<testcase>`` element with the given outcome."""
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[status]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def report(*cases: str) -> str:
    """Wrap test cases in a ``<testsuites>`` document."""
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def by_id(report_obj):
    return {h.identifier: h for h in report_obj.tests}


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = report(
            case("a", PASSED, 1.5),
            '<testcase classname="pkg" name="b"><error/></testcase>',
            case("c", SKIPPED),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.a", PASSED, 1.5),
                CaseResult("pkg.b", FAILED, 0.0),
                CaseResult("pkg.c", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, 2.0),))

    def test_duplicate_cases_merge_failure_first(self) -> None:
        xml = report(case("a", PASSED, 1), case("a", FAILED, 2))
        self.assertEqual(parse_junit_run(xml), (CaseResult("pkg.a", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        for bad in ("<testsuites>", "<html/>", "", report(case("a", PASSED, -1))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_run(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(case("steady", PASSED, 1), case("broken", FAILED), case("regress", PASSED),
                   case("flip", PASSED), case("recovered", FAILED)),
            report(case("steady", PASSED, 3), case("broken", FAILED), case("regress", PASSED),
                   case("flip", FAILED), case("recovered", PASSED)),
            report(case("steady", PASSED, 2), case("broken", FAILED), case("regress", FAILED),
                   case("flip", PASSED), case("recovered", PASSED)),
            report(case("steady", PASSED, 4), case("broken", FAILED), case("regress", FAILED),
                   case("flip", FAILED), case("recovered", PASSED)),
        ]
        histories = by_id(classify_junit_reports(runs))

        self.assertEqual(histories["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(histories["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(histories["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(histories["pkg.flip"].classification, FLAKY)
        self.assertEqual(histories["pkg.recovered"].classification, FLAKY)

        self.assertEqual(histories["pkg.flip"].flips, 3)
        self.assertEqual(histories["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(histories["pkg.recovered"].pass_rate, Fraction(3, 4))
        self.assertEqual(histories["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(histories["pkg.steady"].duration_p95, 4.0)

    def test_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(d))] for d in range(1, 21)]
        # ceil(0.95 * 20) = 19th smallest value.
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)

    def test_skipped_and_missing_runs_are_not_executions(self) -> None:
        runs = [
            [CaseResult("t", PASSED, 1.0), CaseResult("ghost", SKIPPED, 0.0)],
            [CaseResult("t", SKIPPED, 0.0), CaseResult("ghost", SKIPPED, 0.0)],
            [],
            [CaseResult("t", FAILED, 9.0)],
        ]
        result = classify_runs(runs)
        (history,) = result.tests
        self.assertEqual(history.outcomes, (PASSED, SKIPPED, None, FAILED))
        self.assertEqual(history.classification, NEWLY_REGRESSED)
        self.assertEqual((history.passed, history.failed, history.skipped), (1, 1, 1))
        self.assertEqual(history.pass_rate, Fraction(1, 2))
        self.assertEqual(history.duration_p95, 9.0)
        self.assertEqual(result.never_executed, ("ghost",))

    def test_empty_inputs(self) -> None:
        for runs in ([], [report(), "<testsuites/>"]):
            with self.subTest(runs=runs):
                result = classify_junit_reports(runs)
                self.assertEqual(result.tests, ())
                self.assertEqual(result.never_executed, ())
        self.assertIn("_no executed tests_", render_markdown(classify_runs([])))

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        runs = [
            [CaseResult("b", FAILED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", PASSED, 0)],
            [CaseResult("b", FAILED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", FAILED, 0)],
            [CaseResult("b", PASSED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", PASSED, 0)],
        ]
        order = [h.identifier for h in classify_runs(runs).tests]
        self.assertEqual(order, ["f", "b", "a", "z"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(case("a|b", PASSED, 0.5), case("x", PASSED), case("s", SKIPPED)),
            report(case("a|b", FAILED, 0.25), case("x", PASSED), case("s", SKIPPED)),
            report(case("a|b", PASSED, 1), case("x", PASSED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_junit_reports(self.runs))
        second = render_json(classify_junit_reports(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["never_executed"], ["pkg.s"])
        top = payload["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(top["identifier"], "pkg.a|b")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], "2/3")
        self.assertEqual(top["outcomes"], [PASSED, FAILED, PASSED])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_junit_reports(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.a\\|b | flaky | 2/3 | 2 | 1 | 0 | 2 | 1.000 |"
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.x | stable_pass | 1/1 | 3 | 0 | 0 | 0 | 0.000 |"
        )
        self.assertIn("Never executed: `pkg.s`", markdown)


if __name__ == "__main__":
    unittest.main()
