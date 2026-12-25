import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_023 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, status: str = PASSED, duration: float = 0.0) -> str:
    """Build one ``<testcase>`` element for a test report."""
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[status]
    return f'<testcase classname="pkg" name="{name}" time="{duration}">{body}</testcase>'


def report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def run_reports(*reports: str) -> tuple:
    return classify_runs([parse_junit_xml(text) for text in reports])


class TestParse(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        text = report(
            case("ok", PASSED, 0.5),
            case("bad", FAILED, 1.25),
            case("skip", SKIPPED),
            '<testcase classname="pkg" name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(text),
            (
                CaseResult("pkg.ok", PASSED, 0.5),
                CaseResult("pkg.bad", FAILED, 1.25),
                CaseResult("pkg.skip", SKIPPED, 0.0),
                CaseResult("pkg.err", FAILED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespace(self) -> None:
        text = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(text), (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_runs([(), ()]), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY a "x">]><testsuites>&a;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY a "x"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for text in ("", "  ", "<testsuites>", "<html/>", report('<testcase name="t" time="x"/>')):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    parse_junit_xml(text)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        results = run_reports(
            report(case("stable"), case("broken", FAILED), case("regress"), case("flip")),
            report(case("stable"), case("broken", FAILED), case("regress"), case("flip", FAILED)),
            report(case("stable"), case("broken", FAILED), case("regress", FAILED), case("flip")),
        )
        by_id = {result.identifier: result for result in results}
        self.assertEqual(by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg.flip"].transitions, 2)
        self.assertEqual(by_id["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.regress"].history, (PASSED, PASSED, FAILED))
        self.assertEqual(
            [result.identifier for result in results],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_recovered_test_is_flaky(self) -> None:
        (result,) = run_reports(report(case("t", FAILED)), report(case("t")))
        self.assertEqual(result.classification, FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        results = run_reports(
            report(case("t"), case("never", SKIPPED)),
            report(case("t", SKIPPED), case("never", SKIPPED)),
            report(case("never", SKIPPED)),
            report(case("t", FAILED, 2.0), case("never", SKIPPED)),
        )
        (result,) = results
        self.assertEqual(result.history, (PASSED, SKIPPED, MISSING, FAILED))
        self.assertEqual(result.classification, NEWLY_REGRESSED)
        self.assertEqual((result.passed, result.failed, result.skipped), (1, 1, 1))
        self.assertEqual(result.pass_rate, Fraction(1, 2))
        self.assertEqual(result.transitions, 1)

    def test_duplicate_cases_in_one_run_keep_worst(self) -> None:
        (result,) = run_reports(report(case("t", PASSED, 1.0), case("t", FAILED, 0.5)))
        self.assertEqual(result.classification, STABLE_FAIL)
        self.assertEqual(result.duration_p95, 1.0)

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [report(case("t", PASSED, float(seconds))) for seconds in range(1, 21)]
        reports.append(report(case("t", SKIPPED, 999.0)))
        (result,) = run_reports(*reports)
        self.assertEqual(result.duration_p95, 19.0)
        (single,) = run_reports(report(case("t", PASSED, 0.25)))
        self.assertEqual(single.duration_p95, 0.25)


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.results = run_reports(
            report(case("a|b"), case("z", FAILED, 0.1)),
            report(case("a|b", FAILED), case("z", FAILED, 0.3)),
        )

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(self.results)
        self.assertEqual(text, render_json(self.results))
        payload = json.loads(text)
        self.assertEqual([test["identifier"] for test in payload["tests"]], ["pkg.a|b", "pkg.z"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][1]["duration_p95"], 0.3)
        self.assertEqual(list(payload["tests"][0]), sorted(payload["tests"][0]))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.results).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.a\\|b | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 1 | 0.000 |"
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.z | stable_fail | 0/1 (0.00%) | 0 | 2 | 0 | 0 | 0.300 |"
        )

    def test_empty_report(self) -> None:
        self.assertEqual(render_json(()), '{\n  "tests": []\n}\n')
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
