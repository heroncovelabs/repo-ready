import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_137 import (
    FAILED,
    FLAKY,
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


def _report(cases: dict[str, tuple[str, float]]) -> str:
    """Build a JUnit report from ``{name: (status, seconds)}``."""
    body = []
    for name, (status, seconds) in cases.items():
        child = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}[status]
        body.append(
            f'<testcase classname="pkg" name="{name}" time="{seconds}">{child}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _runs(*reports: str):
    return [parse_junit_xml(report) for report in reports]


class TestParseJunitXml(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="m.A" name="ok" time="0.5"/>
            <testcase classname="m.A" name="bad" time="1.25"><failure/></testcase>
            <testcase classname="m.A" name="err"><error/></testcase>
            <testcase name="skip" time="0"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("m.A.ok", PASSED, 0.5),
                CaseResult("m.A.bad", FAILED, 1.25),
                CaseResult("m.A.err", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_and_input(self) -> None:
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'),
            (),
        )

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><t>&x;</t>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- c --></testsuites><!ENTITY x "y">',
            '<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_xml_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites>")
        with self.assertRaisesRegex(ValueError, "non-numeric"):
            parse_junit_xml('<testcase name="t" time="abc"/>')
        with self.assertRaisesRegex(ValueError, "non-negative"):
            parse_junit_xml('<testcase name="t" time="-1"/>')

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = _runs(
            _report({"stable": (PASSED, 1), "broken": (FAILED, 1),
                     "regress": (PASSED, 1), "flaky": (PASSED, 1),
                     "fixed": (FAILED, 1)}),
            _report({"stable": (PASSED, 2), "broken": (FAILED, 2),
                     "regress": (PASSED, 2), "flaky": (FAILED, 2),
                     "fixed": (PASSED, 2)}),
            _report({"stable": (PASSED, 3), "broken": (FAILED, 3),
                     "regress": (FAILED, 3), "flaky": (PASSED, 3),
                     "fixed": (PASSED, 3)}),
        )
        report = classify_runs(runs)
        by_name = {test.identifier: test for test in report.tests}
        self.assertEqual(by_name["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_name["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_name["pkg.flaky"].classification, FLAKY)
        self.assertEqual(by_name["pkg.fixed"].classification, FLAKY)

        flaky = by_name["pkg.flaky"]
        self.assertEqual((flaky.passed, flaky.failed, flaky.flips), (2, 1, 2))
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(flaky.duration_p95, 3.0)
        self.assertEqual(by_name["pkg.regress"].flips, 1)

        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flaky", "pkg.fixed", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_regression_needs_trailing_failures(self) -> None:
        runs = _runs(
            _report({"t": (PASSED, 1)}),
            _report({"t": (PASSED, 1)}),
            _report({"t": (FAILED, 1)}),
            _report({"t": (FAILED, 1)}),
        )
        self.assertEqual(classify_runs(runs).tests[0].classification, NEWLY_REGRESSED)

    def test_skipped_outcomes_are_ignored_for_classification(self) -> None:
        runs = _runs(
            _report({"t": (PASSED, 1), "never": (SKIPPED, 0)}),
            _report({"t": (SKIPPED, 0), "never": (SKIPPED, 0)}),
            _report({"t": (PASSED, 5)}),
        )
        report = classify_runs(runs)
        self.assertEqual(report.skipped, ("pkg.never",))
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.duration_p95, 5.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        for runs in ([], _runs("", "<testsuites/>")):
            with self.subTest(runs=runs):
                report = classify_runs(runs)
                self.assertEqual((report.tests, report.skipped), ((), ()))
                self.assertEqual(json.loads(render_json(report)), {"skipped": [], "tests": []})


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            _runs(
                _report({"a|b": (PASSED, 0.5), "z": (FAILED, 1), "s": (SKIPPED, 0)}),
                _report({"a|b": (FAILED, 0.25), "z": (FAILED, 2), "s": (SKIPPED, 0)}),
            )
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")
        payload = json.loads(text)
        self.assertEqual(payload["skipped"], ["pkg.s"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.5,
                "failed": 1,
                "flips": 1,
                "identifier": "pkg.a|b",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.z")
        self.assertEqual(payload["tests"][1]["pass_rate"], "0/1")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.a\\|b | newly_regressed | 1 | 1 | 1 | 0 | 1/2 (50.00%) | 0.500 |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | pkg.z | stable_fail | 0 | 0 | 2 | 0 | 0/1 (0.00%) | 2.000 |",
        )
        self.assertEqual(lines[-1], "Skipped in every run: pkg.s")


if __name__ == "__main__":
    unittest.main()
