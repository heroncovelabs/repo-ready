import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_031 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestOutcome,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    inner = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{inner}</testcase>'


class TestParseJunitXml(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("a", PASSED, "0.5"),
            _case("b", FAILED, "2"),
            _case("c", SKIPPED, "bogus"),
            '<testcase name="d"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestOutcome("pkg.T::a", PASSED, 0.5),
                TestOutcome("pkg.T::b", FAILED, 2.0),
                TestOutcome("pkg.T::c", SKIPPED, 0.0),
                TestOutcome("d", FAILED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_nested_suites(self) -> None:
        xml = '<testsuite><testsuite>' + _case("x") + "</testsuite></testsuite>"
        self.assertEqual(parse_junit_xml(xml.encode()), [TestOutcome("pkg.T::x", PASSED, 1.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "x">]><testsuites>&a;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY a "x"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_entity_payloads_hidden_by_utf16(self) -> None:
        payload = (
            '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE t [<!ENTITY a "x">]>'
            '<testsuites><testcase name="&a;"/></testsuites>'
        )
        for encoding in ("utf-16", "utf-16-le", "utf-32-be"):
            with self.subTest(encoding=encoding), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload.encode(encoding))

    def test_rejects_malformed_xml_and_wrong_root(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<html/>")


class TestClassifyRuns(unittest.TestCase):
    def _runs(self, histories: dict[str, list[str]]) -> list[list[TestOutcome]]:
        length = max(len(h) for h in histories.values())
        return [
            [TestOutcome(t, h[i], float(i + 1)) for t, h in histories.items() if i < len(h)]
            for i in range(length)
        ]

    def test_multi_run_transitions(self) -> None:
        report = classify_runs(
            self._runs(
                {
                    "pass": [PASSED, PASSED, PASSED],
                    "fail": [FAILED, FAILED, FAILED],
                    "regressed": [PASSED, PASSED, FAILED],
                    "flaky": [PASSED, FAILED, PASSED],
                    "recovered": [FAILED, PASSED, PASSED],
                }
            )
        )
        by_id = {s.test_id: s for s in report.tests}
        self.assertEqual(by_id["pass"].status, STABLE_PASS)
        self.assertEqual(by_id["fail"].status, STABLE_FAIL)
        self.assertEqual(by_id["regressed"].status, NEWLY_REGRESSED)
        self.assertEqual(by_id["flaky"].status, FLAKY)
        self.assertEqual(by_id["recovered"].status, FLAKY)
        self.assertEqual(by_id["flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["flaky"].flakiness, Fraction(1))
        self.assertEqual(by_id["regressed"].flakiness, Fraction(1, 2))
        self.assertEqual(
            [s.test_id for s in report.tests],
            ["flaky", "recovered", "regressed", "fail", "pass"],
        )

    def test_skipped_outcomes_are_not_executions(self) -> None:
        report = classify_runs(
            self._runs(
                {
                    "sometimes_skipped": [PASSED, SKIPPED, FAILED],
                    "always_skipped": [SKIPPED, SKIPPED],
                }
            )
        )
        (summary,) = report.tests
        self.assertEqual(summary.status, NEWLY_REGRESSED)
        self.assertEqual((summary.passes, summary.failures, summary.skips), (1, 1, 1))
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(summary.duration_p95, 3.0)
        self.assertEqual(report.skipped_only, ("always_skipped",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestOutcome("t", PASSED, float(d))] for d in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)

    def test_no_runs_or_empty_runs(self) -> None:
        for runs in ([], [[], []]):
            report = classify_runs(runs)
            self.assertEqual(report.tests, ())
            self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    def _report(self):
        runs = [
            parse_junit_xml(_report(_case("ok"), _case("flip", PASSED), _case("skip", SKIPPED))),
            parse_junit_xml(_report(_case("flip", FAILED), _case("ok"), _case("skip", SKIPPED))),
        ]
        return classify_runs(runs)

    def test_json_is_deterministic_and_ranked(self) -> None:
        text = render_json(self._report())
        self.assertEqual(text, render_json(self._report()))
        data = json.loads(text)
        self.assertEqual(data["run_count"], 2)
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T::flip", "pkg.T::ok"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["status"], NEWLY_REGRESSED)
        self.assertEqual(data["skipped_only"], ["pkg.T::skip"])
        self.assertEqual(data["status_counts"][STABLE_PASS], 1)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        text = render_markdown(self._report())
        self.assertIn("| 1 | `pkg.T::flip` | newly_regressed | 50.00% | 1/2 | 1 |", text)
        self.assertIn("| 2 | `pkg.T::ok` | stable_pass | 100.00% | 2/2 | 0 |", text)
        self.assertIn("- `pkg.T::skip`", text)

    def test_markdown_empty_report(self) -> None:
        text = render_markdown(classify_runs([parse_junit_xml("<testsuites/>")]))
        self.assertIn("_no executed tests_", text)


if __name__ == "__main__":
    unittest.main()
