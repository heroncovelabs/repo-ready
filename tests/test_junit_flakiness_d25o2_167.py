import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_167 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    UnsafeXMLError,
    classify_runs,
    parse_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], durations: dict[str, float] | None = None) -> str:
    """Build a JUnit document mapping ``name`` to ``pass``/``fail``/``error``/``skip``."""
    durations = durations or {}
    body = []
    for name, outcome in cases.items():
        inner = {
            "pass": "",
            "fail": '<failure message="boom"/>',
            "error": "<error/>",
            "skip": "<skipped/>",
        }[outcome]
        time = durations.get(name, 0.5)
        body.append(f'<testcase classname="pkg.mod" name="{name}" time="{time}">{inner}</testcase>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'
    )


def _by_id(report):
    return {summary.test_id: summary for summary in report.summaries}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _report({"a": "pass", "b": "fail", "c": "error", "d": "skip"}, {"a": 1.25})
        )
        self.assertEqual(
            results,
            [
                TestResult("pkg.mod::a", "pass", 1.25),
                TestResult("pkg.mod::b", "fail", 0.5),
                TestResult("pkg.mod::c", "fail", 0.5),
                TestResult("pkg.mod::d", "skip", 0.5),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [TestResult("t", "pass", 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?><!doctype testsuites><testsuites/>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE lol [<!ENTITY a "aaaa">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_xml(self) -> None:
        for payload in ["<testsuites>", "<html/>", '<testsuite><testcase name="t" time="x"/></testsuite>']:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def _classify(self, *runs: dict[str, str]):
        return classify_runs(parse_junit_runs(_report(run) for run in runs))

    def test_multi_run_transitions(self) -> None:
        report = self._classify(
            {"ok": "pass", "broken": "fail", "flip": "pass", "regressed": "pass", "fixed": "fail"},
            {"ok": "pass", "broken": "fail", "flip": "fail", "regressed": "pass", "fixed": "pass"},
            {"ok": "pass", "broken": "error", "flip": "pass", "regressed": "fail", "fixed": "pass"},
            {"ok": "pass", "broken": "fail", "flip": "fail", "regressed": "fail", "fixed": "pass"},
        )
        summaries = _by_id(report)
        self.assertEqual(summaries["pkg.mod::ok"].classification, STABLE_PASS)
        self.assertEqual(summaries["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(summaries["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(summaries["pkg.mod::flip"].transitions, 3)
        self.assertEqual(summaries["pkg.mod::regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(summaries["pkg.mod::fixed"].classification, FLAKY)
        self.assertEqual(summaries["pkg.mod::regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(summaries["pkg.mod::ok"].pass_rate, Fraction(1))
        self.assertEqual(
            [s.test_id for s in report.summaries],
            ["pkg.mod::flip", "pkg.mod::regressed", "pkg.mod::fixed", "pkg.mod::broken", "pkg.mod::ok"],
        )

    def test_regression_after_recovery_is_flaky(self) -> None:
        report = self._classify({"t": "fail"}, {"t": "pass"}, {"t": "fail"})
        self.assertEqual(report.summaries[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        report = self._classify(
            {"t": "pass", "never": "skip"},
            {"t": "skip", "never": "skip"},
            {"t": "fail", "never": "skip"},
        )
        (summary,) = report.summaries
        self.assertEqual(summary.classification, NEWLY_REGRESSED)
        self.assertEqual(summary.outcomes, ("pass", "skip", "fail"))
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (1, 1, 1))
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.mod::never",))

    def test_test_missing_from_some_runs(self) -> None:
        report = self._classify({"t": "pass"}, {}, {"t": "pass"})
        self.assertEqual(report.summaries[0].outcomes, ("pass", "pass"))
        self.assertEqual(report.summaries[0].classification, STABLE_PASS)

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        runs = [[TestResult("t", "pass", 1.0), TestResult("t", "fail", 2.0)]]
        (summary,) = classify_runs(runs).summaries
        self.assertEqual(summary.classification, STABLE_FAIL)
        self.assertEqual(summary.duration_p95, 2.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", "pass", float(i))] for i in range(1, 21)]
        runs.append([TestResult("t", "skip", 999.0)])
        (summary,) = classify_runs(runs).summaries
        self.assertEqual(summary.duration_p95, 19.0)
        (single,) = classify_runs([[TestResult("t", "pass", 3.5)]]).summaries
        self.assertEqual(single.duration_p95, 3.5)

    def test_empty_runs(self) -> None:
        report = classify_runs(parse_junit_runs(["<testsuites/>", "<testsuites/>"]))
        self.assertEqual((report.run_count, report.summaries, report.skipped_only), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [TestResult("b", "pass", 1.0), TestResult("a|x", "pass", 2.0)],
            [TestResult("b", "fail", 1.0), TestResult("a|x", "pass", 2.0), TestResult("s", "skip", 0.0)],
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(classify_runs(self.runs))
        reordered_cases = [list(reversed(run)) for run in self.runs]
        self.assertEqual(text, render_json(classify_runs(reordered_cases)))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["b", "a|x"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["counts"], {"flaky": 0, "newly_regressed": 1, "stable_fail": 0, "stable_pass": 1})
        self.assertEqual(data["skipped_only"], ["s"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        self.assertEqual(
            markdown.splitlines()[4:7],
            [
                "| 1 | `b` | newly_regressed | 1 | 1 | 1/2 (50.0%) | 1.000 |",
                "| 2 | `a\\|x` | stable_pass | 0 | 0 | 1/1 (100.0%) | 2.000 |",
                "",
            ],
        )
        self.assertTrue(markdown.endswith("- `s`\n"))


if __name__ == "__main__":
    unittest.main()
