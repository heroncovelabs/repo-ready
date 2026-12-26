import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_119 import (
    FAILED,
    PASSED,
    SKIPPED,
    JunitParseError,
    TestResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], time: str = "1.0") -> str:
    body = []
    for name, outcome in cases.items():
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[outcome]
        body.append(f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _by_id(stats):
    return {entry.test_id: entry for entry in stats}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?><testsuite name="s">'
            '<testcase classname="a.B" name="ok" time="0.5"/>'
            '<testcase classname="a.B" name="bad" time="1.25"><failure message="x"/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("a.B.ok", PASSED, 0.5),
                TestResult("a.B.bad", FAILED, 1.25),
                TestResult("err", FAILED, 0.0),
                TestResult("a.B.skip", SKIPPED, 0.0),
            ],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])
        self.assertEqual(classify_runs([[], []]), [])
        self.assertEqual(classify_runs([]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JunitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name=""/></testsuite>',
            '<testsuite><testcase name="t" time="abc"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
        ]:
            with self.subTest(payload=payload), self.assertRaises(JunitParseError):
                parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def _classify(self, *reports: str):
        return _by_id(classify_runs([parse_junit_xml(r) for r in reports]))

    def test_multi_run_transitions(self) -> None:
        stats = self._classify(
            _report({"steady": "pass", "broken": "fail", "regress": "pass", "flip": "pass", "fixed": "fail"}),
            _report({"steady": "pass", "broken": "error", "regress": "pass", "flip": "fail", "fixed": "fail"}),
            _report({"steady": "pass", "broken": "fail", "regress": "fail", "flip": "pass", "fixed": "pass"}),
        )
        self.assertEqual(stats["pkg.T.steady"].classification, "stable_pass")
        self.assertEqual(stats["pkg.T.broken"].classification, "stable_fail")
        self.assertEqual(stats["pkg.T.regress"].classification, "newly_regressed")
        self.assertEqual(stats["pkg.T.flip"].classification, "flaky")
        self.assertEqual(stats["pkg.T.fixed"].classification, "flaky")
        self.assertEqual(stats["pkg.T.flip"].flips, 2)
        self.assertEqual(stats["pkg.T.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.T.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.T.broken"].failures, 3)

    def test_regression_persisting_over_several_runs(self) -> None:
        stats = self._classify(
            _report({"t": "pass"}), _report({"t": "fail"}), _report({"t": "fail"})
        )
        self.assertEqual(stats["pkg.T.t"].classification, "newly_regressed")

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        stats = self._classify(
            _report({"t": "pass", "never": "skip"}),
            _report({"t": "skip", "never": "skip"}),
            _report({"t": "pass"}),
        )
        self.assertNotIn("pkg.T.never", stats)
        entry = stats["pkg.T.t"]
        self.assertEqual(entry.classification, "stable_pass")
        self.assertEqual(entry.outcomes, (PASSED, SKIPPED, PASSED))
        self.assertEqual(entry.skips, 1)
        self.assertEqual(entry.pass_rate, Fraction(1, 1))

    def test_tests_missing_from_a_run_and_duplicates(self) -> None:
        stats = classify_runs(
            [
                [TestResult("a", PASSED, 1.0), TestResult("a", FAILED, 2.0)],
                [TestResult("b", PASSED, 1.0)],
            ]
        )
        by_id = _by_id(stats)
        self.assertEqual(by_id["a"].outcomes, (FAILED,))
        self.assertEqual(by_id["a"].duration_p95, 2.0)
        self.assertEqual(by_id["b"].outcomes, (PASSED,))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        self.assertEqual(classify_runs([[TestResult("t", PASSED, 3.5)]])[0].duration_p95, 3.5)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.stats = classify_runs(
            [
                [TestResult("z", FAILED, 1), TestResult("flaky", PASSED, 1), TestResult("ok", PASSED, 1),
                 TestResult("y", FAILED, 1)],
                [TestResult("z", FAILED, 1), TestResult("flaky", FAILED, 2), TestResult("ok", PASSED, 1),
                 TestResult("y", PASSED, 1)],
                [TestResult("z", FAILED, 1), TestResult("flaky", PASSED, 1), TestResult("ok", PASSED, 1),
                 TestResult("y", PASSED, 1)],
            ]
        )

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual([s.test_id for s in self.stats], ["flaky", "y", "z", "ok"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.stats)
        self.assertEqual(rendered, render_json(list(reversed(self.stats))))
        payload = json.loads(rendered)
        self.assertEqual(payload[0]["test_id"], "flaky")
        self.assertEqual(payload[0]["pass_rate"], "2/3")
        self.assertEqual(payload[0]["classification"], "flaky")
        self.assertEqual(list(payload[0]), sorted(payload[0]))
        self.assertEqual(render_json([]), "[]\n")

    def test_markdown_table(self) -> None:
        rendered = render_markdown(self.stats)
        self.assertEqual(rendered, render_markdown(list(reversed(self.stats))))
        lines = rendered.splitlines()
        self.assertEqual(lines[0], "| Test | Classification | Flips | Failures | Pass rate | p95 (s) |")
        self.assertEqual(lines[2], "| flaky | flaky | 2 | 1 | 2/3 | 2.000 |")
        self.assertEqual(lines[-1], "| ok | stable_pass | 0 | 0 | 1/1 | 1.000 |")
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
