import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report mapping ``name`` to ``P``/``F``/``E``/``S``."""
    bodies = {
        "P": "",
        "F": "<failure message='boom'/>",
        "E": "<error type='RuntimeError'/>",
        "S": "<skipped/>",
    }
    testcases = "".join(
        f"<testcase classname='pkg' name='{name}' time='1'>{bodies[code]}</testcase>"
        for name, code in cases.items()
    )
    return f"<testsuites><testsuite name='unit'>{testcases}</testsuite></testsuites>"


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="pkg.mod" name="test_ok" time="0.5"/>
            <testcase classname="pkg.mod" name="test_fail"><failure/></testcase>
          </testsuite>
          <testsuite name="b">
            <testcase classname="pkg.mod" name="test_err" time="2"><error/></testcase>
            <testcase name="test_skip"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestResult("pkg.mod.test_err", FAILED, 2.0),
                TestResult("pkg.mod.test_fail", FAILED, 0.0),
                TestResult("pkg.mod.test_ok", PASSED, 0.5),
                TestResult("test_skip", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_reruns_are_merged(self) -> None:
        xml = (
            "<testsuite name='s'>"
            "<testcase name='t' time='1'/>"
            "<testcase name='t' time='3'><failure/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (TestResult("t", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite name='x' tests='0'/>"), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<!DOCTYPE testsuites [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites><testsuites/>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run("<testsuite><testcase name='t' time='-1'/></testsuite>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def _by_id(self, runs: list[dict[str, str]]) -> dict:
        report = analyze_junit_runs([_report(run) for run in runs])
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self._by_id(
            [
                {"stable": "P", "broken": "F", "regress": "P", "flaky": "F", "late": "P"},
                {"stable": "P", "broken": "E", "regress": "P", "flaky": "P", "late": "P"},
                {"stable": "P", "broken": "F", "regress": "F", "flaky": "F", "late": "P"},
                {"stable": "P", "broken": "F", "regress": "F", "flaky": "P", "late": "F"},
            ]
        )
        self.assertEqual(tests["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.late"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.flaky"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.late"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.regress"].history, "PPFF")

    def test_recovery_after_regression_is_flaky(self) -> None:
        tests = self._by_id([{"t": "P"}, {"t": "F"}, {"t": "P"}])
        self.assertEqual(tests["pkg.t"].classification, FLAKY)
        self.assertEqual(tests["pkg.t"].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_excluded(self) -> None:
        report = analyze_junit_runs(
            [
                _report({"t": "P", "never": "S"}),
                _report({"t": "S", "never": "S"}),
                _report({"t": "P"}),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.history, "PSP")
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_skip_between_pass_and_fail_is_regression(self) -> None:
        tests = self._by_id([{"t": "P"}, {"t": "S"}, {"t": "F"}])
        self.assertEqual(tests["pkg.t"].classification, NEWLY_REGRESSED)

    def test_test_missing_from_some_runs(self) -> None:
        tests = self._by_id([{"a": "P"}, {"a": "P", "b": "F"}])
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.b"].history, "-F")

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f"<testsuite><testcase name='t' time='{seconds}'/></testsuite>"
            for seconds in range(1, 21)
        ]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_suites_and_no_runs(self) -> None:
        for reports in ([], ["<testsuites/>", "<testsuite tests='0'/>"]):
            with self.subTest(reports=reports):
                report = analyze_junit_runs(reports)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(
            [
                _report({"a": "P", "b": "F", "c": "P", "d": "P", "e": "F"}),
                _report({"a": "P", "b": "P", "c": "F", "d": "F", "e": "F"}),
                _report({"a": "P", "b": "F", "c": "P", "d": "F", "e": "F"}),
            ]
        )
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.b", "pkg.c", "pkg.d", "pkg.e", "pkg.a"],
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            _report({"ok": "P", "flaky": "F"}),
            _report({"ok": "P", "flaky": "P", "skip": "S"}),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(analyze_junit_runs(self.reports))
        self.assertEqual(rendered, render_json(analyze_junit_runs(self.reports)))
        payload = json.loads(rendered)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.skip"])
        self.assertEqual([t["id"] for t in payload["tests"]], ["pkg.flaky", "pkg.ok"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failures": 1,
                "flip_rate": 1.0,
                "history": "FP",
                "id": "pkg.flaky",
                "pass_rate": 0.5,
                "passes": 1,
                "skips": 0,
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        rendered = render_markdown(analyze_junit_runs(self.reports))
        self.assertEqual(
            rendered,
            "# Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flip rate "
            "| p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | `pkg.flaky` | flaky | 50.00% | 1 | 1.00 | 1.000 | `FP` |\n"
            "| 2 | `pkg.ok` | stable_pass | 100.00% | 0 | 0.00 | 1.000 | `PP` |\n"
            "\n"
            "Skipped in every run:\n"
            "\n"
            "- `pkg.skip`\n",
        )

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_junit_runs(["<testsuite><testcase name='a|b'/></testsuite>"])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
