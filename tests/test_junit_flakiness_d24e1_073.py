import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_073 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _run(**cases: str) -> str:
    """Build a JUnit document; values are ``status`` or ``status:time``."""
    body = []
    for name, spec in cases.items():
        status, _, time = spec.partition(":")
        time_attr = f' time="{time}"' if time else ""
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[
            status
        ]
        body.append(f'<testcase classname="pkg" name="{name}"{time_attr}>{child}</testcase>')
    return f'<testsuites><testsuite name="unit">{"".join(body)}</testsuite></testsuites>'


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        cases = parse_junit_xml(_run(a="pass:0.5", b="fail", c="error:1", d="skip"))
        self.assertEqual(
            cases,
            (
                CaseResult("pkg.a", PASSED, 0.5),
                CaseResult("pkg.b", FAILED, None),
                CaseResult("pkg.c", FAILED, 1.0),
                CaseResult("pkg.d", SKIPPED, None),
            ),
        )

    def test_bare_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", PASSED, None),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())
        self.assertEqual(analyze_junit_runs([]), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<?xml version="1.0"?>\n<!doctype testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaisesRegex(
                ValueError, "DOCTYPE or ENTITY"
            ):
                parse_junit_xml(payload)

    def test_rejects_malformed_or_unexpected_documents(self) -> None:
        for bad in ["", "<testsuites>", "<html/>", _run(a="pass:abc"), _run(a="pass:-1")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_xml(bad)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def _by_name(self, *runs: str) -> dict:
        return {stats.identifier: stats for stats in analyze_junit_runs(list(runs))}

    def test_multi_run_transitions(self) -> None:
        report = self._by_name(
            _run(ok="pass", bad="fail", reg="pass", flip="pass", fixed="fail"),
            _run(ok="pass", bad="fail", reg="pass", flip="fail", fixed="fail"),
            _run(ok="pass", bad="fail", reg="fail", flip="pass", fixed="pass"),
            _run(ok="pass", bad="fail", reg="fail", flip="fail", fixed="pass"),
        )
        self.assertEqual(report["pkg.ok"].classification, "stable_pass")
        self.assertEqual(report["pkg.bad"].classification, "stable_fail")
        self.assertEqual(report["pkg.reg"].classification, "newly_regressed")
        self.assertEqual(report["pkg.flip"].classification, "flaky")
        self.assertEqual(report["pkg.fixed"].classification, "flaky")
        self.assertEqual(report["pkg.flip"].transitions, 3)
        self.assertEqual(report["pkg.reg"].transitions, 1)
        self.assertEqual(report["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(report["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(report["pkg.bad"].pass_rate, Fraction(0))

    def test_regression_needs_prior_pass_and_no_recovery(self) -> None:
        report = self._by_name(
            _run(a="pass", b="fail"), _run(a="fail", b="pass"), _run(a="pass", b="fail")
        )
        self.assertEqual(report["pkg.a"].classification, "flaky")
        self.assertEqual(report["pkg.b"].classification, "flaky")

    def test_skipped_runs_are_not_executions(self) -> None:
        report = self._by_name(
            _run(a="pass:1", never="skip"),
            _run(a="skip", never="skip"),
            _run(a="fail:2", never="skip"),
        )
        a = report["pkg.a"]
        self.assertEqual(a.classification, "newly_regressed")
        self.assertEqual(a.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual((a.passes, a.failures, a.skips, a.transitions), (1, 1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        never = report["pkg.never"]
        self.assertEqual(never.classification, "skipped")
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.skips, 3)

    def test_absent_tests_and_exact_pass_rate(self) -> None:
        report = self._by_name(_run(a="pass"), _run(b="pass"), _run(a="fail"), _run(a="pass"))
        self.assertEqual(report["pkg.a"].pass_rate, Fraction(2, 3))
        self.assertEqual(report["pkg.a"].history, (PASSED, FAILED, PASSED))
        self.assertEqual(report["pkg.b"].history, (PASSED,))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        runs.append([CaseResult("t", PASSED, None)])
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        self.assertEqual(classify_runs([[CaseResult("t", PASSED, 0.25)]])[0].duration_p95, 0.25)

    def test_duplicate_cases_in_one_run_take_worst_status(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 3.0)]
        (stats,) = classify_runs([run])
        self.assertEqual((stats.history, stats.duration_p95), ((FAILED,), 3.0))


class RenderTests(unittest.TestCase):
    RUNS = [
        _run(z_flaky="pass:0.1", stable="pass:0.2", broken="fail", y_flaky="fail"),
        _run(z_flaky="fail:0.3", stable="pass:0.2", broken="fail", y_flaky="pass"),
        _run(z_flaky="pass:0.2", stable="pass:0.4", broken="fail", y_flaky="pass"),
    ]

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        names = [stats.identifier for stats in analyze_junit_runs(self.RUNS)]
        self.assertEqual(names, ["pkg.z_flaky", "pkg.y_flaky", "pkg.broken", "pkg.stable"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        payload = json.loads(text)
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            first,
            {
                "classification": "flaky",
                "duration_p95": 0.3,
                "failures": 1,
                "history": ["passed", "failed", "passed"],
                "identifier": "pkg.z_flaky",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "transitions": 2,
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.RUNS)).splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |",
        )
        self.assertEqual(lines[2], "| 1 | pkg.z_flaky | flaky | 2/3 | 1 | 2 | 0.300 |")
        self.assertEqual(lines[4], "| 3 | pkg.broken | stable_fail | 0/1 | 3 | 0 | n/a |")
        self.assertEqual(len(lines), 6)

    def test_markdown_escapes_pipes_and_empty_report(self) -> None:
        (stats,) = classify_runs([[CaseResult("a|b", PASSED, None)]])
        self.assertIn("| a\\|b |", render_markdown([stats]))
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
