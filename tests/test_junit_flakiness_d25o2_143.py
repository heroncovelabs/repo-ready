import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body[outcome]}</testcase>'


def _run(*cases):
    return f'<testsuites><testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'


def _by_id(report):
    return {stats.test_id: stats for stats in report.tests}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            _run(
                _case("ok", time="0.5"),
                _case("bad", "fail"),
                _case("err", "error"),
                _case("skip", "skip"),
            )
        )
        self.assertEqual(results["pkg.ok"].status, PASSED)
        self.assertEqual(results["pkg.ok"].duration, 0.5)
        self.assertEqual(results["pkg.bad"].status, FAILED)
        self.assertEqual(results["pkg.err"].status, FAILED)
        self.assertEqual(results["pkg.skip"].status, SKIPPED)

    def test_accepts_single_testsuite_root(self) -> None:
        results = parse_junit_run(f'<testsuite name="u">{_case("ok")}</testsuite>')
        self.assertEqual(list(results), ["pkg.ok"])

    def test_duplicate_case_failure_wins(self) -> None:
        results = parse_junit_run(_run(_case("t", time="0.2"), _case("t", "fail", "0.3")))
        self.assertEqual(results["pkg.t"].status, FAILED)
        self.assertEqual(results["pkg.t"].duration, 0.3)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="empty" tests="0"/>'), {})

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!ENTITY x 'y'><testsuites/>",
            "<testsuites><!-- --><!doctype x></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<report/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            parse_junit_run(_run(_case("t", time="-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class AnalyzeRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("stable"), _case("broken", "fail"), _case("regress"), _case("flaky")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress"), _case("flaky", "fail")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress", "fail"), _case("flaky")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress", "fail"), _case("flaky")),
        ]
        stats = _by_id(analyze_runs(runs))
        self.assertEqual(stats["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flaky"].classification, FLAKY)
        self.assertEqual(stats["pkg.flaky"].pass_rate, Fraction(3, 4))
        self.assertEqual(stats["pkg.flaky"].flip_rate, Fraction(2, 3))
        self.assertEqual(stats["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.regress"].history, (PASSED, PASSED, FAILED, FAILED))

    def test_recovery_after_failure_is_flaky(self) -> None:
        runs = [_run(_case("t", "fail")), _run(_case("t"))]
        self.assertEqual(analyze_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            _run(_case("t"), _case("never", "skip")),
            _run(_case("t", "skip"), _case("never", "skip")),
            _run(_case("t", "fail")),
        ]
        report = analyze_runs(runs)
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(stats.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_missing_runs_are_recorded(self) -> None:
        report = analyze_runs([_run(_case("t")), _run(), _run(_case("t"))])
        self.assertEqual(report.tests[0].history, (PASSED, None, PASSED))
        self.assertEqual(report.tests[0].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("t", time=str(n))) for n in range(1, 21)]
        runs.append(_run(_case("t", "skip", time="999")))
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        self.assertIsNone(analyze_runs([_run(_case("t", time=""))]).tests[0].duration_p95)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", '<testsuite name="e"/>']):
            with self.subTest(runs=runs):
                report = analyze_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())
        self.assertEqual(json.loads(render_json(analyze_runs([])))["tests"], [])

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            _run(_case("a"), _case("b"), _case("c", "fail"), _case("d", "fail"), _case("e")),
            _run(_case("a", "fail"), _case("b"), _case("c", "fail"), _case("d"), _case("e")),
            _run(_case("a"), _case("b", "fail"), _case("c", "fail"), _case("d"), _case("e")),
        ]
        order = [stats.test_id for stats in analyze_runs(runs).tests]
        self.assertEqual(order, ["pkg.a", "pkg.b", "pkg.d", "pkg.c", "pkg.e"])


class RenderTest(unittest.TestCase):
    RUNS = [
        _run(_case("z|pipe", time="0.25"), _case("stable"), _case("gone", "skip")),
        _run(_case("z|pipe", "fail", "0.5"), _case("stable")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_runs(self.RUNS))
        self.assertEqual(first, render_json(analyze_runs(list(self.RUNS))))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.gone"])
        top = payload["tests"][0]
        self.assertEqual(
            top,
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.5,
                "failed": 1,
                "flip_rate": 1.0,
                "history": "PF",
                "pass_rate": 0.5,
                "passed": 1,
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.z|pipe",
            },
        )
        self.assertEqual(list(top), sorted(top))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.z\\|pipe | newly_regressed | 0.5000 | 1 | 1.0000 | 0.500 | `PF` |",
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.stable | stable_pass | 1.0000 | 0 | 0.0000 | 0.100 | `PP` |"
        )
        self.assertIn("- pkg.gone", lines)
        self.assertEqual(markdown, render_markdown(analyze_runs(self.RUNS)))


if __name__ == "__main__":
    unittest.main()
