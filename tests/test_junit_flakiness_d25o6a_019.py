import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_019 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    UnsafeXMLError,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _case(name: str, outcome: str = "pass", time: str = "1.0") -> str:
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            _run(
                _case("a"),
                _case("b", "fail", "2.5"),
                _case("c", "error"),
                _case("d", "skip"),
            )
        )
        self.assertEqual(
            {key: value.status for key, value in results.items()},
            {"pkg.a": PASSED, "pkg.b": FAILED, "pkg.c": FAILED, "pkg.d": SKIPPED},
        )
        self.assertEqual(results["pkg.b"].duration, 2.5)

    def test_single_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_run('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(results["x"].duration, 0.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite tests="0"></testsuite>'), {})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_run(_run(_case("a"), _case("a", "fail", "2.0")))
        self.assertEqual(results["pkg.a"].status, FAILED)
        self.assertEqual(results["pkg.a"].duration, 3.0)

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --><! ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_invalid_time(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(_run(_case("a", time="-1")))


class AnalyzeRunsTest(unittest.TestCase):
    def _by_id(self, reports: list[str]) -> dict:
        return {test.identifier: test for test in analyze_runs(reports).tests}

    def test_multi_run_transitions(self) -> None:
        reports = [
            _run(_case("ok"), _case("broken", "fail"), _case("regress"), _case("flap")),
            _run(_case("ok"), _case("broken", "fail"), _case("regress"), _case("flap", "fail")),
            _run(_case("ok"), _case("broken", "fail"), _case("regress", "fail"), _case("flap")),
            _run(_case("ok"), _case("broken", "fail"), _case("regress", "fail"), _case("flap")),
        ]
        tests = self._by_id(reports)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flap"].classification, FLAKY)
        self.assertEqual(tests["pkg.flap"].transitions, 2)
        self.assertEqual(tests["pkg.flap"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))

    def test_fixed_after_failing_is_flaky(self) -> None:
        tests = self._by_id([_run(_case("a", "fail")), _run(_case("a"))])
        self.assertEqual(tests["pkg.a"].classification, FLAKY)

    def test_skipped_and_absent_runs_are_not_executions(self) -> None:
        reports = [
            _run(_case("a"), _case("never", "skip")),
            _run(_case("a", "skip"), _case("never", "skip")),
            _run(),
            _run(_case("a", "fail")),
        ]
        report = analyze_runs(reports)
        self.assertEqual(report.skipped_only, ("pkg.never",))
        (test,) = report.tests
        self.assertEqual(test.history, (PASSED, SKIPPED, "absent", FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [_run(_case("a", time=str(t))) for t in range(1, 21)]
        self.assertEqual(self._by_id(reports)["pkg.a"].duration_p95, 19.0)
        reports = [_run(_case("a", time=t)) for t in ("0.3", "0.1", "0.2")]
        self.assertEqual(self._by_id(reports)["pkg.a"].duration_p95, 0.3)

    def test_empty_inputs(self) -> None:
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        self.assertEqual(analyze_runs(["<testsuites/>"]).tests, ())


class RenderTest(unittest.TestCase):
    REPORTS = [
        _run(_case("b", "fail"), _case("a"), _case("flap"), _case("c", "fail")),
        _run(_case("b", "fail"), _case("a"), _case("flap", "fail"), _case("c")),
        _run(_case("b", "fail"), _case("a"), _case("flap"), _case("c")),
    ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [test.identifier for test in analyze_runs(self.REPORTS).tests]
        self.assertEqual(ranked, ["pkg.flap", "pkg.c", "pkg.b", "pkg.a"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(analyze_runs(self.REPORTS))
        self.assertEqual(first, to_json(analyze_runs(list(self.REPORTS))))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        flap = payload["tests"][0]
        self.assertEqual(list(flap), sorted(flap))
        self.assertEqual(flap["identifier"], "pkg.flap")
        self.assertEqual(flap["pass_rate"], "2/3")
        self.assertEqual(flap["classification"], FLAKY)

    def test_markdown_table(self) -> None:
        reports = self.REPORTS + [_run(_case("x|y", "skip"))]
        lines = to_markdown(analyze_runs(reports)).splitlines()
        self.assertEqual(
            lines[0],
            "| Rank | Test | Classification | Transitions | Failures | Pass rate | p95 (s) |",
        )
        self.assertEqual(lines[2], "| 1 | pkg.flap | flaky | 2 | 1 | 2/3 | 1.000 |")
        self.assertEqual(lines[5], "| 4 | pkg.a | stable_pass | 0 | 0 | 3/3 | 1.000 |")
        self.assertEqual(lines[-1], "Skipped in every run: pkg.x\\|y")


if __name__ == "__main__":
    unittest.main()
