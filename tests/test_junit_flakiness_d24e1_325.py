import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_325 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases):
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            _run(_case("a"), _case("b", "fail", "1.5"), _case("c", "error"), _case("d", "skip"))
        )
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [("pkg.a", PASSED), ("pkg.b", FAILED), ("pkg.c", FAILED), ("pkg.d", SKIPPED)],
        )
        self.assertEqual(results[1].duration, 1.5)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite name='s' tests='0'></testsuite>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites>&a;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- hidden --><!ENTITY a 'x'></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(_run(_case("a", time="nan")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class TestClassification(unittest.TestCase):
    def _by_id(self, runs):
        return {test.identifier: test for test in analyze_junit_runs(runs)}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("ok"), _case("bad", "fail"), _case("flip", "fail"), _case("reg")),
            _run(_case("ok"), _case("bad", "fail"), _case("flip"), _case("reg")),
            _run(_case("ok"), _case("bad", "fail"), _case("flip", "fail"), _case("reg", "fail")),
            _run(_case("ok"), _case("bad", "fail"), _case("flip"), _case("reg", "fail")),
        ]
        tests = self._by_id(runs)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].flips, 3)
        self.assertEqual(tests["pkg.reg"].flips, 1)
        self.assertEqual(tests["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.bad"].pass_rate, Fraction(0))

    def test_recovered_failure_is_flaky(self) -> None:
        tests = self._by_id([_run(_case("t", "fail")), _run(_case("t"))])
        self.assertEqual(tests["pkg.t"].classification, FLAKY)

    def test_regression_that_recovers_is_flaky(self) -> None:
        tests = self._by_id([_run(_case("t")), _run(_case("t", "fail")), _run(_case("t"))])
        self.assertEqual(tests["pkg.t"].classification, FLAKY)

    def test_skipped_runs_are_ignored_for_rates(self) -> None:
        runs = [
            _run(_case("t"), _case("s", "skip")),
            _run(_case("t", "skip"), _case("s", "skip")),
            _run(_case("t", "fail"), _case("s", "skip")),
        ]
        tests = self._by_id(runs)
        self.assertEqual(tests["pkg.t"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.t"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.t"].skipped, 1)
        self.assertEqual(tests["pkg.s"].classification, NEVER_RUN)
        self.assertIsNone(tests["pkg.s"].pass_rate)
        self.assertIsNone(tests["pkg.s"].duration_p95)

    def test_missing_runs_and_exact_pass_rate(self) -> None:
        runs = [_run(_case("t")), _run(), _run(_case("t")), _run(_case("t", "fail"))]
        test = self._by_id(runs)["pkg.t"]
        self.assertEqual(test.history, (PASSED, None, PASSED, FAILED))
        self.assertEqual(test.pass_rate, Fraction(2, 3))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("t", time=str(n))) for n in range(1, 21)]
        runs.append(_run(_case("t", "skip", time="999")))
        self.assertEqual(self._by_id(runs)["pkg.t"].duration_p95, 19.0)

    def test_repeated_case_in_one_run_takes_worst_outcome(self) -> None:
        tests = self._by_id([_run(_case("t", "fail", "2"), _case("t", time="3"))])
        self.assertEqual(tests["pkg.t"].history, (FAILED,))
        self.assertEqual(tests["pkg.t"].duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(analyze_junit_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", _run()]), ())


class TestRendering(unittest.TestCase):
    RUNS = [
        _run(_case("zeta"), _case("bad", "fail"), _case("flip"), _case("alpha", "fail")),
        _run(_case("zeta"), _case("bad", "fail"), _case("flip", "fail"), _case("alpha")),
        _run(_case("zeta"), _case("bad", "fail"), _case("flip"), _case("alpha", "fail")),
    ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [test.identifier for test in analyze_junit_runs(self.RUNS)]
        self.assertEqual(ranked, ["pkg.alpha", "pkg.flip", "pkg.bad", "pkg.zeta"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        tests = analyze_junit_runs(self.RUNS)
        output = render_json(tests, len(self.RUNS))
        self.assertEqual(output, render_json(analyze_junit_runs(self.RUNS), 3))
        report = json.loads(output)
        self.assertEqual(json.dumps(report, indent=2, sort_keys=True) + "\n", output)
        self.assertEqual(report["run_count"], 3)
        self.assertEqual(report["summary"][FLAKY], 2)
        self.assertEqual(report["summary"][STABLE_FAIL], 1)
        first = report["tests"][0]
        self.assertEqual(first["identifier"], "pkg.alpha")
        self.assertEqual(first["pass_rate"], "1/3")
        self.assertEqual(first["history"], "FPF")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS), 3)
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.alpha | flaky | 1/3 (33.33%) | 2 | 2 | 0.100 | FPF |",
        )
        self.assertEqual(lines[-1], "| 4 | pkg.zeta | stable_pass | 1/1 (100.00%) | 0 | 0 | 0.100 | PPP |")

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        tests = analyze_junit_runs([_run(_case("a|b"))])
        self.assertIn("pkg.a\\|b", render_markdown(tests, 1))
        self.assertIn("_no tests found_", render_markdown((), 0))


if __name__ == "__main__":
    unittest.main()
