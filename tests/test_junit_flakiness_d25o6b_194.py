import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_194 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str = "pass", time: str = "0.1") -> str:
    body = {"pass": "", "fail": "<failure message='boom'/>", "error": "<error/>",
            "skip": "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.Mod" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_run(
            _run(_case("a"), _case("b", "fail", "1.5"), _case("c", "error"), _case("d", "skip"))
        )
        self.assertEqual(
            {key: value.outcome for key, value in results.items()},
            {
                "pkg.Mod.a": PASSED,
                "pkg.Mod.b": FAILED,
                "pkg.Mod.c": FAILED,
                "pkg.Mod.d": SKIPPED,
            },
        )
        self.assertEqual(results["pkg.Mod.b"].duration, 1.5)

    def test_single_testsuite_root_and_invalid_time(self) -> None:
        results = parse_junit_run('<testsuite><testcase name="x" time="abc"/></testsuite>')
        self.assertEqual(results["x"].outcome, PASSED)
        self.assertIsNone(results["x"].duration)

    def test_duplicate_case_in_one_run_keeps_failure(self) -> None:
        results = parse_junit_run(_run(_case("a", "fail"), _case("a")))
        self.assertEqual(results["pkg.Mod.a"].outcome, FAILED)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run(""), {})
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --><!entity x 'y'></testsuites>",
            '<testsuites><testsuite name="&lt;!DOCTYPE"/></testsuites><!DOCTYPE x>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_unexpected_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def _by_id(self, runs: list[str]) -> dict:
        return {test.identifier: test for test in classify_runs(runs).tests}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _run(_case("stable"), _case("broken", "fail"), _case("regress"), _case("flip")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress"), _case("flip", "fail")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress", "fail"), _case("flip")),
            _run(_case("stable"), _case("broken", "fail"), _case("regress", "fail"), _case("flip", "fail")),
        ]
        tests = self._by_id(runs)
        self.assertEqual(tests["pkg.Mod.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.Mod.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.Mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.Mod.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.Mod.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.Mod.flip"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.Mod.regress"].flip_rate, Fraction(1, 3))

    def test_recovery_after_failure_is_flaky(self) -> None:
        tests = self._by_id([_run(_case("a", "fail")), _run(_case("a"))])
        self.assertEqual(tests["pkg.Mod.a"].classification, FLAKY)

    def test_exact_pass_rate(self) -> None:
        runs = [_run(_case("a")), _run(_case("a", "fail")), _run(_case("a"))]
        test = self._by_id(runs)["pkg.Mod.a"]
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual((test.passes, test.failures), (2, 1))

    def test_skipped_and_absent_runs_are_not_executions(self) -> None:
        runs = [
            _run(_case("a"), _case("ghost", "skip")),
            _run(_case("a", "skip"), _case("ghost", "skip")),
            _run(),
            _run(_case("a", "fail"), _case("ghost", "skip")),
        ]
        report = classify_runs(runs)
        test = report.tests[0]
        self.assertEqual(test.history, (PASSED, SKIPPED, ABSENT, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.skips, 1)
        self.assertEqual(report.unexecuted, ("pkg.Mod.ghost",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_run(_case("a", time=str(t))) for t in range(1, 21)]
        runs.append(_run(_case("a", "skip", "999")))
        self.assertEqual(self._by_id(runs)["pkg.Mod.a"].duration_p95, 19.0)
        no_time = self._by_id(["<testsuite><testcase name='x'/></testsuite>"])
        self.assertIsNone(no_time["x"].duration_p95)

    def test_ranking_by_flip_rate_then_failures(self) -> None:
        runs = [
            _run(_case("b", "fail"), _case("c"), _case("d"), _case("e", "fail")),
            _run(_case("b", "fail"), _case("c", "fail"), _case("d", "fail"), _case("e")),
        ]
        ranked = [test.identifier for test in classify_runs(runs).tests]
        self.assertEqual(
            ranked, ["pkg.Mod.c", "pkg.Mod.d", "pkg.Mod.e", "pkg.Mod.b"]
        )

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.unexecuted), (0, (), ()))
        self.assertEqual(classify_runs(["<testsuites/>"]).run_count, 1)


class RenderTest(unittest.TestCase):
    RUNS = [
        _run(_case("a"), _case("b|pipe", "fail")),
        _run(_case("a", "fail"), _case("b|pipe", "fail")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = classify_runs(self.RUNS)
        rendered = render_json(report)
        self.assertEqual(rendered, render_json(classify_runs(list(self.RUNS))))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.Mod.a")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate_exact"], "1/2")
        self.assertEqual(first["pass_rate"], 0.5)
        self.assertEqual(first["history"], [PASSED, FAILED])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.Mod.a | newly_regressed | 50.00% | 100.00% | 1 | `PF` | 0.100 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.Mod.b\\|pipe | stable_fail | 0.00% | 0.00% | 2 | `FF` | 0.100 |",
        )
        self.assertNotIn("boom", markdown)

    def test_markdown_empty_report(self) -> None:
        markdown = render_markdown(classify_runs([_run(_case("a", "skip"))]))
        self.assertIn("_no executed tests_", markdown)
        self.assertIn("Never executed: pkg.Mod.a", markdown)


if __name__ == "__main__":
    unittest.main()
