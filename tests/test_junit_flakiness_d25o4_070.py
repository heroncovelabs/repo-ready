import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_070 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def run_xml(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    """Build a JUnit run; ``cases`` maps ``name`` to pass/fail/error/skip."""
    times = times or {}
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'>token=hunter2</failure>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }
    rows = "".join(
        f'<testcase classname="pkg" name="{name}" time="{times.get(name, "0.1")}">'
        f"{bodies[outcome]}</testcase>"
        for name, outcome in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{rows}</testsuite></testsuites>'


def by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseJunitRunTests(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            run_xml({"a": "pass", "b": "fail", "c": "error", "d": "skip"}, {"a": "1.5"})
        )
        self.assertEqual(
            {k: v.status for k, v in results.items()},
            {"pkg.a": "passed", "pkg.b": "failed", "pkg.c": "failed", "pkg.d": "skipped"},
        )
        self.assertEqual(results["pkg.a"].duration, 1.5)

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml)["t"].status, "passed")

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), {})
        report = analyze_runs(["<testsuites/>", '<testsuite name="x" tests="0"/>'])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_duplicate_case_worst_status_wins(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        result = parse_junit_run(xml)["t"]
        self.assertEqual((result.status, result.duration), ("failed", 3.0))

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- x --></testsuites><!ENTITY x 'y'>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            analyze_runs([run_xml({"a": "pass"}), payloads[0]])

    def test_rejects_invalid_documents(self) -> None:
        for bad in ["", "   ", "<testsuites>", "<html/>", '<testsuite><testcase name="t" time="x"/></testsuite>']:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(bad)
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]


class AnalyzeRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            run_xml({"steady": "pass", "broken": "fail", "regress": "pass", "flip": "pass", "fixed": "fail"}),
            run_xml({"steady": "pass", "broken": "fail", "regress": "pass", "flip": "fail", "fixed": "pass"}),
            run_xml({"steady": "pass", "broken": "error", "regress": "fail", "flip": "pass", "fixed": "pass"}),
        ]
        tests = by_id(analyze_runs(runs))
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].flips, 2)
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.steady"].pass_rate, Fraction(1))

    def test_regression_must_stay_failing(self) -> None:
        runs = [run_xml({"t": o}) for o in ("pass", "pass", "fail", "fail")]
        self.assertEqual(analyze_runs(runs).tests[0].classification, NEWLY_REGRESSED)
        runs = [run_xml({"t": o}) for o in ("pass", "fail", "pass", "fail")]
        self.assertEqual(analyze_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            run_xml({"a": "pass", "never": "skip"}),
            run_xml({"a": "skip", "never": "skip"}),
            run_xml({"never": "skip"}),
            run_xml({"a": "fail", "never": "skip"}),
        ]
        report = analyze_runs(runs)
        test = by_id(report)["pkg.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, ("passed", "skipped", "skipped", "failed"))
        self.assertEqual((test.passes, test.failures, test.skips, test.flips), (1, 1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.never",))
        self.assertNotIn("pkg.never", by_id(report))

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [str(n) for n in range(1, 21)]  # 1..20 -> ceil(0.95*20) = 19th
        runs = [run_xml({"t": "pass"}, {"t": d}) for d in reversed(durations)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        runs = [run_xml({"t": "pass"}, {"t": d}) for d in ("0.5", "3.0", "1.0")]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 3.0)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            run_xml({"z_flaky": "pass", "a_flaky": "fail", "broken": "fail", "ok": "pass", "b_broken": "fail"}),
            run_xml({"z_flaky": "fail", "a_flaky": "pass", "broken": "fail", "ok": "pass"}),
            run_xml({"z_flaky": "pass", "a_flaky": "pass", "broken": "fail", "ok": "pass"}),
        ]
        order = [test.test_id for test in analyze_runs(runs).tests]
        self.assertEqual(order, ["pkg.z_flaky", "pkg.a_flaky", "pkg.broken", "pkg.b_broken", "pkg.ok"])


class RenderTests(unittest.TestCase):
    RUNS = [
        run_xml({"b": "pass", "a": "pass"}, {"a": "0.25"}),
        run_xml({"a": "fail", "b": "pass"}, {"a": "0.5"}),
        run_xml({"b": "skip", "a": "pass"}),
    ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = render_json(analyze_runs(self.RUNS))
        self.assertEqual(first, render_json(analyze_runs(list(self.RUNS))))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["summary"], {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1})
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.a", "pkg.b"])
        self.assertEqual(data["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(data["tests"][0]["duration_p95"], 0.5)
        self.assertEqual(data["tests"][1]["outcomes"], ["passed", "passed", "skipped"])
        self.assertNotIn("hunter2", render_json(analyze_runs([run_xml({"x": "fail"})])))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(lines[4], "| 1 | pkg.a | flaky | 2/3 (66.7%) | 1 | 2 | 0.500 |")
        self.assertEqual(lines[5], "| 2 | pkg.b | stable_pass | 2/2 (100.0%) | 0 | 0 | 0.100 |")
        self.assertEqual(markdown, render_markdown(analyze_runs(self.RUNS)))

    def test_markdown_escapes_pipes_and_lists_skipped_only(self) -> None:
        runs = [
            '<testsuite><testcase name="a|b"/><testcase name="s"><skipped/></testcase></testsuite>'
        ]
        markdown = render_markdown(analyze_runs(runs))
        self.assertIn("| a\\|b |", markdown)
        self.assertIn("Skipped in every run: s", markdown)


if __name__ == "__main__":
    unittest.main()
