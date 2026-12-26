import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_170 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    FlakinessReport,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'>token=hunter2</failure>",
        SKIPPED: "<skipped/>",
        "error": "<error type='RuntimeError'/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def run(*cases: str) -> str:
    return f"<testsuites><testsuite name='unit'>{''.join(cases)}</testsuite></testsuites>"


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        results = parse_junit_run(
            run(
                case("ok", time="1.5"),
                case("bad", FAILED),
                case("err", "error"),
                case("skip", SKIPPED),
            )
        )
        self.assertEqual(results["pkg.ok"], TestResult("pkg.ok", PASSED, 1.5))
        self.assertEqual(results["pkg.bad"].outcome, FAILED)
        self.assertEqual(results["pkg.err"].outcome, FAILED)
        self.assertEqual(results["pkg.skip"].outcome, SKIPPED)

    def test_bare_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_run("<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual(results, {"t": TestResult("t", PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run(run()), {})

    def test_duplicate_cases_merge_worst_outcome(self) -> None:
        results = parse_junit_run(
            run(case("t", FAILED, "1"), case("t", PASSED, "2"), case("t", SKIPPED, "0"))
        )
        self.assertEqual(results["pkg.t"], TestResult("pkg.t", FAILED, 3.0))

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "y">]><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in [
            "",
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            "<testsuite><testcase name='t' time='nan'/></testsuite>",
            "<testsuite><testcase name='t' time='abc'/></testsuite>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def analyze(self, *outcomes_per_run: dict[str, str]) -> dict[str, FlakinessReport]:
        runs = [run(*(case(n, o) for n, o in r.items())) for r in outcomes_per_run]
        return {r.test_id: r for r in analyze_junit_runs(runs)}

    def test_multi_run_transitions(self) -> None:
        reports = self.analyze(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED,
             "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED,
             "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED,
             "fixed": PASSED},
        )
        self.assertEqual(reports["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(reports["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(reports["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(reports["pkg.flip"].classification, FLAKY)
        self.assertEqual(reports["pkg.fixed"].classification, FLAKY)
        self.assertEqual(reports["pkg.flip"].flips, 2)
        self.assertEqual(reports["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(reports["pkg.regress"].history, "PPF")

    def test_regression_needs_latest_run_failing(self) -> None:
        reports = self.analyze({"t": PASSED}, {"t": FAILED}, {"t": FAILED}, {"t": PASSED})
        self.assertEqual(reports["pkg.t"].classification, FLAKY)
        reports = self.analyze({"t": PASSED}, {"t": FAILED}, {"t": FAILED})
        self.assertEqual(reports["pkg.t"].classification, NEWLY_REGRESSED)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        reports = self.analyze(
            {"t": PASSED, "only_skipped": SKIPPED},
            {"t": SKIPPED, "only_skipped": SKIPPED},
            {"only_skipped": SKIPPED},
            {"t": FAILED},
        )
        report = reports["pkg.t"]
        self.assertEqual(report.classification, NEWLY_REGRESSED)
        self.assertEqual((report.passed, report.failed, report.skipped), (1, 1, 1))
        self.assertEqual(report.pass_rate, Fraction(1, 2))
        self.assertEqual(report.history, "PS-F")
        self.assertNotIn("pkg.only_skipped", reports)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(analyze_junit_runs(["<testsuites/>", run()]), [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": TestResult("t", PASSED, float(i))} for i in range(1, 21)]
        runs.append({"t": TestResult("t", SKIPPED, 999.0)})
        (report,) = classify_runs(runs)
        self.assertEqual(report.duration_p95, 19.0)
        (single,) = classify_runs([{"t": TestResult("t", FAILED, 0.25)}])
        self.assertEqual(single.duration_p95, 0.25)

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        reports = analyze_junit_runs(
            [
                run(case("a"), case("b", FAILED), case("c"), case("d"), case("e")),
                run(case("a"), case("b", FAILED), case("c", FAILED), case("d"),
                    case("e", FAILED)),
                run(case("a"), case("b", FAILED), case("c"), case("d", FAILED),
                    case("e", FAILED)),
            ]
        )
        self.assertEqual(
            [r.test_id for r in reports],
            ["pkg.c", "pkg.e", "pkg.d", "pkg.b", "pkg.a"],
        )


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(case("z|pipe"), case("flaky", time="2")),
            run(case("z|pipe"), case("flaky", FAILED, time="4")),
        ]
        self.reports = analyze_junit_runs(self.runs)

    def test_json_is_deterministic_and_exact(self) -> None:
        text = render_json(self.reports, run_count=2)
        self.assertEqual(text, render_json(analyze_junit_runs(self.runs), 2))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["test_id"], "pkg.flaky")
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["duration_p95"], 4.0)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.reports).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.flaky | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 1 "
            "| 4.000 | `PF` |",
        )
        self.assertIn("pkg.z\\|pipe", lines[3])
        self.assertEqual(len(lines), 4)

    def test_markdown_empty(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
