import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_187 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = "pass", time: str = "0.1") -> str:
    body = {"pass": "", "fail": "<failure message='x'/>", "error": "<error/>",
            "skip": "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def by_id(results):
    return {result.identifier: result for result in results}


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            report(case("a"), case("b", "fail", "2.5"), case("c", "error"), case("d", "skip"))
        )
        self.assertEqual(
            results,
            {
                "pkg.T.a": CaseResult(PASSED, 0.1),
                "pkg.T.b": CaseResult(FAILED, 2.5),
                "pkg.T.c": CaseResult(FAILED, 0.1),
                "pkg.T.d": CaseResult(SKIPPED, 0.1),
            },
        )

    def test_bare_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_run('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(results, {"x": CaseResult(PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="s" tests="0"></testsuite>'), {})

    def test_duplicate_ids_failure_wins(self) -> None:
        results = parse_junit_run(report(case("a", "pass", "1"), case("a", "fail", "0.5")))
        self.assertEqual(results, {"pkg.T.a": CaseResult(FAILED, 1.0)})

    def test_rejects_internal_entity(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY boom "hunter2">]>\n'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY") as ctx:
            parse_junit_run(payload)
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuites>&x;</testsuites>',
            "<!doctype testsuites><testsuites/>",
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_junit_run(payload)

    def test_rejects_malformed_and_foreign_root(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                parse_junit_run(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ["abc", "-1", "nan", "inf"]:
            with self.subTest(time=time), self.assertRaises(ValueError):
                parse_junit_run(report(case("a", time=time)))

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(case("stable"), case("broken", "fail"), case("regress"), case("flaky"),
                   case("recovered", "fail")),
            report(case("stable"), case("broken", "fail"), case("regress"), case("flaky", "fail"),
                   case("recovered")),
            report(case("stable"), case("broken", "fail"), case("regress", "fail"),
                   case("flaky"), case("recovered")),
            report(case("stable"), case("broken", "fail"), case("regress", "fail"),
                   case("flaky", "fail"), case("recovered")),
        ]
        results = by_id(analyze_junit_runs(runs))
        expected = {
            "pkg.T.stable": (STABLE_PASS, "PPPP", Fraction(1), Fraction(0)),
            "pkg.T.broken": (STABLE_FAIL, "FFFF", Fraction(0), Fraction(0)),
            "pkg.T.regress": (NEWLY_REGRESSED, "PPFF", Fraction(1, 2), Fraction(1, 3)),
            "pkg.T.flaky": (FLAKY, "PFPF", Fraction(1, 2), Fraction(1)),
            "pkg.T.recovered": (FLAKY, "FPPP", Fraction(3, 4), Fraction(1, 3)),
        }
        for identifier, (classification, history, pass_rate, flip_rate) in expected.items():
            result = results[identifier]
            with self.subTest(identifier=identifier):
                self.assertEqual(result.classification, classification)
                self.assertEqual(result.history, history)
                self.assertEqual(result.pass_rate, pass_rate)
                self.assertEqual(result.flip_rate, flip_rate)

    def test_single_failing_latest_run_is_newly_regressed(self) -> None:
        results = by_id(analyze_junit_runs([report(case("a")), report(case("a", "fail"))]))
        self.assertEqual(results["pkg.T.a"].classification, NEWLY_REGRESSED)

    def test_skipped_and_absent_runs_carry_no_signal(self) -> None:
        runs = [
            report(case("a"), case("never", "skip")),
            report(case("a", "skip"), case("never", "skip")),
            report(case("never", "skip")),
            report(case("a", "fail")),
        ]
        results = by_id(analyze_junit_runs(runs))
        a = results["pkg.T.a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual(a.history, "PS-F")
        self.assertEqual((a.passed, a.failed, a.skipped), (1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))

        never = results["pkg.T.never"]
        self.assertEqual(never.classification, NEVER_EXECUTED)
        self.assertEqual(never.history, "SSS-")
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_duration_p95_nearest_rank_over_executed_runs(self) -> None:
        runs = [{"t": CaseResult(PASSED, float(seconds))} for seconds in range(1, 21)]
        runs.append({"t": CaseResult(SKIPPED, 999.0)})
        (result,) = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)

    def test_empty_inputs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            {"b": CaseResult(FAILED, 0), "a": CaseResult(FAILED, 0), "c": CaseResult(PASSED, 0),
             "z": CaseResult(PASSED, 0)},
            {"b": CaseResult(FAILED, 0), "a": CaseResult(FAILED, 0), "c": CaseResult(FAILED, 0),
             "z": CaseResult(PASSED, 0)},
        ]
        order = [result.identifier for result in classify_runs(runs)]
        self.assertEqual(order, ["c", "a", "b", "z"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.results = analyze_junit_runs(
            [
                report(case("ok", time="0.25"), case("flip"), case("never", "skip")),
                report(case("ok", time="0.5"), case("flip", "fail")),
                report(case("ok", time="0.75"), case("flip")),
            ]
        )

    def test_json_is_deterministic_and_ranked(self) -> None:
        rendered = render_json(self.results)
        self.assertEqual(rendered, render_json(self.results))
        data = json.loads(rendered)
        self.assertEqual(
            [entry["id"] for entry in data["tests"]], ["pkg.T.flip", "pkg.T.never", "pkg.T.ok"]
        )
        self.assertEqual(
            data["tests"][0],
            {
                "rank": 1,
                "id": "pkg.T.flip",
                "classification": FLAKY,
                "history": "PFP",
                "passed": 2,
                "failed": 1,
                "skipped": 0,
                "pass_rate": 0.6667,
                "flip_rate": 1.0,
                "duration_p95_s": 0.1,
            },
        )
        self.assertEqual(data["tests"][2]["duration_p95_s"], 0.75)
        self.assertIsNone(data["tests"][1]["pass_rate"])
        self.assertEqual(rendered, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_json_empty(self) -> None:
        self.assertEqual(json.loads(render_json(())), {"tests": []})

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.results).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.T.flip` | flaky | PFP | 66.67% | 100.00% | 1 | 0 | 0.100 |",
        )
        self.assertEqual(
            lines[3], "| 2 | `pkg.T.never` | skipped | S-- | n/a | 0.00% | 0 | 1 | n/a |"
        )

    def test_markdown_escapes_pipes(self) -> None:
        results = classify_runs([{"a|b": CaseResult(PASSED, 1.0)}])
        self.assertIn("`a\\|b`", render_markdown(results))


if __name__ == "__main__":
    unittest.main()
