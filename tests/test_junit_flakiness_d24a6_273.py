import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_273 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body[outcome]}</testcase>'


def run(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = run(
            case("a", PASSED, "0.5"),
            case("b", FAILED, "2"),
            case("c", SKIPPED),
            '<testcase classname="pkg" name="d"><error/></testcase>',
        )
        outcomes = parse_junit_run(xml)
        self.assertEqual(
            {key: value.status for key, value in outcomes.items()},
            {"pkg.a": PASSED, "pkg.b": FAILED, "pkg.c": SKIPPED, "pkg.d": FAILED},
        )
        self.assertEqual(outcomes["pkg.a"].duration, 0.5)
        self.assertEqual(outcomes["pkg.d"].duration, 0.0)

    def test_single_testsuite_root(self) -> None:
        outcomes = parse_junit_run(f"<testsuite>{case('a')}</testsuite>")
        self.assertEqual(list(outcomes), ["pkg.a"])

    def test_duplicate_case_keeps_worst_status(self) -> None:
        outcomes = parse_junit_run(run(case("a", PASSED, "3"), case("a", FAILED, "1")))
        self.assertEqual(outcomes["pkg.a"].status, FAILED)
        self.assertEqual(outcomes["pkg.a"].duration, 3.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run(run()), {})
        self.assertEqual(analyze_junit_runs([run(), "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- --><!ENTITY x "y"></testsuites>',
            '<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for bad in ["<testsuites>", "", "<html/>", run(case("a", time="soon"))]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(bad)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                run(case("stable", time="1"), case("broken", FAILED), case("flip"),
                    case("regress"), case("skip", SKIPPED), case("fixed", FAILED)),
                run(case("stable", time="2"), case("broken", FAILED),
                    case("flip", FAILED), case("regress"), case("skip", SKIPPED),
                    case("fixed")),
                run(case("stable", time="3"), case("broken", FAILED), case("flip"),
                    case("regress", FAILED), case("fixed")),
            ]
        )
        self.by_id = {test.identifier: test for test in self.report}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.flip"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg.fixed"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.flip"].transitions, 2)
        self.assertEqual(self.by_id["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(self.by_id["pkg.regress"].history, (PASSED, PASSED, FAILED))

    def test_regression_persisting_over_several_runs(self) -> None:
        report = analyze_junit_runs(
            [run(case("t")), run(case("t", FAILED)), run(case("t", FAILED))]
        )
        self.assertEqual(report[0].classification, NEWLY_REGRESSED)

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.by_id["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.stable"].pass_rate, Fraction(1))

    def test_skipped_and_absent_runs_are_not_executions(self) -> None:
        self.assertNotIn("pkg.skip", self.by_id)
        report = analyze_junit_runs(
            [run(case("t")), run(case("t", SKIPPED)), run(), run(case("t", FAILED))]
        )
        (test,) = report
        self.assertEqual(test.history, (PASSED, SKIPPED, SKIPPED, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 2))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 3.0)
        runs = [run(case("t", time=str(i))) for i in range(1, 21)]
        runs.append(run(case("t", SKIPPED, time="99")))
        (test,) = analyze_junit_runs(runs)
        self.assertEqual(test.duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report],
            # fixed and regress tie on flakiness and failures; identifier breaks it.
            ["pkg.flip", "pkg.fixed", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_no_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(case("b|pipe"), case("a", FAILED, "0.25")),
            run(case("b|pipe", FAILED), case("a", FAILED, "0.75")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = to_json(analyze_junit_runs(self.runs))
        self.assertEqual(text, to_json(analyze_junit_runs(self.runs)))
        payload = json.loads(text)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        first, second = payload["tests"]
        self.assertEqual(first["identifier"], "pkg.b|pipe")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(second["duration_p95"], 0.75)
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = to_markdown(analyze_junit_runs(self.runs)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.b\\|pipe | newly_regressed | 1/2 (50.00%) | 1 | 1/1 | 1.000 |"
        )
        self.assertEqual(
            lines[3], "| 2 | pkg.a | stable_fail | 0/2 (0.00%) | 2 | 0/1 | 0.750 |"
        )

    def test_empty_report_renders_header_only(self) -> None:
        self.assertEqual(len(to_markdown([]).splitlines()), 2)
        self.assertEqual(json.loads(to_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
