import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_050 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def case(name: str, status: str, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def report(*cases: str) -> str:
    return (
        '<?xml version="1.0"?>\n<testsuites><testsuite name="unit">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def by_id(result):
    return {test.identifier: test for test in result.tests}


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        outcomes = parse_junit_run(
            report(
                case("b", PASSED, "1.5"),
                case("a", FAILED),
                case("c", "error"),
                case("d", SKIPPED),
            )
        )
        self.assertEqual(
            outcomes,
            (
                TestOutcome("pkg.a", FAILED, 0.1),
                TestOutcome("pkg.b", PASSED, 1.5),
                TestOutcome("pkg.c", FAILED, 0.1),
                TestOutcome("pkg.d", SKIPPED, 0.1),
            ),
        )

    def test_single_testsuite_root_and_missing_time(self) -> None:
        outcomes = parse_junit_run('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(outcomes, (TestOutcome("t", PASSED, 0.0),))

    def test_empty_suites_yield_no_outcomes(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite tests="0"/></testsuites>'), ()
        )

    def test_duplicate_cases_merge_worst_status(self) -> None:
        outcomes = parse_junit_run(
            report(case("t", FAILED, "1"), case("t", PASSED, "2"))
        )
        self.assertEqual(outcomes, (TestOutcome("pkg.t", FAILED, 3.0),))

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]>'
            "<testsuites>&a;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY a "b"></testsuites>',
            '<!-- c --><!DOCTYPE testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_documents(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(ValueError):
            parse_junit_run(report(case("t", PASSED, "-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(
                case("steady", PASSED),
                case("broken", FAILED),
                case("regress", PASSED),
                case("flip", PASSED),
                case("fixed", FAILED),
            ),
            report(
                case("steady", PASSED),
                case("broken", FAILED),
                case("regress", PASSED),
                case("flip", FAILED),
                case("fixed", PASSED),
            ),
            report(
                case("steady", PASSED),
                case("broken", FAILED),
                case("regress", FAILED),
                case("flip", PASSED),
                case("fixed", PASSED),
            ),
            report(
                case("steady", PASSED),
                case("broken", FAILED),
                case("regress", FAILED),
                case("flip", FAILED),
                case("fixed", PASSED),
            ),
        ]
        tests = by_id(analyze_junit_runs(runs))
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)

        self.assertEqual(tests["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.fixed"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(tests["pkg.regress"].flakiness, Fraction(1, 3))
        self.assertEqual(
            tests["pkg.flip"].history, (PASSED, FAILED, PASSED, FAILED)
        )

    def test_regression_that_recovers_is_flaky(self) -> None:
        history = [PASSED, FAILED, PASSED]
        runs = [[TestOutcome("t", status, 0.0)] for status in history]
        self.assertEqual(classify_runs(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            [TestOutcome("t", PASSED, 1.0), TestOutcome("never", SKIPPED, 0.0)],
            [TestOutcome("t", SKIPPED, 0.0), TestOutcome("never", SKIPPED, 0.0)],
            [],  # absent counts as skipped
            [TestOutcome("t", PASSED, 2.0)],
        ]
        result = classify_runs(runs)
        self.assertEqual([test.identifier for test in result.tests], ["t"])
        test = result.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.history, (PASSED, SKIPPED, SKIPPED, PASSED))
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 2))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.duration_p95, 2.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestOutcome("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs = [[TestOutcome("t", PASSED, float(i))] for i in range(1, 11)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 10.0)

    def test_empty_inputs(self) -> None:
        self.assertEqual(classify_runs([]).tests, ())
        result = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(result.run_count, 2)
        self.assertEqual(result.tests, ())

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        histories = {
            "stable": [PASSED, PASSED, PASSED],
            "dead": [FAILED, FAILED, FAILED],
            "z_flip": [PASSED, FAILED, PASSED],
            "a_flip": [FAILED, PASSED, FAILED],
            "regress": [PASSED, PASSED, FAILED],
        }
        runs = [
            [
                TestOutcome(name, statuses[i], 0.0)
                for name, statuses in histories.items()
            ]
            for i in range(3)
        ]
        order = [test.identifier for test in classify_runs(runs).tests]
        self.assertEqual(order, ["a_flip", "z_flip", "regress", "dead", "stable"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(case("a|b", PASSED, "0.5"), case("ok", PASSED)),
            report(case("a|b", FAILED, "1.25"), case("ok", PASSED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(
            payload["counts"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(payload["run_count"], 2)
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a|b")
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness"], "1")
        self.assertEqual(first["duration_p95"], 1.25)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.runs))
        self.assertEqual(
            text.splitlines(),
            [
                "# Flaky test triage (2 runs)",
                "",
                "| Rank | Test | Classification | Pass rate | Failures "
                "| Flakiness | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
                "| 1 | `pkg.a\\|b` | newly_regressed | 1/2 | 1 | 1 | 1.250 |",
                "| 2 | `pkg.ok` | stable_pass | 2/2 | 0 | 0 | 0.100 |",
            ],
        )

    def test_markdown_empty_report(self) -> None:
        text = render_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", text)


if __name__ == "__main__":
    unittest.main()
