import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_225 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS = "pass"
FAIL = "fail"
SKIP = "skip"


def junit(cases: dict[str, tuple[str, float]]) -> str:
    """Build a JUnit document mapping ``name`` to ``(kind, time)``."""
    body = []
    for name, (kind, time) in cases.items():
        inner = {
            PASS: "",
            FAIL: "<failure message='boom'/>",
            SKIP: "<skipped/>",
        }[kind]
        body.append(f'<testcase classname="pkg" name="{name}" time="{time}">{inner}</testcase>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'
    )


def by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        doc = (
            "<testsuites>"
            '<testsuite name="a">'
            '<testcase classname="pkg.A" name="ok" time="0.5"/>'
            '<testcase classname="pkg.A" name="bad" time="1"><failure/></testcase>'
            '<testcase classname="pkg.A" name="err"><error/></testcase>'
            "</testsuite>"
            '<testsuite name="b"><testcase name="skip"><skipped/></testcase></testsuite>'
            "</testsuites>"
        )
        self.assertEqual(
            parse_junit_run(doc),
            (
                TestResult("pkg.A.bad", FAILED, 1.0),
                TestResult("pkg.A.err", FAILED, 0.0),
                TestResult("pkg.A.ok", PASSED, 0.5),
                TestResult("skip", SKIPPED, 0.0),
            ),
        )

    def test_accepts_bare_testsuite_and_bytes(self) -> None:
        doc = b'<testsuite><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_run(doc), (TestResult("t", PASSED, 2.0),))

    def test_repeated_test_keeps_worst_outcome(self) -> None:
        doc = (
            "<testsuite>"
            '<testcase name="t"/><testcase name="t"><failure/></testcase>'
            '<testcase name="t"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(doc), (TestResult("t", FAILED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="x"/></testsuites>'), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype t><testsuites/>',
            '<testsuites><!-- <!ENTITY y "z"> --></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)

    def test_rejects_malformed_documents(self) -> None:
        payloads = [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            b"\xff\xfe<testsuite/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)


class ClassifyTests(unittest.TestCase):
    def runs(self, *docs: dict[str, tuple[str, float]]):
        return [parse_junit_run(junit(doc)) for doc in docs]

    def test_multi_run_transitions(self) -> None:
        report = classify_runs(
            self.runs(
                {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (PASS, 1), "flap": (PASS, 1)},
                {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (PASS, 1), "flap": (FAIL, 1)},
                {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (FAIL, 1), "flap": (PASS, 1)},
                {"steady": (PASS, 1), "broken": (FAIL, 1), "regress": (FAIL, 1), "flap": (FAIL, 1)},
            )
        )
        tests = by_id(report)
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flap"].classification, FLAKY)
        self.assertEqual(tests["pkg.flap"].flips, 3)
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.flap", "pkg.regress", "pkg.broken", "pkg.steady"],
        )

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = classify_runs(self.runs({"t": (FAIL, 1)}, {"t": (PASS, 1)}))
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        report = classify_runs(
            self.runs(
                {"t": (PASS, 1), "never": (SKIP, 0)},
                {"t": (SKIP, 0), "never": (SKIP, 0)},
                {"t": (FAIL, 3), "never": (SKIP, 0)},
            )
        )
        self.assertEqual([test.test_id for test in report.tests], ["pkg.t"])
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([TestResult("t", PASSED, 100.0)])
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 20.0)

    def test_failure_count_breaks_flip_ties(self) -> None:
        report = classify_runs(
            self.runs(
                {"a": (PASS, 1), "b": (PASS, 1)},
                {"a": (PASS, 1), "b": (FAIL, 1)},
                {"a": (FAIL, 1), "b": (FAIL, 1)},
            )
        )
        self.assertEqual([test.test_id for test in report.tests], ["pkg.b", "pkg.a"])
        self.assertEqual([test.flips for test in report.tests], [1, 1])

    def test_no_runs_or_empty_suites(self) -> None:
        self.assertEqual(classify_runs([]).tests, ())
        report = classify_runs([parse_junit_run("<testsuites/>")])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                parse_junit_run(junit({"ok": (PASS, 0.25), "flap": (FAIL, 2.0)})),
                parse_junit_run(junit({"ok": (PASS, 0.5), "flap": (PASS, 1.0)})),
                parse_junit_run(junit({"ok": (PASS, 0.75), "flap": (PASS, 1.5)})),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 2.0,
                "failures": 1,
                "flips": 1,
                "pass_rate": 0.6667,
                "pass_rate_exact": "2/3",
                "passes": 2,
                "skips": 0,
                "test_id": "pkg.flap",
            },
        )
        self.assertEqual(payload["tests"][1]["test_id"], "pkg.ok")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "# Flaky test triage (3 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flips | Skips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.flap` | flaky | 66.67% | 1 | 1 | 0 | 2.000 |\n"
            "| 2 | `pkg.ok` | stable_pass | 100.00% | 0 | 0 | 0 | 0.750 |\n",
        )

    def test_markdown_empty_report_and_pipe_escaping(self) -> None:
        self.assertIn("_no executed tests_", render_markdown(classify_runs([])))
        report = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
