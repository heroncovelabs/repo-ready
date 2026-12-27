import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_017 import (
    FAILED,
    FLAKY,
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


def junit(**cases: str) -> str:
    """Build a one-suite report; values are 'pass', 'fail', 'error' or 'skip'."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error type='RuntimeError'/>",
        "skip": "<skipped/>",
    }
    rows = "".join(
        f"<testcase classname='pkg' name='{name}' time='0.5'>{bodies[kind]}</testcase>"
        for name, kind in cases.items()
    )
    return f"<testsuites><testsuite name='unit'>{rows}</testsuite></testsuites>"


def run(*outcomes: tuple[str, str, float | None]) -> tuple[CaseResult, ...]:
    return tuple(CaseResult(name, status, duration) for name, status, duration in outcomes)


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_identifiers_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0'?><testsuites xmlns='urn:x'><testsuite>"
            "<testcase classname='a.B' name='ok' time='1.25'/>"
            "<testcase classname='a.B' name='bad' time='oops'><failure/></testcase>"
            "<testcase name='err'><error/></testcase>"
            "<testcase classname='a.B' name='skip' time='-1'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("a.B.ok", PASSED, 1.25),
                CaseResult("a.B.bad", FAILED, None),
                CaseResult("err", FAILED, None),
                CaseResult("a.B.skip", SKIPPED, None),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuite name='x' tests='0'></testsuite>"), ())

    def test_rejects_entity_and_doctype_declarations(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'boom'>]>"
            "<testsuites><testcase name='&x;'/></testsuites>",
            "<!doctype testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for payload in ("", "<testsuites>", "<html/>"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def classify(self, *statuses: str) -> str:
        report = classify_runs([run(("t", status, None)) for status in statuses])
        return report.tests[0].classification

    def test_multi_run_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for statuses, expected in cases.items():
            with self.subTest(statuses=statuses):
                self.assertEqual(self.classify(*statuses), expected)

    def test_skipped_outcomes_are_not_executions(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        report = classify_runs(
            [
                run(("t", PASSED, 1.0), ("never", SKIPPED, 0.0)),
                run(("t", SKIPPED, 99.0), ("never", SKIPPED, None)),
            ]
        )
        (test,) = report.tests
        self.assertEqual((test.passes, test.failures, test.skips), (1, 0, 1))
        self.assertEqual(test.duration_p95, 1.0)
        self.assertEqual(report.unexecuted, ("never",))

    def test_exact_pass_rate_flakiness_and_p95(self) -> None:
        runs = [run(("t", FAILED if i % 3 == 0 else PASSED, float(i))) for i in range(1, 21)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        self.assertEqual(test.transitions, 12)
        self.assertEqual(test.flakiness_score, Fraction(12, 19))
        self.assertEqual(test.duration_p95, 19.0)  # nearest rank ceil(0.95 * 20)

    def test_tests_missing_from_some_runs(self) -> None:
        report = classify_runs([run(("a", PASSED, None)), run(("b", FAILED, None))])
        self.assertEqual(
            [(t.identifier, t.classification) for t in report.tests],
            [("b", STABLE_FAIL), ("a", STABLE_PASS)],
        )
        self.assertIsNone(report.tests[0].duration_p95)

    def test_empty_inputs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.unexecuted), (0, (), ()))
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests), (2, ()))
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(
            [
                junit(flip="pass", regress="pass", broken="fail", ok="pass", once="fail"),
                junit(flip="fail", regress="fail", broken="error", ok="pass", once="pass"),
                junit(flip="pass", regress="fail", broken="fail", ok="pass", once="pass"),
            ]
        )
        self.assertEqual(
            [(t.identifier, t.classification) for t in report.tests],
            [
                ("pkg.flip", FLAKY),
                ("pkg.regress", NEWLY_REGRESSED),
                ("pkg.once", FLAKY),
                ("pkg.broken", STABLE_FAIL),
                ("pkg.ok", STABLE_PASS),
            ],
        )


class TestRendering(unittest.TestCase):
    RUNS = [
        junit(**{"z|pipe": "pass", "a": "pass", "never": "skip"}),
        junit(**{"z|pipe": "fail", "a": "pass", "never": "skip"}),
    ]

    def test_json_is_sorted_and_exact(self) -> None:
        text = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "pkg.z|pipe")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness_score"], "1/1")
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(data["unexecuted"], ["pkg.never"])

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.z\\|pipe` | newly_regressed | 50.00% (1/2) | 1 | 1/1 | 0.500 |",
        )
        self.assertEqual(
            lines[5], "| 2 | `pkg.a` | stable_pass | 100.00% (1/1) | 0 | 0/1 | 0.500 |"
        )
        self.assertTrue(text.endswith("- `pkg.never`\n"))


if __name__ == "__main__":
    unittest.main()
