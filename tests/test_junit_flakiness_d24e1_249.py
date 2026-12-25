import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_249 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)

OUTCOME_BODY = {
    "P": "",
    "F": "<failure message='boom'/>",
    "E": "<error type='RuntimeError'/>",
    "S": "<skipped/>",
}


def junit(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit report from ``(name, outcome letter, time)`` triples."""
    body = "".join(
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        f"{OUTCOME_BODY[outcome]}</testcase>"
        for name, outcome, time in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def verdicts_by_id(runs):
    return {verdict.test_id: verdict for verdict in analyze_runs(runs).verdicts}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            junit(("a", "P", 0.5), ("b", "F", 1.0), ("c", "E", 2.0), ("d", "S", 0))
        )
        self.assertEqual(
            results,
            {
                "pkg.a": CaseResult(PASSED, 0.5),
                "pkg.b": CaseResult(FAILED, 1.0),
                "pkg.c": CaseResult(FAILED, 2.0),
                "pkg.d": CaseResult(SKIPPED, 0.0),
            },
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testcase classname="k" name="t" time="1.5">'
            "<failure/></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), {"k.t": CaseResult(FAILED, 1.5)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), {})

    def test_duplicate_reports_keep_worst_outcome(self) -> None:
        results = parse_junit_run(junit(("a", "P", 0.2), ("a", "F", 0.1)))
        self.assertEqual(results, {"pkg.a": CaseResult(FAILED, 0.2)})

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class AnalyzeRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(("ok", "P", 1), ("bad", "F", 1), ("reg", "P", 1), ("flip", "P", 1)),
            junit(("ok", "P", 2), ("bad", "F", 2), ("reg", "P", 2), ("flip", "F", 2)),
            junit(("ok", "P", 3), ("bad", "E", 3), ("reg", "F", 3), ("flip", "P", 3)),
            junit(("ok", "P", 4), ("bad", "F", 4), ("reg", "F", 4), ("flip", "F", 4)),
        ]
        verdicts = verdicts_by_id(runs)
        self.assertEqual(verdicts["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(verdicts["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(verdicts["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(verdicts["pkg.flip"].classification, FLAKY)

        reg = verdicts["pkg.reg"]
        self.assertEqual((reg.passes, reg.failures, reg.flips), (2, 2, 1))
        self.assertEqual(reg.pass_rate, Fraction(1, 2))
        self.assertEqual(reg.history, "PPFF")
        self.assertEqual(verdicts["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(verdicts["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(verdicts["pkg.bad"].pass_rate, Fraction(0))

    def test_recovery_after_failure_is_flaky(self) -> None:
        verdicts = verdicts_by_id([junit(("t", "F", 1)), junit(("t", "P", 1))])
        self.assertEqual(verdicts["pkg.t"].classification, FLAKY)

    def test_exact_pass_rate(self) -> None:
        runs = [junit(("t", outcome, 1)) for outcome in "PFPPPPF"]
        self.assertEqual(verdicts_by_id(runs)["pkg.t"].pass_rate, Fraction(5, 7))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(("t", "P", seconds)) for seconds in range(20, 0, -1)]
        self.assertEqual(verdicts_by_id(runs)["pkg.t"].duration_p95, 19.0)
        single = verdicts_by_id([junit(("t", "P", 0.25))])
        self.assertEqual(single["pkg.t"].duration_p95, 0.25)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        runs = [
            junit(("t", "P", 1), ("never", "S", 0)),
            junit(("t", "S", 0), ("never", "S", 0)),
            junit(("other", "P", 1)),
            junit(("t", "F", 5)),
        ]
        report = analyze_runs(runs)
        verdict = {v.test_id: v for v in report.verdicts}["pkg.t"]
        self.assertEqual(verdict.history, "PS-F")
        self.assertEqual(verdict.skips, 1)
        self.assertEqual(verdict.pass_rate, Fraction(1, 2))
        self.assertEqual(verdict.classification, NEWLY_REGRESSED)
        self.assertEqual(verdict.duration_p95, 5.0)
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_empty_suites_and_no_runs(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.verdicts, report.skipped_only), (2, (), ()))
        self.assertEqual(analyze_runs([]).verdicts, ())

    def test_ranked_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            junit(("b", "F", 1), ("a", "F", 1), ("c", "P", 1), ("d", "P", 1)),
            junit(("b", "F", 1), ("a", "F", 1), ("c", "F", 1), ("d", "P", 1)),
            junit(("b", "F", 1), ("a", "F", 1), ("c", "P", 1), ("d", "F", 1)),
        ]
        ranked = [verdict.test_id for verdict in analyze_runs(runs).verdicts]
        self.assertEqual(ranked, ["pkg.c", "pkg.d", "pkg.a", "pkg.b"])


class RenderTest(unittest.TestCase):
    RUNS = [
        junit(("z", "P", 1), ("y|pipe", "P", 2), ("s", "S", 0)),
        junit(("z", "F", 1), ("y|pipe", "P", 2), ("s", "S", 0)),
        junit(("z", "P", 3), ("y|pipe", "P", 2)),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_runs(self.RUNS)
        rendered = report_to_json(report)
        self.assertEqual(rendered, report_to_json(analyze_runs(list(self.RUNS))))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["pkg.s"])
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 3.0,
                "failures": 1,
                "flakiness": "1",
                "flips": 2,
                "history": "PFP",
                "pass_rate": "2/3",
                "passes": 2,
                "skips": 0,
                "test_id": "pkg.z",
            },
        )
        self.assertEqual(payload["tests"][1]["test_id"], "pkg.y|pipe")

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.z | flaky | 2/3 (66.67%) | 1 | 1 | 3.000 | `PFP` |"
        )
        self.assertEqual(
            lines[3],
            "| 2 | pkg.y\\|pipe | stable_pass | 3/3 (100.00%) | 0 | 0 | 2.000 | `PPP` |",
        )
        self.assertEqual(lines[-1], "Skipped in every run: pkg.s")

    def test_markdown_for_empty_report(self) -> None:
        markdown = report_to_markdown(analyze_runs(["<testsuites/>"]))
        self.assertEqual(len(markdown.splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
