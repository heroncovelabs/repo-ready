import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_101 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    analyze_runs,
    classify,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(**outcomes: str) -> str:
    """Build a JUnit document; values are 'pass', 'fail', 'error' or 'skip'."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='boom'/>",
        "skip": "<skipped/>",
    }
    cases = "".join(
        f"<testcase classname='pkg.T' name='{name}' time='0.5'>{bodies[kind]}</testcase>"
        for name, kind in outcomes.items()
    )
    return f"<testsuites><testsuite name='s'>{cases}</testsuite></testsuites>"


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        doc = (
            "<?xml version='1.0'?><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='1.25'/>"
            "<testcase classname='a.B' name='bad'><failure/></testcase>"
            "<testcase name='err'><error/></testcase>"
            "<testcase classname='a.B' name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        results = parse_junit_xml(doc)
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [
                ("a.B.ok", PASSED),
                ("a.B.bad", FAILED),
                ("err", FAILED),
                ("a.B.skip", SKIPPED),
            ],
        )
        self.assertEqual(results[0].duration, 1.25)
        self.assertEqual(results[1].duration, 0.0)

    def test_accepts_bytes(self) -> None:
        results = parse_junit_xml(_suite(t="pass").encode("utf-8"))
        self.assertEqual(results[0].identifier, "pkg.T.t")

    def test_rerun_within_run_merges_to_failure(self) -> None:
        doc = (
            "<testsuite>"
            "<testcase name='t' time='1'><failure/></testcase>"
            "<testcase name='t' time='2'/>"
            "</testsuite>"
        )
        (result,) = parse_junit_xml(doc)
        self.assertEqual((result.status, result.duration), (FAILED, 2.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuite name='s' tests='0'/>"), [])

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'boom'>]>"
            "<testsuites>&x;</testsuites>",
            "<!DOCTYPE testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<!-- c --><!doctype testsuites><testsuites/>",
            "<testsuites><!ENTITY x 'y'></testsuites>",
            b"<!DOCTYPE t [<!ENTITY a 'aaaa'>]><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='soon'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            b"\xff\xfe<testsuite/>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def test_classifications(self) -> None:
        cases = {
            (PASSED, PASSED): STABLE_PASS,
            (FAILED,): STABLE_FAIL,
            (PASSED, PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for history, expected in cases.items():
            with self.subTest(history=history):
                self.assertEqual(classify(history), expected)

    def test_rejects_empty_history(self) -> None:
        with self.assertRaises(ValueError):
            classify(())


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _suite(stable="pass", broken="fail", regress="pass", flip="pass",
                   skipped="skip", gappy="pass"),
            _suite(stable="pass", broken="fail", regress="pass", flip="fail",
                   skipped="skip", gappy="skip"),
            _suite(stable="pass", broken="error", regress="fail", flip="pass",
                   skipped="skip"),
            _suite(stable="pass", broken="fail", regress="fail", flip="fail",
                   skipped="skip", gappy="pass"),
        ]
        self.report = analyze_runs(self.runs)

    def by_id(self):
        return {t.identifier.split(".")[-1]: t for t in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self.by_id()
        self.assertEqual(tests["stable"].classification, STABLE_PASS)
        self.assertEqual(tests["broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["flip"].classification, FLAKY)
        self.assertEqual(tests["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["flip"].flakiness, Fraction(1))
        self.assertEqual(tests["regress"].flakiness, Fraction(1, 3))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        gappy = self.by_id()["gappy"]
        self.assertEqual(gappy.classification, STABLE_PASS)
        self.assertEqual(gappy.history, (PASSED, SKIPPED, None, PASSED))
        self.assertEqual((gappy.executed, gappy.skips), (2, 1))
        self.assertEqual(gappy.pass_rate, Fraction(1))
        self.assertEqual(self.report.unexecuted, ("pkg.T.skipped",))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [t.identifier.split(".")[-1] for t in self.report.tests]
        self.assertEqual(ranked, ["flip", "regress", "broken", "gappy", "stable"])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            f"<testsuite><testcase name='t' time='{i}'/></testsuite>"
            for i in range(1, 21)
        ]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = analyze_runs(runs[:1]).tests
        self.assertEqual(single.duration_p95, 1.0)

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(analyze_runs(self.runs)))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["runs"], 4)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 2},
        )
        first = payload["tests"][0]
        self.assertEqual(
            first,
            {
                "rank": 1,
                "id": "pkg.T.flip",
                "classification": FLAKY,
                "history": "PFPF",
                "passes": 2,
                "failures": 2,
                "skips": 0,
                "executed": 4,
                "pass_rate": "1/2",
                "flakiness": "1",
                "duration_p95_s": 0.5,
            },
        )
        self.assertEqual(payload["unexecuted"], ["pkg.T.skipped"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.report)
        self.assertIn("Runs analyzed: 4", markdown)
        self.assertIn(
            "| 1 | `pkg.T.flip` | flaky | 1/2 (50.00%) | 2 | 1 | 0.500 | `PFPF` |",
            markdown,
        )
        self.assertIn("- `pkg.T.skipped`", markdown)
        self.assertLess(markdown.index("pkg.T.regress"), markdown.index("pkg.T.broken"))

    def test_empty_runs(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuite tests='0'/>"])
        self.assertEqual((report.run_count, report.tests, report.unexecuted), (2, (), ()))
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_runs(["<testsuite><testcase name='a|b'/></testsuite>"])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
