import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_388 import (
    FAILED,
    FLAKY,
    MISSING,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit document from ``{name: "pass" | "fail" | "error" | "skip"}``."""
    bodies = {
        "pass": "",
        "fail": '<failure message="boom"/>',
        "error": '<error message="crash"/>',
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg.T" name="{name}" time="1.0">{bodies[kind]}</testcase>'
        for name, kind in cases.items()
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseJUnitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        document = """<testsuite name="s">
            <testcase classname="a.B" name="ok" time="0.25"/>
            <testcase classname="a.B" name="bad" time="1.5"><failure/></testcase>
            <testcase classname="a.B" name="err"><error/></testcase>
            <testcase name="skip" time="0"><skipped/></testcase>
        </testsuite>"""
        self.assertEqual(
            parse_junit_run(document),
            {
                "a.B.ok": CaseResult(PASSED, 0.25),
                "a.B.bad": CaseResult(FAILED, 1.5),
                "a.B.err": CaseResult(FAILED, None),
                "skip": CaseResult(SKIPPED, 0.0),
            },
        )

    def test_accepts_bytes(self) -> None:
        document = b'<?xml version="1.0" encoding="UTF-8"?><testsuites><testsuite><testcase name="t"/></testsuite></testsuites>'
        self.assertEqual(parse_junit_run(document), {"t": CaseResult(PASSED, None)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="empty" tests="0"></testsuite>'), {})

    def test_duplicate_case_failure_wins(self) -> None:
        document = """<testsuite>
            <testcase name="t" time="1"><failure/></testcase>
            <testcase name="t" time="2"/>
        </testsuite>"""
        self.assertEqual(parse_junit_run(document), {"t": CaseResult(FAILED, 3.0)})

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", '<testsuite><testcase time="1"/></testsuite>',
                        '<testsuite><testcase name="t" time="abc"/></testsuite>',
                        '<testsuite><testcase name="t" time="-1"/></testsuite>',
                        b"\xff\xfe<testsuites/>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_run(payload)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"steady": "pass", "broken": "fail", "flip": "pass", "regress": "pass", "recover": "fail"}),
            _report({"steady": "pass", "broken": "error", "flip": "fail", "regress": "pass", "recover": "pass"}),
            _report({"steady": "pass", "broken": "fail", "flip": "pass", "regress": "fail", "recover": "pass"}),
            _report({"steady": "pass", "broken": "fail", "flip": "fail", "regress": "fail", "recover": "pass"}),
        ]
        tests = _by_id(analyze_junit_runs(runs))

        self.assertEqual(tests["pkg.T.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.T.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.T.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T.recover"].classification, FLAKY)

        flip = tests["pkg.T.flip"]
        self.assertEqual((flip.passed, flip.failed, flip.flips), (2, 2, 3))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.T.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.T.recover"].pass_rate, Fraction(3, 4))
        self.assertEqual(tests["pkg.T.broken"].pass_rate, Fraction(0))

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            _report({"flip": "pass", "regress": "pass", "broken": "fail", "ok": "pass", "also_broken": "fail"}),
            _report({"flip": "fail", "regress": "fail", "broken": "fail", "ok": "pass", "also_broken": "fail"}),
            _report({"flip": "pass", "regress": "fail", "broken": "fail", "ok": "pass", "also_broken": "fail"}),
        ]
        order = [test.test_id for test in analyze_junit_runs(runs).tests]
        self.assertEqual(
            order,
            ["pkg.T.flip", "pkg.T.regress", "pkg.T.also_broken", "pkg.T.broken", "pkg.T.ok"],
        )

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        runs = [
            _report({"t": "pass", "never": "skip"}),
            _report({"t": "skip", "never": "skip"}),
            _report({"never": "skip"}),
            _report({"t": "fail", "never": "skip"}),
        ]
        report = analyze_junit_runs(runs)
        test = _by_id(report)["pkg.T.t"]
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, MISSING, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.T.never",))
        self.assertNotIn("pkg.T.never", _by_id(report))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [{"t": CaseResult(PASSED, float(seconds))} for seconds in range(20, 0, -1)]
        runs.append({"t": CaseResult(SKIPPED, 999.0)})
        runs.append({"t": CaseResult(PASSED, None)})
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        self.assertIsNone(classify_runs([{"t": CaseResult(PASSED, None)}]).tests[0].duration_p95)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            report = analyze_junit_runs(runs)
            self.assertEqual((report.tests, report.skipped_only), ((), ()))
        self.assertIn("_no executed tests_", render_markdown(analyze_junit_runs(["<testsuites/>"])))


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_junit_runs(
            [
                _report({"a|b": "pass", "flip": "fail", "never": "skip"}),
                _report({"a|b": "pass", "flip": "pass", "never": "skip"}),
                _report({"a|b": "pass", "flip": "fail", "never": "skip"}),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["summary"], {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1})
        self.assertEqual(payload["skipped_only"], ["pkg.T.never"])
        first = payload["tests"][0]
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "failed": 2,
                "flip_rate": "1",
                "flips": 2,
                "outcomes": [FAILED, PASSED, FAILED],
                "pass_rate": "1/3",
                "passed": 1,
                "rank": 1,
                "skipped": 0,
                "test_id": "pkg.T.flip",
            },
        )
        self.assertEqual(payload["tests"][1]["test_id"], "pkg.T.a|b")

    def test_markdown_table(self) -> None:
        rendered = render_markdown(self.report)
        self.assertEqual(rendered, render_markdown(self.report))
        lines = rendered.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | `pkg.T.flip` | flaky | 33.33% (1/3) | 1 | 2 | 0 | 2 | 1.000 |"
        )
        self.assertEqual(
            lines[5], "| 2 | `pkg.T.a\\|b` | stable_pass | 100.00% (1) | 3 | 0 | 0 | 0 | 1.000 |"
        )
        self.assertTrue(rendered.endswith("- `pkg.T.never`\n"))


if __name__ == "__main__":
    unittest.main()
