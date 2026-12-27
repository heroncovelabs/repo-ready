import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_244 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report from ``{name: status}``; durations are 1s."""
    bodies = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.0">{bodies[status]}</testcase>'
        for name, status in cases.items()
    )
    return f'<testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """<?xml version="1.0"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="m.C" name="ok" time="0.25"/>
            <testcase classname="m.C" name="bad" time="1.5"><failure/></testcase>
            <testcase classname="m.C" name="err"><error/></testcase>
            <testcase name="skip"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("m.C.ok", PASSED, 0.25),
                CaseResult("m.C.bad", FAILED, 1.5),
                CaseResult("m.C.err", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- x --><!ENTITY y "z"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>", '<testsuite><testcase time="x"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report({"always_ok": PASSED, "always_bad": FAILED, "regressed": PASSED, "flaky": PASSED, "recovered": FAILED}),
            _report({"always_ok": PASSED, "always_bad": FAILED, "regressed": PASSED, "flaky": FAILED, "recovered": FAILED}),
            _report({"always_ok": PASSED, "always_bad": FAILED, "regressed": FAILED, "flaky": PASSED, "recovered": PASSED}),
            _report({"always_ok": PASSED, "always_bad": FAILED, "regressed": FAILED, "flaky": FAILED, "recovered": PASSED}),
        ]
        tests = _by_id(analyze_junit_runs(runs))
        self.assertEqual(tests["pkg.always_ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.always_bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.flaky"].transitions, 3)
        self.assertEqual(tests["pkg.recovered"].classification, FLAKY)
        self.assertEqual(tests["pkg.always_ok"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.always_bad"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.regressed"].pass_rate, Fraction(1, 2))

    def test_skipped_outcomes_do_not_affect_classification(self) -> None:
        runs = [
            _report({"a": PASSED, "never": SKIPPED}),
            _report({"a": SKIPPED, "never": SKIPPED}),
            _report({"a": PASSED}),
        ]
        report = analyze_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_skips_between_regression_still_regressed(self) -> None:
        runs = [_report({"t": PASSED}), _report({"t": SKIPPED}), _report({"t": FAILED})]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_exact_pass_rate_and_nearest_rank_p95(self) -> None:
        runs = [
            f'<testsuite><testcase name="t" time="{seconds}">{"<failure/>" if seconds == 3 else ""}</testcase></testsuite>'
            for seconds in range(1, 21)
        ]
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(19, 20))
        self.assertEqual(test.duration_p95, 19.0)
        self.assertEqual(test.classification, FLAKY)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.runs, report.tests, report.skipped_only), (2, (), ()))
        self.assertEqual(json.loads(render_json(report)), {"runs": 2, "skipped_only": [], "tests": []})


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report({"z_bad": FAILED, "flip": PASSED, "b_bad": FAILED, "ok": PASSED}),
            _report({"z_bad": FAILED, "flip": FAILED, "b_bad": FAILED, "ok": PASSED}),
            _report({"z_bad": FAILED, "flip": PASSED, "b_bad": PASSED, "ok": PASSED}),
        ]

    def test_ranked_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(self.runs)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.b_bad", "pkg.z_bad", "pkg.ok"],
        )

    def test_json_is_deterministic_and_exact(self) -> None:
        rendered = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(rendered, render_json(analyze_junit_runs(list(self.runs))))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.flip")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertTrue(lines[2].startswith("| Test | Classification | Pass rate |"))
        self.assertEqual(
            lines[4],
            "| pkg.flip | flaky | 2/3 (66.67%) | 2 | 1 | 0 | 2 | 1.000 |",
        )
        self.assertEqual(len(lines), 8)

    def test_markdown_escapes_pipes_and_lists_skipped_only(self) -> None:
        runs = [_report({"a|b": PASSED, "gone": SKIPPED})]
        markdown = render_markdown(analyze_junit_runs(runs))
        self.assertIn("| pkg.a\\|b | stable_pass |", markdown)
        self.assertTrue(markdown.endswith("Skipped in every run:\n\n- pkg.gone\n"))


if __name__ == "__main__":
    unittest.main()
