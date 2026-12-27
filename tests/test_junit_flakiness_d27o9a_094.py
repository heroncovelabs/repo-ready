import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(**cases: str) -> str:
    """Build a JUnit document; values are "passed"/"failed"/"skipped"[:time]."""
    body = []
    for name, spec in cases.items():
        outcome, _, time = spec.partition(":")
        child = {
            PASSED: "",
            FAILED: '<failure message="boom"/>',
            SKIPPED: "<skipped/>",
        }[outcome]
        body.append(
            f'<testcase classname="pkg" name="{name}" time="{time or "0.1"}">'
            f"{child}</testcase>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'
    )


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a.B" name="ok" time="1.5"/>'
            '<testcase classname="a.B" name="bad"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("a.B.ok", PASSED, 1.5),
                TestResult("a.B.bad", FAILED, 0.0),
                TestResult("err", FAILED, 0.0),
                TestResult("skip", SKIPPED, 0.0),
            ],
        )

    def test_accepts_utf8_bytes(self) -> None:
        self.assertEqual(
            parse_junit_xml(b'<testsuites><testsuite><testcase name="t"/>'
                            b"</testsuite></testsuites>"),
            [TestResult("t", PASSED, 0.0)],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite>'
            "</testsuites>"
        )
        external = (
            '<!doctype t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        bare_entity = "<testsuites><!ENTITY x 'y'></testsuites>"
        for payload in (billion_laughs, external, bare_entity):
            with self.subTest(payload=payload[:30]):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(billion_laughs.encode("utf-8"))

    def test_rejects_malformed_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b"\xff\xfe<testsuites/>")


class TestClassify(unittest.TestCase):
    def _by_id(self, report):
        return {test.test_id: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(stable="passed", broken="failed", flip="passed",
                    regress="passed", fixed="failed"),
            _report(stable="passed", broken="failed", flip="failed",
                    regress="passed", fixed="passed"),
            _report(stable="passed", broken="failed", flip="passed",
                    regress="failed", fixed="passed"),
            _report(stable="passed", broken="failed", flip="failed",
                    regress="failed", fixed="passed"),
        ]
        tests = self._by_id(analyze_reports(runs))
        self.assertEqual(tests["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)

        flip = tests["pkg.flip"]
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.transitions, 3)
        self.assertEqual(flip.flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.regress"].transitions, 1)
        self.assertEqual(tests["pkg.fixed"].pass_rate, Fraction(3, 4))

    def test_regression_must_end_failing(self) -> None:
        runs = [_report(t="passed"), _report(t="failed"), _report(t="passed")]
        self.assertEqual(analyze_reports(runs).tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded(self) -> None:
        runs = [
            _report(a="passed", b="skipped"),
            _report(a="skipped", b="skipped"),
            _report(a="failed:9"),
        ]
        report = analyze_reports(runs)
        (test_a,) = report.tests
        self.assertEqual(test_a.classification, NEWLY_REGRESSED)
        self.assertEqual(test_a.skipped, 1)
        self.assertEqual(test_a.pass_rate, Fraction(1, 2))
        self.assertEqual(test_a.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(test_a.duration_p95, 9.0)
        self.assertEqual(report.skipped_only, ("pkg.b",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        single = classify_runs([[TestResult("t", PASSED, 2.5)]])
        self.assertEqual(single.tests[0].duration_p95, 2.5)

    def test_duplicate_cases_in_run_keep_worst_outcome(self) -> None:
        run = [TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)]
        (test,) = classify_runs([run]).tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        report = analyze_reports(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_ranking_by_flip_rate_then_failures_then_id(self) -> None:
        runs = [
            _report(z_flip="passed", a_flip="failed", fail2="failed",
                    fail1="failed", ok="passed"),
            _report(z_flip="failed", a_flip="passed", fail2="failed",
                    fail1="skipped", ok="passed"),
        ]
        ranked = [test.test_id for test in analyze_reports(runs).tests]
        self.assertEqual(
            ranked,
            ["pkg.a_flip", "pkg.z_flip", "pkg.fail2", "pkg.fail1", "pkg.ok"],
        )


class TestRender(unittest.TestCase):
    RUNS = [
        _report(b="passed:0.5", a="failed:1.25"),
        _report(a="passed:0.75", b="passed:0.5"),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_reports(self.RUNS))
        second = render_json(analyze_reports(list(reversed(self.RUNS))))
        payload = json.loads(first)
        self.assertEqual(first, render_json(analyze_reports(self.RUNS)))
        self.assertEqual(
            first, json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        self.assertEqual(
            [test["test_id"] for test in json.loads(second)["tests"]],
            ["pkg.a", "pkg.b"],
        )
        top = payload["tests"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["test_id"], "pkg.a")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["duration_p95"], 1.25)
        self.assertEqual(top["history"], [FAILED, PASSED])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_reports(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.a | flaky | 1/2 (50.00%) | 1 | 1/1 | 1.250 |"
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.b | stable_pass | 1/1 (100.00%) | 0 | 0/1 | 0.500 |",
        )

    def test_markdown_escapes_pipes_and_lists_skipped(self) -> None:
        report = classify_runs(
            [[TestResult("a|b", PASSED, 0.0), TestResult("s", SKIPPED, 0.0)]]
        )
        markdown = render_markdown(report)
        self.assertIn("| a\\|b |", markdown)
        self.assertIn("Skipped in every run:\n\n- s\n", markdown)


if __name__ == "__main__":
    unittest.main()
