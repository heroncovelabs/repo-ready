import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_143 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    JUnitSecurityError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="suite">' + "".join(cases) + "</testsuite></testsuites>"
    )


def case(name: str, outcome: str = "pass", time: str = "0.1") -> str:
    body = {
        "pass": "",
        "fail": '<failure message="boom">trace</failure>',
        "error": '<error message="crash"/>',
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


class TestParseJUnitXml(unittest.TestCase):
    def test_outcomes_ids_and_durations(self) -> None:
        results = parse_junit_xml(
            junit(case("a"), case("b", "fail", "1.5"), case("c", "error"), case("d", "skip"))
        )
        self.assertEqual(
            results,
            [
                CaseResult("pkg.T::a", PASSED, 0.1),
                CaseResult("pkg.T::b", FAILED, 1.5),
                CaseResult("pkg.T::c", FAILED, 0.1),
                CaseResult("pkg.T::d", SKIPPED, 0.1),
            ],
        )

    def test_single_testsuite_root_bytes_and_missing_classname(self) -> None:
        document = b'<testsuite><testcase name="solo"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("solo", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            '<testsuites><testsuite><testcase name="&x;"/></testsuite></testsuites>',
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            "<testsuites>&lol2;</testsuites>",
            '<!doctype t SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY  x SYSTEM "http://example.invalid/">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitSecurityError):
                    parse_junit_xml(payload)

    def test_rejects_non_utf8_bytes(self) -> None:
        with self.assertRaises(JUnitSecurityError):
            parse_junit_xml("<testsuites/>".encode("utf-16"))

    def test_rejects_malformed_documents(self) -> None:
        for document in [
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="a" time="soon"/></testsuite>',
            '<testsuite><testcase name="a" time="-1"/></testsuite>',
        ]:
            with self.subTest(document=document):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(document)


class TestAggregateRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(case("stable"), case("broken", "fail"), case("regress"), case("flip", "fail")),
            junit(case("stable"), case("broken", "fail"), case("regress"), case("flip")),
            junit(case("stable"), case("broken", "error"), case("regress", "fail"), case("flip", "fail")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {stats.test_id: stats for stats in report.tests}

        self.assertEqual(report.run_count, 3)
        self.assertEqual(by_id["pkg.T::stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.T::broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.T::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.T::flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg.T::regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.T::flip"].pass_rate, Fraction(1, 3))
        self.assertEqual(by_id["pkg.T::flip"].flip_rate, Fraction(1))
        self.assertEqual(by_id["pkg.T::regress"].flip_rate, Fraction(1, 2))

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_junit_runs([junit(case("t", "fail")), junit(case("t"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        report = analyze_junit_runs(
            [
                junit(case("t"), case("never", "skip")),
                junit(case("t", "skip", "99"), case("never", "skip")),
                junit(case("t"), case("never", "skip")),
            ]
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, STABLE_PASS)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (2, 0, 1))
        self.assertEqual(stats.pass_rate, Fraction(1))
        self.assertEqual(stats.duration_p95, 0.1)
        self.assertEqual(report.skipped_only, ("pkg.T::never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)
        runs.append([CaseResult("t", PASSED, 100.0)])
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 20.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            [CaseResult("b", FAILED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", PASSED, 0), CaseResult("s", FAILED, 0)],
            [CaseResult("b", FAILED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", FAILED, 0), CaseResult("s", FAILED, 0)],
            [CaseResult("b", FAILED, 0), CaseResult("a", FAILED, 0), CaseResult("z", PASSED, 0),
             CaseResult("f", PASSED, 0)],
        ]
        report = aggregate_runs(runs)
        self.assertEqual([stats.test_id for stats in report.tests], ["f", "a", "b", "s", "z"])


class TestRendering(unittest.TestCase):
    RUNS = [
        junit(case("ok"), case("flaky|pipe", "fail", "2.0")),
        junit(case("ok"), case("flaky|pipe", "pass", "1.0")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.RUNS))
        second = render_json(analyze_junit_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T::flaky|pipe", "pkg.T::ok"])
        flaky = data["tests"][0]
        self.assertEqual(flaky["classification"], FLAKY)
        self.assertEqual(flaky["pass_rate"], 0.5)
        self.assertEqual(flaky["pass_rate_exact"], "1/2")
        self.assertEqual(flaky["duration_p95"], 2.0)
        self.assertEqual(data["summary"], {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1})

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.T::flaky\\|pipe` | flaky | 1 | 1 | 0 | 50.00% | 100.00% | 2.000 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | `pkg.T::ok` | stable_pass | 2 | 0 | 0 | 100.00% | 0.00% | 0.100 |",
        )


if __name__ == "__main__":
    unittest.main()
