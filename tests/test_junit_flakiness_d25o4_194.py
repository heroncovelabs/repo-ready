import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    UnsafeXMLError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def _case(name: str, status: str, time: float = 0.1) -> str:
    body = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def _run(**cases: str) -> str:
    inner = "".join(_case(name, status) for name, status in cases.items())
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{inner}</testsuite></testsuites>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='1.5'/>"
            "<testcase classname='a.B' name='bad' time='0.2'><failure/></testcase>"
            "<testcase classname='a.B' name='err'><error/></testcase>"
            "<testcase name='skip' time='nope'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml.encode("utf-8")),
            [
                TestOutcome("a.B::ok", PASSED, 1.5),
                TestOutcome("a.B::bad", FAILED, 0.2),
                TestOutcome("a.B::err", FAILED, 0.0),
                TestOutcome("skip", SKIPPED, 0.0),
            ],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), [])

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite name='&lol2;'/></testsuites>"
        )
        external = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuite name='&xxe;'/>"
        )
        for payload in (billion_laughs, external, billion_laughs.encode("utf-8")):
            with self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_or_foreign_documents(self) -> None:
        for payload in ("<testsuites>", "<html/>", b"\xff\xfe<a/>"):
            with self.assertRaises(ValueError):
                parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]


class AggregateRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_junit_runs(
            [
                _run(stable="passed", broken="failed", regress="passed", flip="passed"),
                _run(stable="passed", broken="failed", regress="passed", flip="failed"),
                _run(stable="passed", broken="failed", regress="failed", flip="passed"),
            ]
        )
        by_id = {s.test_id: s for s in report.tests}
        self.assertEqual(by_id["pkg.mod::stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.mod::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.mod::flip"].classification, FLAKY)
        self.assertEqual(by_id["pkg.mod::flip"].transitions, 2)
        self.assertEqual(by_id["pkg.mod::flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(by_id["pkg.mod::regress"].history, (PASSED, PASSED, FAILED))
        self.assertEqual(
            [s.test_id for s in report.tests],
            ["pkg.mod::flip", "pkg.mod::regress", "pkg.mod::broken", "pkg.mod::stable"],
        )

    def test_fixed_test_is_flaky(self) -> None:
        report = analyze_junit_runs([_run(t="failed"), _run(t="passed")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        report = analyze_junit_runs(
            [
                _run(t="passed", ghost="skipped"),
                _run(t="skipped", ghost="skipped"),
                _run(t="failed"),
            ]
        )
        (summary,) = report.tests
        self.assertEqual(summary.classification, NEWLY_REGRESSED)
        self.assertEqual(summary.pass_rate, Fraction(1, 2))
        self.assertEqual(summary.skips, 1)
        self.assertEqual(summary.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(report.skipped_only, ("pkg.mod::ghost",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestOutcome("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([TestOutcome("t", SKIPPED, 99.0)])
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_duplicate_ids_in_run_keep_worst_outcome(self) -> None:
        run = [TestOutcome("t", PASSED, 1.0), TestOutcome("t", FAILED, 2.0)]
        self.assertEqual(aggregate_runs([run]).tests[0].classification, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        for runs in ([], [[]], [parse_junit_xml("<testsuites/>")]):
            report = aggregate_runs(runs)
            self.assertEqual(report.tests, ())
            self.assertEqual(report.skipped_only, ())


class RenderingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.documents = [
            _run(b="failed", a="passed", c="skipped"),
            _run(b="passed", a="passed", c="skipped"),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = report_to_json(analyze_junit_runs(self.documents))
        self.assertEqual(first, report_to_json(analyze_junit_runs(self.documents)))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.mod::c"])
        top = payload["tests"][0]
        self.assertEqual(top["test_id"], "pkg.mod::b")
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["pass_rate"], 0.5)
        self.assertEqual(top["pass_rate_exact"], "1/2")
        self.assertEqual(list(top), sorted(top))

    def test_markdown_table(self) -> None:
        markdown = report_to_markdown(analyze_junit_runs(self.documents))
        self.assertIn("| 1 | `pkg.mod::b` | flaky | 50.0% (1/2) | 1 | 1.00 | 0.100 |", markdown)
        self.assertIn("| 2 | `pkg.mod::a` | stable_pass | 100.0% (2/2) | 0 | 0.00 | 0.100 |", markdown)
        self.assertIn("- `pkg.mod::c`", markdown)

    def test_markdown_empty_report(self) -> None:
        markdown = report_to_markdown(aggregate_runs([]))
        self.assertIn("_No executed tests._", markdown)


if __name__ == "__main__":
    unittest.main()
