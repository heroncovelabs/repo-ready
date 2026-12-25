import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_038 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], durations: dict[str, str] | None = None) -> str:
    durations = durations or {}
    body = []
    for name, status in cases.items():
        time = durations.get(name, "0.1")
        child = {
            PASSED: "",
            FAILED: '<failure message="boom"/>',
            SKIPPED: "<skipped/>",
        }[status]
        body.append(
            f'<testcase classname="pkg.Mod" name="{name}" time="{time}">'
            f"{child}</testcase>"
        )
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_ids(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a.B" name="ok" time="1.5"/>'
            '<testcase classname="a.B" name="bad"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            [(r.test_id, r.status, r.duration) for r in results],
            [("a.B.ok", PASSED, 1.5), ("a.B.bad", FAILED, 0.0), ("skip", SKIPPED, 0.0)],
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="x" tests="0"/>'), [])
        report = analyze_reports(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(
            json.loads(render_json(report)),
            {"runs": 2, "skipped_only": [], "tests": []},
        )

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]>'
            '<testsuites><testcase name="&x;"/></testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", '<testsuite><testcase time="x" name="a"/></testsuite>']:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            {"stable": PASSED, "broken": FAILED, "flip": PASSED, "regress": PASSED, "skippy": SKIPPED},
            {"stable": PASSED, "broken": FAILED, "flip": FAILED, "regress": PASSED, "skippy": SKIPPED},
            {"stable": PASSED, "broken": FAILED, "flip": PASSED, "regress": FAILED, "skippy": SKIPPED},
        ]
        self.report = analyze_reports([_report(run) for run in runs])
        self.by_id = {t.test_id.rsplit(".", 1)[1]: t for t in self.report.tests}

    def test_classifies_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["flip"].classification, FLAKY)
        self.assertEqual(self.by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["flip"].transitions, 2)
        self.assertEqual(self.by_id["regress"].transitions, 1)
        self.assertEqual(self.by_id["flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["regress"].outcomes, (PASSED, PASSED, FAILED))

    def test_recovered_failure_is_flaky(self) -> None:
        report = analyze_reports(
            [_report({"t": FAILED}), _report({"t": PASSED})]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_excluded_from_rate(self) -> None:
        report = analyze_reports(
            [_report({"t": PASSED}), _report({"t": SKIPPED}), _report({"t": FAILED})]
        )
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_skip_only_tests_listed_separately(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.Mod.skippy",))
        self.assertNotIn("skippy", self.by_id)

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [
            _report({"t": PASSED}, {"t": str(seconds)}) for seconds in range(1, 21)
        ]
        self.assertEqual(analyze_reports(reports).tests[0].duration_p95, 19.0)
        reports.append(_report({"t": SKIPPED}, {"t": "999"}))
        self.assertEqual(analyze_reports(reports).tests[0].duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [t.test_id.rsplit(".", 1)[1] for t in self.report.tests],
            ["flip", "regress", "broken", "stable"],
        )


class RenderTests(unittest.TestCase):
    def _runs(self) -> list[str]:
        return [
            _report({"b": PASSED, "a": FAILED}),
            _report({"a": PASSED, "b": PASSED}),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_reports(self._runs()))
        self.assertEqual(first, render_json(analyze_reports(self._runs())))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["test_id"], "pkg.Mod.a")
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["rank"], 1)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_reports(self._runs()))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertTrue(lines[2].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.Mod.a` | flaky | 1/2 | 1 | 1 | 0 | 1 | 0.100 |",
        )
        self.assertIn("| 2 | `pkg.Mod.b` | stable_pass | 1/1 |", lines[5])

    def test_markdown_escapes_pipes(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        self.assertIn("`a\\|b`", render_markdown(analyze_reports([xml])))


if __name__ == "__main__":
    unittest.main()
