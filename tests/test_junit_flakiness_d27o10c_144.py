import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_144 import (
    FAILED,
    PASSED,
    SKIPPED,
    JUnitParseError,
    aggregate_runs,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1", classname="pkg.Mod"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def _history(outcomes, name="t"):
    return [_report(_case(name, outcome)) for outcome in outcomes]


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(
                _case("a"),
                _case("b", "fail", "1.5"),
                _case("c", "error"),
                _case("d", "skip"),
                _case("e", classname=""),
            )
        )
        self.assertEqual(
            [(r.test_id, r.status, r.duration) for r in results],
            [
                ("pkg.Mod.a", PASSED, 0.1),
                ("pkg.Mod.b", FAILED, 1.5),
                ("pkg.Mod.c", FAILED, 0.1),
                ("pkg.Mod.d", SKIPPED, 0.1),
                ("e", PASSED, 0.1),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b"<testsuite>" + _case("a").encode() + b"</testsuite>")
        self.assertEqual([r.test_id for r in results], ["pkg.Mod.a"])

    def test_duplicate_case_failure_wins(self) -> None:
        results = parse_junit_xml(_report(_case("a", time="1"), _case("a", "fail", "2")))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, FAILED)
        self.assertEqual(results[0].duration, 3.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE lol [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            _report('<testcase classname="x"/>'),
            _report(_case("a", time="abc")),
            _report(_case("a", time="-1")),
            _report(_case("a", time="nan")),
            b"\xff\xfe",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def classify(self, outcomes):
        (test,) = analyze_reports(_history(outcomes)).tests
        return test

    def test_multi_run_transitions(self) -> None:
        cases = {
            ("pass", "pass", "pass"): "stable_pass",
            ("fail", "error", "fail"): "stable_fail",
            ("pass", "pass", "fail"): "newly_regressed",
            ("pass", "fail", "fail"): "newly_regressed",
            ("pass", "fail", "pass"): "flaky",
            ("fail", "pass", "pass"): "flaky",
            ("fail", "pass", "fail"): "flaky",
        }
        for outcomes, expected in cases.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(self.classify(outcomes).classification, expected)

    def test_flips_and_exact_pass_rate(self) -> None:
        test = self.classify(["pass", "fail", "pass"])
        self.assertEqual(test.flips, 2)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.to_dict()["pass_rate"], "2/3")
        self.assertEqual(test.to_dict()["pass_rate_percent"], 66.67)

    def test_skipped_runs_are_ignored(self) -> None:
        test = self.classify(["pass", "skip", "fail", "skip"])
        self.assertEqual(test.classification, "newly_regressed")
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 2))
        self.assertEqual(test.history, "PSFS")
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_skipped_in_every_run(self) -> None:
        report = analyze_reports(_history(["skip", "skip"]))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.Mod.t",))

    def test_absent_runs_marked_in_history(self) -> None:
        report = analyze_reports([_report(_case("t")), _report(), _report(_case("t", "fail"))])
        (test,) = report.tests
        self.assertEqual(test.history, "P.F")
        self.assertEqual(test.classification, "newly_regressed")

    def test_empty_runs(self) -> None:
        report = aggregate_runs([])
        self.assertEqual((report.tests, report.skipped_only, report.run_count), ((), (), 0))
        self.assertIn("_no executed tests_", render_markdown(report))

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [_report(_case("t", time=str(t))) for t in range(1, 21)]
        (test,) = analyze_reports(reports).tests
        self.assertEqual(test.duration_p95, 19.0)
        reports = [_report(_case("t", time=t)) for t in ("0.5", "0.2", "0.9")]
        (test,) = analyze_reports(reports).tests
        self.assertEqual(test.duration_p95, 0.9)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        outcomes = {
            "stable": ["pass", "pass", "pass", "pass"],
            "broken": ["fail", "fail", "fail", "fail"],
            "regressed": ["pass", "pass", "fail", "fail"],
            "flaky": ["pass", "fail", "pass", "fail"],
            "wobbly": ["fail", "pass", "fail", "fail"],
        }
        runs = [
            _report(*(_case(name, seq[i]) for name, seq in outcomes.items()))
            for i in range(4)
        ]
        self.report = analyze_reports(runs)

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        self.assertEqual(
            [t.test_id.removeprefix("pkg.Mod.") for t in self.report.tests],
            ["flaky", "wobbly", "regressed", "broken", "stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["run_count"], 4)
        self.assertEqual(payload["tests"][0]["test_id"], "pkg.Mod.flaky")
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (4 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.Mod.flaky` | flaky | 1/2 (50.00%) | 2 | 3 | `PFPF` | 0.100 |",
        )
        self.assertEqual(len(lines), 9)

    def test_markdown_escapes_pipes_and_lists_skipped(self) -> None:
        report = analyze_reports([_report(_case("a|b"), _case("s", "skip"))])
        rendered = render_markdown(report)
        self.assertIn("`pkg.Mod.a\\|b`", rendered)
        self.assertIn("Skipped in every run:\n\n- `pkg.Mod.s`", rendered)


if __name__ == "__main__":
    unittest.main()
