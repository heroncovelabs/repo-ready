import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_067 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_reports,
    parse_junit_xml,
    to_json,
    to_markdown,
)

_OUTCOME_XML = {
    "P": "",
    "F": "<failure message='boom'>trace</failure>",
    "E": "<error/>",
    "S": "<skipped/>",
}


def _report(cases):
    """Build a JUnit report from ``(classname, name, outcome, time)`` tuples."""
    body = "".join(
        f'<testcase classname="{cls}" name="{name}" time="{time}">'
        f"{_OUTCOME_XML[outcome]}</testcase>"
        for cls, name, outcome, time in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _runs(history, times=None):
    """One report per character of ``history`` for the test ``t.case``."""
    times = times or ["1.0"] * len(history)
    return [_report([("t", "case", outcome, time)]) for outcome, time in zip(history, times)]


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_durations_and_nested_suites(self) -> None:
        xml = (
            "<testsuites><testsuite><testsuite>"
            '<testcase classname="a.B" name="ok" time="0.5"/>'
            '<testcase classname="a.B" name="bad"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip" time="0"><skipped/></testcase>'
            "</testsuite></testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                CaseResult("a.B.ok", PASSED, 0.5),
                CaseResult("a.B.bad", FAILED, None),
                CaseResult("err", FAILED, None),
                CaseResult("a.B.skip", SKIPPED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="n" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [CaseResult("n", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite tests="0"/></testsuites>'), []
        )

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE l [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]><testsuites>&b;</testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_xml("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml('<testsuite><testcase name="n" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class AggregateRunsTest(unittest.TestCase):
    def _single(self, history, times=None):
        (result,) = analyze_reports(_runs(history, times))
        return result

    def test_multi_run_transitions(self) -> None:
        cases = {
            "PPP": (STABLE_PASS, 0),
            "FEF": (STABLE_FAIL, 0),
            "PPF": (NEWLY_REGRESSED, 1),
            "PFF": (NEWLY_REGRESSED, 1),
            "PFP": (FLAKY, 2),
            "FPP": (FLAKY, 1),
            "PFPF": (FLAKY, 3),
        }
        for history, (classification, transitions) in cases.items():
            with self.subTest(history=history):
                result = self._single(history)
                self.assertEqual(result.classification, classification)
                self.assertEqual(result.transitions, transitions)

    def test_exact_pass_rate_and_p95(self) -> None:
        result = self._single("PFP", ["0.1", "0.2", "0.3"])
        self.assertEqual(result.pass_rate, Fraction(2, 3))
        self.assertEqual((result.passed, result.failed), (2, 1))
        self.assertEqual(result.flakiness, Fraction(1))
        self.assertEqual(result.duration_p95, 0.3)

        times = [str(i) for i in range(1, 21)]
        result = self._single("P" * 20, times)
        self.assertEqual(result.duration_p95, 19.0)  # nearest rank: ceil(0.95*20)=19

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        result = self._single("PSPS", ["1", "99", "3", "99"])
        self.assertEqual(result.classification, STABLE_PASS)
        self.assertEqual(result.skipped, 2)
        self.assertEqual(result.pass_rate, Fraction(1))
        self.assertEqual(result.duration_p95, 3.0)
        self.assertEqual(result.history, "PSPS")

        result = self._single("PSF")
        self.assertEqual(result.classification, NEWLY_REGRESSED)

    def test_always_skipped_test_is_not_classified(self) -> None:
        self.assertEqual(analyze_reports(_runs("SS")), [])

    def test_empty_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuites/>"]), [])

    def test_ranking_by_flakiness_then_failures(self) -> None:
        reports = [
            _report([("t", "a", "P", 1), ("t", "b", "F", 1), ("t", "c", "P", 1), ("t", "d", "P", 1)]),
            _report([("t", "a", "P", 1), ("t", "b", "F", 1), ("t", "c", "F", 1), ("t", "d", "F", 1)]),
            _report([("t", "a", "P", 1), ("t", "b", "F", 1), ("t", "c", "P", 1), ("t", "d", "F", 1)]),
        ]
        ranked = [r.identifier for r in analyze_reports(reports)]
        # c flips twice (1.0); d once (0.5); b fails 3x stably; a passes.
        self.assertEqual(ranked, ["t.c", "t.d", "t.b", "t.a"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.results = analyze_reports(
            [
                _report([("t", "x|y", "P", "0.25"), ("t", "z", "F", "1")]),
                _report([("t", "x|y", "F", "0.5"), ("t", "z", "F", "2")]),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = to_json(self.results)
        reordered = analyze_reports(
            [
                _report([("t", "z", "F", "1"), ("t", "x|y", "P", "0.25")]),
                _report([("t", "z", "F", "2"), ("t", "x|y", "F", "0.5")]),
            ]
        )
        self.assertEqual(rendered, to_json(reordered))
        payload = json.loads(rendered)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "t.x|y")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], 0.5)
        self.assertEqual(first["pass_rate_fraction"], "1/2")
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(payload["tests"][1]["classification"], STABLE_FAIL)

    def test_json_empty(self) -> None:
        self.assertEqual(json.loads(to_json([])), {"tests": []})

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.results).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2],
            "| 1 | t.x\\|y | newly_regressed | 50.00% (1/2) | 1 | 0 | 1.00 | 0.500 | PF |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | t.z | stable_fail | 0.00% (0/2) | 2 | 0 | 0.00 | 2.000 | FF |",
        )
        self.assertEqual(len(to_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
