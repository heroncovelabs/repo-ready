import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_c01 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitParseError,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _report(**outcomes: str) -> str:
    """Build a JUnit report with one ``tests.mod`` case per keyword argument."""
    cases = []
    for name, outcome in outcomes.items():
        body = {"pass": "", "fail": "<failure message='boom'/>", "skip": "<skipped/>"}[outcome]
        cases.append(f'<testcase classname="tests.mod" name="{name}" time="0.5">{body}</testcase>')
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _runs(test_id: str, *outcomes: str, durations=None) -> list[list[CaseResult]]:
    durations = durations or [1.0] * len(outcomes)
    return [[CaseResult(test_id, outcome, d)] for outcome, d in zip(outcomes, durations)]


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <testsuites>
          <testsuite name="a">
            <testcase classname="pkg.A" name="ok" time="1.25"/>
            <testcase classname="pkg.A" name="bad" time="2"><failure/></testcase>
            <testcase classname="pkg.A" name="err"><error/></testcase>
            <testcase name="bare" time="0"><skipped/></testcase>
          </testsuite>
        </testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.A::ok", PASSED, 1.25),
                CaseResult("pkg.A::bad", FAILED, 2.0),
                CaseResult("pkg.A::err", FAILED, 0.0),
                CaseResult("bare", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        cases = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(cases, (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])
        self.assertEqual(classify_runs([]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]><testsuite/>',
            '<!doctype t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!--x--><!ENTITY x "y"><testsuites/>',
            '<!DOCTYPE t>\n<testsuites/>'.encode(),
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_or_unsafe_input(self) -> None:
        bad = [
            "<testsuites>",
            "<html/>",
            '<testsuites><testcase time="1"/></testsuites>',
            '<testsuites><testcase name="t" time="soon"/></testsuites>',
            '<testsuites><testcase name="t" time="-1"/></testsuites>',
            "<testsuites/>".encode("utf-16"),
        ]
        for document in bad:
            with self.subTest(document=document), self.assertRaises(JUnitParseError):
                parse_junit_xml(document)


class ClassifyRunsTests(unittest.TestCase):
    def _single(self, *outcomes: str, durations=None):
        (record,) = classify_runs(_runs("t", *outcomes, durations=durations))
        return record

    def test_stable_pass_and_stable_fail(self) -> None:
        self.assertEqual(self._single(PASSED, PASSED, PASSED).status, "stable_pass")
        failing = self._single(FAILED, FAILED)
        self.assertEqual(failing.status, "stable_fail")
        self.assertEqual(failing.pass_rate, Fraction(0))

    def test_multi_run_transitions(self) -> None:
        regressed = self._single(PASSED, PASSED, FAILED)
        self.assertEqual(regressed.status, "newly_regressed")
        self.assertEqual(regressed.flips, 1)
        self.assertEqual(self._single(PASSED, FAILED, FAILED).status, "newly_regressed")
        recovered = self._single(FAILED, PASSED, PASSED)
        self.assertEqual(recovered.status, "flaky")
        flapping = self._single(PASSED, FAILED, PASSED)
        self.assertEqual(flapping.status, "flaky")
        self.assertEqual(flapping.flip_rate, Fraction(1))
        self.assertEqual(self._single(FAILED, PASSED, FAILED).status, "flaky")

    def test_exact_pass_rate_and_p95(self) -> None:
        durations = [float(i) for i in range(1, 21)]
        outcomes = [PASSED, FAILED, PASSED] + [PASSED] * 17
        record = self._single(*outcomes, durations=durations)
        self.assertEqual(record.pass_rate, Fraction(19, 20))
        self.assertEqual(record.duration_p95, 19.0)
        self.assertEqual(self._single(PASSED, durations=[0.3]).duration_p95, 0.3)

    def test_skipped_runs_are_ignored_for_rates(self) -> None:
        record = self._single(PASSED, SKIPPED, FAILED, durations=[1.0, 0.0, 3.0])
        self.assertEqual(record.status, "newly_regressed")
        self.assertEqual(record.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(record.skips, 1)
        self.assertEqual(record.pass_rate, Fraction(1, 2))
        self.assertEqual(record.duration_p95, 3.0)

        skipped = self._single(SKIPPED, SKIPPED)
        self.assertEqual(skipped.status, "skipped")
        self.assertIsNone(skipped.pass_rate)
        self.assertIsNone(skipped.flip_rate)
        self.assertIsNone(skipped.duration_p95)

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        (record,) = classify_runs([run])
        self.assertEqual(record.outcomes, (FAILED,))

    def test_tests_missing_from_some_runs(self) -> None:
        records = classify_runs(
            [[CaseResult("old", PASSED, 1.0)], [CaseResult("new", FAILED, 1.0)]]
        )
        by_id = {record.test_id: record for record in records}
        self.assertEqual(by_id["old"].outcomes, (PASSED,))
        self.assertEqual(by_id["new"].status, "stable_fail")


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        reports = [
            _report(a="pass", b="pass", c="fail", d="pass", e="skip"),
            _report(a="pass", b="fail", c="fail", d="fail", e="skip"),
            _report(a="pass", b="pass", c="fail", d="fail", e="skip"),
        ]
        self.records = analyze_reports(reports)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [(r.test_id, r.status) for r in self.records],
            [
                ("tests.mod::b", "flaky"),
                ("tests.mod::d", "newly_regressed"),
                ("tests.mod::c", "stable_fail"),
                ("tests.mod::a", "stable_pass"),
                ("tests.mod::e", "skipped"),
            ],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = to_json(self.records)
        self.assertEqual(rendered, to_json(list(reversed(self.records))))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {"flaky": 1, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 1, "skipped": 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "tests.mod::b")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flip_rate"], "1/1")
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.records).splitlines()
        self.assertEqual(len(lines), 7)
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(lines[2], "| 1 | `tests.mod::b` | flaky | 66.7% | 1 | 2 | 3 | 0.500 |")
        self.assertEqual(lines[6], "| 5 | `tests.mod::e` | skipped | n/a | 0 | 0 | 3 | n/a |")

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        records = classify_runs([[CaseResult("a|b", PASSED, 1.0)]])
        self.assertIn("`a\\|b`", to_markdown(records))
        self.assertEqual(len(to_markdown([]).splitlines()), 2)
        self.assertEqual(json.loads(to_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
