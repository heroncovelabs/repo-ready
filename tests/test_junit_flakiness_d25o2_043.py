import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_043 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    analyze_reports,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    """Build a JUnit report from ``(name, status[, time])`` shorthand strings."""
    body = []
    for case in cases:
        name, status, *rest = case.split(":")
        time = rest[0] if rest else "0.1"
        child = {"pass": "", "fail": "<failure>boom</failure>", "skip": "<skipped/>"}
        body.append(
            f'<testcase classname="pkg" name="{name}" time="{time}">'
            f"{child[status]}</testcase>"
        )
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="unit">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def by_id(records):
    return {record.test_id: record for record in records}


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = """\
<testsuites xmlns="urn:example">
  <testsuite name="a">
    <testcase classname="pkg" name="ok" time="0.5"/>
    <testcase classname="pkg" name="err"><error type="E"/></testcase>
    <testcase classname="pkg" name="skip"><skipped/></testcase>
  </testsuite>
</testsuites>
"""
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.ok": CaseResult("pkg.ok", PASSED, 0.5),
                "pkg.err": CaseResult("pkg.err", FAILED, 0.0),
                "pkg.skip": CaseResult("pkg.skip", SKIPPED, 0.0),
            },
        )

    def test_single_testsuite_root_and_duplicate_cases(self) -> None:
        xml = (
            '<testsuite name="a">'
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), {"t": CaseResult("t", FAILED, 2.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"/>'), {})

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_undefined_entity_reference(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>&x;</testsuites>")

    def test_rejects_malformed_and_foreign_documents(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report("stable:pass", "broken:fail", "regress:pass", "flip:pass", "fixed:fail"),
            report("stable:pass", "broken:fail", "regress:pass", "flip:fail", "fixed:fail"),
            report("stable:pass", "broken:fail", "regress:fail", "flip:pass", "fixed:pass"),
            report("stable:pass", "broken:fail", "regress:fail", "flip:fail", "fixed:pass"),
        ]
        records = by_id(analyze_reports(runs))
        self.assertEqual(
            {test_id: record.classification for test_id, record in records.items()},
            {
                "pkg.stable": "stable_pass",
                "pkg.broken": "stable_fail",
                "pkg.regress": "newly_regressed",
                "pkg.flip": "flaky",
                "pkg.fixed": "flaky",
            },
        )
        flip = records["pkg.flip"]
        self.assertEqual((flip.passes, flip.failures, flip.flips), (2, 2, 3))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flip_rate, Fraction(1, 1))
        self.assertEqual(records["pkg.regress"].flips, 1)
        self.assertEqual(records["pkg.stable"].pass_rate, Fraction(1))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [report("t:fail:1")] + [report(f"t:pass:{i}") for i in range(2, 22)]
        record = analyze_reports(runs)[0]
        self.assertEqual(record.pass_rate, Fraction(20, 21))
        self.assertEqual(record.classification, "flaky")
        # Nearest rank: ceil(0.95 * 21) = 20th smallest duration.
        self.assertEqual(record.duration_p95, 20.0)

    def test_skipped_runs_are_ignored(self) -> None:
        runs = [
            report("a:pass", "b:skip", "c:pass:5"),
            report("a:skip", "b:skip", "c:skip:99"),
            report("a:fail", "b:skip", "c:pass:7"),
        ]
        records = by_id(analyze_reports(runs))
        self.assertEqual(records["pkg.a"].classification, "newly_regressed")
        self.assertEqual(records["pkg.a"].skips, 1)
        self.assertEqual(records["pkg.a"].outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(records["pkg.b"].classification, "skipped")
        self.assertIsNone(records["pkg.b"].pass_rate)
        self.assertIsNone(records["pkg.b"].duration_p95)
        self.assertEqual(records["pkg.c"].classification, "stable_pass")
        self.assertEqual(records["pkg.c"].duration_p95, 7.0)

    def test_tests_missing_from_runs(self) -> None:
        runs = [report("old:pass"), report("old:pass", "new:fail")]
        records = by_id(analyze_reports(runs))
        self.assertEqual(records["pkg.new"].classification, "stable_fail")
        self.assertEqual(records["pkg.new"].outcomes, (FAILED,))

    def test_empty_inputs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuite/>"]), [])
        self.assertEqual(render_json([]), '{\n  "tests": []\n}\n')
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        runs = [
            report("z:pass", "y:fail", "x:fail", "w:pass", "v:fail"),
            report("z:fail", "y:fail", "x:fail", "w:pass", "v:fail"),
            report("z:pass", "y:fail", "x:pass", "w:pass", "v:fail"),
        ]
        ranked = [record.test_id for record in analyze_reports(runs)]
        self.assertEqual(ranked, ["pkg.z", "pkg.x", "pkg.v", "pkg.y", "pkg.w"])


class RenderTest(unittest.TestCase):
    RUNS = [report("b:pass", "a:fail:0.25"), report("b:fail", "a:pass:0.5")]

    def test_json_is_sorted_and_deterministic(self) -> None:
        records = analyze_reports(self.RUNS)
        text = render_json(records)
        self.assertEqual(text, render_json(analyze_reports(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "flaky",
                "duration_p95": 0.5,
                "failures": 1,
                "flip_rate": "1/1",
                "flips": 1,
                "outcomes": ["failed", "passed"],
                "pass_rate": "1/2",
                "passes": 1,
                "skips": 0,
                "test_id": "pkg.a",
            },
        )
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        records = analyze_reports(self.RUNS + [report("b|c:skip")])
        lines = render_markdown(records).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | pkg.a | flaky | 1/2 | 1 | 1 | 0 | 1 | 0.500 |"
        )
        self.assertEqual(
            lines[4], "| 3 | pkg.b\\|c | skipped | n/a | 0 | 0 | 1 | 0 | n/a |"
        )


if __name__ == "__main__":
    unittest.main()
