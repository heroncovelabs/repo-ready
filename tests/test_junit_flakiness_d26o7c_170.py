import json
import unittest
import xml.etree.ElementTree as ET
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_170 import (
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

class TestJUnitFlakiness(unittest.TestCase):
    def test_classifies_ordered_transitions(self) -> None:
        first = """<testsuites><testsuite>
            <testcase classname="C" name="good" time="1"/>
            <testcase classname="C" name="bad" time="3"><error/></testcase>
            <testcase classname="C" name="mixed" time="0.5"><failure/></testcase>
            <testcase classname="C" name="regressed" time="2"/>
        </testsuite></testsuites>"""
        second = """<testsuite>
            <testcase classname="C" name="good" time="2"/>
            <testcase classname="C" name="bad" time="1"><failure/></testcase>
            <testcase classname="C" name="mixed" time="4"/>
            <testcase classname="C" name="regressed" time="1"/>
        </testsuite>"""
        third = """<testsuite>
            <testcase classname="C" name="mixed" time="3"/>
            <testcase classname="C" name="regressed" time="5"><failure/></testcase>
            <testcase classname="Other" name="good"><failure/></testcase>
        </testsuite>"""
        rows = {(row.classname, row.name): row for row in analyze_runs([first, second, third])}
        self.assertEqual(rows["C", "good"].classification, "stable_pass")
        self.assertEqual(rows["C", "bad"].classification, "stable_fail")
        self.assertEqual(rows["Other", "good"].classification, "stable_fail")
        self.assertEqual(rows["C", "mixed"].classification, "flaky")
        self.assertEqual(rows["C", "regressed"].classification, "newly_regressed")
        self.assertEqual(rows["C", "mixed"].pass_rate, Fraction(2, 3))
        self.assertEqual(rows["C", "mixed"].duration_p95, 4.0)
        self.assertEqual(rows["C", "regressed"].duration_p95, 5.0)
        reversed_rows = analyze_runs([third, second, first])
        self.assertEqual(
            next(row for row in reversed_rows if row.name == "regressed").classification,
            "flaky",
        )

    def test_skips_and_missing_runs_do_not_count_as_executions(self) -> None:
        runs = [
            '<testsuite name="C"><testcase name="x" time="2"/></testsuite>',
            """<testsuite name="C">
                <testcase name="x" time="100"><skipped/></testcase>
                <testcase name="only-skipped"><skipped/></testcase>
            </testsuite>""",
            '<testsuite name="C"><testcase name="x" time="3"><failure/></testcase></testsuite>',
            '<testsuite name="C"/>',
            '<testsuite name="C"><testcase name="x"><skipped/></testcase></testsuite>',
        ]
        (row,) = analyze_runs(runs)
        self.assertEqual(row.classification, "newly_regressed")
        self.assertEqual((row.passes, row.failures, row.skips), (1, 1, 2))
        self.assertEqual(row.pass_rate, Fraction(1, 2))
        self.assertEqual(row.duration_p95, 3.0)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuite/>"), ())
        self.assertEqual(analyze_runs(["<testsuites><testsuite/></testsuites>"]), ())
        self.assertEqual(analyze_runs([]), ())
        self.assertEqual(render_json([]), "[]\n")
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_rejects_dtds_and_entity_declarations(self) -> None:
        with_entity = (
            '<!DOCTYPE testsuite [<!ENTITY label "placeholder">]>'
            '<testsuite><testcase name="&label;"/></testsuite>'
        )
        payloads = [
            with_entity,
            with_entity.encode("utf-16"),
            b'<!DOCTYPE testsuite SYSTEM "urn:example:unused"><testsuite/>',
            "<!DOCTYPE testsuite><testsuite/>",
            '<!ENTITY label "placeholder"><testsuite/>',
            '<testsuite><testcase name="&undefined;"/></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ET.ParseError):
                    parse_junit_xml(payload)

    def test_accepts_builtin_entities_and_ignores_declaration_like_text(self) -> None:
        (result,) = parse_junit_xml(
            '<testsuite><!-- <!DOCTYPE testsuite> -->'
            '<testcase name="a &amp; b">'
            '<system-out><![CDATA[<!ENTITY label "text">]]></system-out>'
            '</testcase></testsuite>'
        )
        self.assertEqual(result.name, "a & b")
        self.assertEqual(result.outcome, "passed")

    def test_nested_namespaced_suites_and_duplicate_observations(self) -> None:
        (row,) = analyze_runs(
            [
                """<testsuites xmlns="urn:junit"><testsuite name="outer">
                    <testsuite name="inner">
                        <testcase name="x" time="20"/>
                        <testcase name="x" time="9"><error/></testcase>
                        <testcase name="x" time="4"><failure/></testcase>
                    </testsuite>
                </testsuite></testsuites>""",
                '<testsuite name="inner"><testcase name="x" time="2"/></testsuite>',
            ]
        )
        self.assertEqual((row.classname, row.name), ("inner", "x"))
        self.assertEqual((row.passes, row.failures, row.skips), (1, 1, 0))
        self.assertEqual(row.duration_p95, 9.0)

    def test_nearest_rank_p95_and_invalid_durations(self) -> None:
        times = [*range(20, 0, -1), "NaN", "inf", "-1", "oops"]
        (row,) = analyze_runs(
            f'<testsuite><testcase name="x" time="{time}"/></testsuite>'
            for time in times
        )
        self.assertEqual(row.passes, 24)
        self.assertEqual(row.duration_p95, 19.0)
        (no_duration,) = analyze_runs(['<testsuite><testcase name="x"/></testsuite>'])
        self.assertIsNone(no_duration.duration_p95)

    def test_reports_rank_flaky_first_then_failures_and_identity(self) -> None:
        def run(*cases: tuple[str, bool]) -> str:
            return "<testsuite>" + "".join(
                f'<testcase classname="C" name="{name}">'
                f'{"<failure/>" if failed else ""}</testcase>'
                for name, failed in cases
            ) + "</testsuite>"

        rows = analyze_runs(
            [
                run(("stable-bad", True), ("z|mixed", True), ("heavy", True), ("a-mixed", True)),
                run(("stable-bad", True), ("heavy", True)),
                run(("stable-bad", True), ("z|mixed", False), ("heavy", False), ("a-mixed", False)),
            ]
        )
        json_report = render_json(reversed(rows))
        self.assertEqual(json_report, render_json(rows))
        decoded = json.loads(json_report)
        self.assertEqual(
            [row["name"] for row in decoded], ["heavy", "a-mixed", "z|mixed", "stable-bad"]
        )
        self.assertEqual(decoded[0]["pass_rate_exact"], "1/3")
        self.assertEqual(decoded[0]["pass_rate"], 1 / 3)
        self.assertIsNone(decoded[0]["duration_p95"])

        markdown = render_markdown(reversed(rows))
        self.assertEqual(markdown, render_markdown(rows))
        self.assertEqual(
            [line.split(" | ")[1] for line in markdown.splitlines()[2:]],
            ["heavy", "a-mixed", "z&#124;mixed", "stable-bad"],
        )
        self.assertIn("| 1/3 | — |", markdown)
