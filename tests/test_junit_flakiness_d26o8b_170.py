import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_170 import (
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

def _report(*cases: tuple[str, str, int]) -> str:
    tags = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}
    body = "".join(
        f'<testcase classname="Example" name="{name}" time="{time}">{tags[outcome]}</testcase>'
        for name, outcome, time in cases
    )
    return f"<testsuites><testsuite>{body}</testsuite></testsuites>"

class TestJUnitFlakiness(unittest.TestCase):
    def test_transitions_across_ordered_runs(self) -> None:
        reports = [
            _report(("good", "pass", 1), ("bad", "fail", 1), ("mixed", "fail", 1),
                    ("regression", "pass", 1)),
            _report(("good", "pass", 2), ("bad", "error", 2), ("mixed", "pass", 2),
                    ("regression", "pass", 2)),
            _report(("good", "pass", 3), ("bad", "fail", 3), ("mixed", "fail", 3),
                    ("regression", "fail", 3)),
        ]
        rows = analyze_runs(reports)
        self.assertEqual(
            [(row.name, row.classification) for row in rows],
            [("mixed", "flaky"), ("regression", "newly_regressed"),
             ("bad", "stable_fail"), ("good", "stable_pass")],
        )
        self.assertEqual([row.pass_rate for row in rows], [Fraction(1, 3), Fraction(2, 3), 0, 1])
        self.assertEqual([row.duration_p95 for row in rows], [3, 3, 3, 3])
        reversed_rows = {row.name: row for row in analyze_runs(reversed(reports))}
        self.assertEqual(reversed_rows["regression"].classification, "flaky")

    def test_skips_and_missing_runs_do_not_change_execution_history(self) -> None:
        rows = analyze_runs([
            _report(("run", "pass", 1), ("never_run", "skip", 999)),
            _report(("run", "skip", 999)),
            "<testsuite/>",
            _report(("run", "fail", 4)),
            _report(("run", "skip", 999)),
        ])
        (row,) = rows
        self.assertEqual(row.name, "run")
        self.assertEqual(row.classification, "newly_regressed")
        self.assertEqual((row.passes, row.failures, row.skipped), (1, 1, 2))
        self.assertEqual(row.pass_rate, Fraction(1, 2))
        self.assertEqual(row.duration_p95, 4)

    def test_empty_suites_and_empty_input(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuite/>"), ())
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())
        self.assertEqual(analyze_runs([]), ())
        self.assertEqual(analyze_runs(["<testsuites/>"]), ())
        self.assertEqual(render_json([]), "[]\n")
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_namespaces_nested_suites_and_missing_times(self) -> None:
        rows = analyze_runs([
            '<testsuites xmlns="urn:junit"><testsuite name="outer">'
            '<testsuite name="inner"><testcase name="case"/></testsuite>'
            '<testcase name="case" time="0"/></testsuite></testsuites>'
        ])
        self.assertEqual([(row.classname, row.name) for row in rows],
                         [("outer", "case"), ("outer/inner", "case")])
        self.assertEqual(rows[0].duration_p95, 0)
        self.assertIsNone(rows[1].duration_p95)

    def test_nearest_rank_p95_and_duplicate_results(self) -> None:
        reports = [_report(("timed", "pass", seconds)) for seconds in range(1, 20)]
        reports.append(_report(("timed", "fail", 20), ("timed", "pass", 1000)))
        (row,) = analyze_runs(reports)
        self.assertEqual((row.passes, row.failures), (19, 1))
        self.assertEqual(row.pass_rate, Fraction(19, 20))
        self.assertEqual(row.duration_p95, 19)

    def test_json_and_markdown_use_same_ranking(self) -> None:
        rows = analyze_runs([
            _report(("a", "pass", 1), ("z", "fail", 1), ("b|x", "pass", 1)),
            _report(("a", "fail", 2), ("z", "pass", 2), ("b|x", "fail", 2)),
            _report(("a", "pass", 3), ("z", "fail", 3), ("b|x", "pass", 3)),
        ])
        reversed_rows = tuple(reversed(rows))
        json_report = render_json(reversed_rows)
        self.assertEqual(json_report, render_json(rows))
        records = json.loads(json_report)
        self.assertEqual([record["name"] for record in records], ["z", "a", "b|x"])
        self.assertEqual(records[0]["pass_rate_exact"], "1/3")
        self.assertEqual(records[0]["pass_rate"], 1 / 3)

        markdown = render_markdown(reversed_rows)
        self.assertEqual(markdown, render_markdown(rows))
        self.assertEqual(
            [line.split("|")[2].strip() for line in markdown.splitlines()[2:]],
            ["z", "a", "b&#124;x"],
        )
        self.assertIn("| flaky | 1/3 | 2 | 0 | 3.0 |", markdown)

    def test_rejects_dtds_and_entity_declarations(self) -> None:
        dtd = "<!DOCTYPE testsuite><testsuite/>"
        entity = '<!DOCTYPE testsuite [<!ENTITY label "example">]><testsuite/>'
        for xml in (dtd, entity, entity.encode("utf-16"), entity.encode("utf-16-be")):
            with self.subTest(xml=xml):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(xml)
        with self.assertRaises(ValueError):
            parse_junit_xml('<!ENTITY label "example"><testsuite/>')

    def test_accepts_escaped_text_and_declaration_like_literals(self) -> None:
        (result,) = parse_junit_xml(
            '<testsuite><!-- <!DOCTYPE sample> -->'
            '<testcase name="a &amp; b"><system-out><![CDATA[<!ENTITY label>]]>'
            '</system-out></testcase></testsuite>'
        )
        self.assertEqual(result.name, "a & b")

    def test_rejects_bad_xml_and_invalid_durations(self) -> None:
        for xml in ("<testsuite>", "<html/>", '<testsuite><testcase/></testsuite>'):
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_junit_xml(xml)
        for duration in ("NaN", "inf", "-0.1", "abc"):
            with self.subTest(duration=duration), self.assertRaisesRegex(ValueError, "time"):
                parse_junit_xml(
                    f'<testsuite><testcase name="case" time="{duration}"/></testsuite>'
                )
