import json
import unittest

from repo_ready.junit_flakiness_d25o5_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRecord,
    analyze_runs,
    classify_statuses,
    duration_p95,
    parse_junit_records,
    to_json,
    to_markdown,
)

RUN1 = """\
<testsuites><testsuite name="s">
  <testcase classname="C" name="a" time="1.0"/>
  <testcase classname="C" name="b" time="0.5"><failure>token=hunter2</failure></testcase>
  <testcase classname="C" name="c"><skipped/></testcase>
  <testcase classname="C" name="d" time="0.2"/>
  <testcase classname="C" name="e"><skipped/></testcase>
</testsuite></testsuites>
"""

RUN2 = """\
<testsuite>
  <testcase classname="C" name="a" time="2.0"/>
  <testcase classname="C" name="b" time="0.5"/>
  <testcase classname="C" name="c" time="0.1"/>
  <testcase classname="C" name="d" time="0.2"/>
  <testcase classname="C" name="e"><skipped/></testcase>
</testsuite>
"""

RUN3 = """\
<testsuite>
  <testcase classname="C" name="a" time="3.0"/>
  <testcase classname="C" name="b" time="0.5"><error/></testcase>
  <testcase classname="C" name="c"><skipped/></testcase>
  <testcase classname="C" name="d" time="0.2"><failure/></testcase>
  <testcase classname="C" name="e"><skipped/></testcase>
</testsuite>
"""


def _runs() -> list[tuple[str, str]]:
    return [("r1", RUN1), ("r2", RUN2), ("r3", RUN3)]


def _trend(report, identifier):
    matches = [t for t in report.trends if t.identifier == identifier]
    assert len(matches) == 1
    return matches[0]


class TestParseJunitRecords(unittest.TestCase):
    def test_statuses_and_durations_in_document_order(self) -> None:
        records = parse_junit_records(RUN1)
        self.assertEqual(
            records,
            (
                CaseRecord("C.a", "passed", 1.0),
                CaseRecord("C.b", "failed", 0.5),
                CaseRecord("C.c", "skipped", 0.0),
                CaseRecord("C.d", "passed", 0.2),
                CaseRecord("C.e", "skipped", 0.0),
            ),
        )

    def test_failure_text_is_not_retained(self) -> None:
        self.assertNotIn("hunter2", repr(parse_junit_records(RUN1)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_records(""), ())
        self.assertEqual(parse_junit_records("  \n\t"), ())
        self.assertEqual(parse_junit_records("<testsuites/>"), ())

    def test_namespaces_and_nested_suites(self) -> None:
        xml = (
            '<t:testsuites xmlns:t="urn:x"><t:testsuite>'
            '<t:testcase classname="K" name="n"><t:failure/></t:testcase>'
            "<t:testsuite><t:testcase name='m'/></t:testsuite>"
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(
            [(r.identifier, r.status) for r in parse_junit_records(xml)],
            [("K.n", "failed"), ("m", "passed")],
        )

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>\n<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_records(xml)

    def test_entity_declaration_is_rejected(self) -> None:
        xml = (
            '<testsuite><!ENTITY a "x"><testcase name="&a;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_records(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_records("<testsuite><testcase name='hunter2'></testsuite>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_attributes_are_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{bad}"/></testsuite>'
            with self.assertRaisesRegex(ValueError, "time"):
                parse_junit_records(xml)

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_records(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyStatuses(unittest.TestCase):
    def test_every_transition(self) -> None:
        cases = {
            ("passed",): STABLE_PASS,
            ("passed", "passed", "passed"): STABLE_PASS,
            ("failed",): STABLE_FAIL,
            ("failed", "failed"): STABLE_FAIL,
            ("passed", "failed"): NEWLY_REGRESSED,
            ("passed", "passed", "failed"): NEWLY_REGRESSED,
            ("failed", "passed"): FLAKY,
            ("passed", "failed", "passed"): FLAKY,
            ("failed", "passed", "failed"): FLAKY,
            ("passed", "passed", "failed", "passed"): FLAKY,
        }
        for statuses, expected in cases.items():
            with self.subTest(statuses=statuses):
                self.assertEqual(classify_statuses(list(statuses)), expected)

    def test_no_executed_runs_yields_none(self) -> None:
        self.assertIsNone(classify_statuses([]))

    def test_unknown_status_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_statuses(["skipped"])


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([4.2]), 4.2)
        self.assertEqual(duration_p95([3.0, 1.0, 2.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)][::-1]), 19.0)


class TestAnalyzeRuns(unittest.TestCase):
    def test_classifications_and_exact_metrics(self) -> None:
        report = analyze_runs(_runs())
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.skipped_only, ("C.e",))

        a = _trend(report, "C.a")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.runs, a.passed, a.failed, a.skipped), (3, 3, 0, 0))
        self.assertEqual((a.pass_rate, a.flakiness, a.duration_p95), (1.0, 0.0, 3.0))

        b = _trend(report, "C.b")
        self.assertEqual(b.classification, FLAKY)
        self.assertEqual((b.passed, b.failed), (1, 2))
        self.assertEqual((b.pass_rate, b.flakiness), (0.3333, 0.3333))
        self.assertEqual(b.duration_p95, 0.5)

        c = _trend(report, "C.c")
        self.assertEqual(c.classification, STABLE_PASS)
        self.assertEqual((c.runs, c.passed, c.skipped), (3, 1, 2))
        self.assertEqual((c.pass_rate, c.flakiness, c.duration_p95), (1.0, 0.0, 0.1))

        d = _trend(report, "C.d")
        self.assertEqual(d.classification, NEWLY_REGRESSED)
        self.assertEqual((d.passed, d.failed), (2, 1))
        self.assertEqual((d.pass_rate, d.flakiness), (0.6667, 0.3333))

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        report = analyze_runs(_runs())
        self.assertEqual(
            [t.identifier for t in report.trends],
            ["C.b", "C.d", "C.a", "C.c"],
        )

    def test_classification_counts(self) -> None:
        report = analyze_runs(_runs())
        self.assertEqual(
            report.classification_counts(),
            {STABLE_PASS: 2, STABLE_FAIL: 0, FLAKY: 1, NEWLY_REGRESSED: 1},
        )

    def test_empty_suites_only(self) -> None:
        report = analyze_runs([("only", "<testsuites/>")])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.trends, ())
        self.assertEqual(report.skipped_only, ())

    def test_stable_fail(self) -> None:
        report = analyze_runs(
            [("r1", '<testsuite><testcase name="x"><failure/></testcase></testsuite>')]
        )
        self.assertEqual(_trend(report, "x").classification, STABLE_FAIL)
        self.assertEqual(_trend(report, "x").pass_rate, 0.0)

    def test_skipped_then_failed_is_stable_fail(self) -> None:
        report = analyze_runs(
            [
                ("r1", '<testsuite><testcase name="x"><skipped/></testcase></testsuite>'),
                ("r2", '<testsuite><testcase name="x"><failure/></testcase></testsuite>'),
            ]
        )
        trend = _trend(report, "x")
        self.assertEqual((trend.classification, trend.runs, trend.skipped), (STABLE_FAIL, 2, 1))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([])
        with self.assertRaises(ValueError):
            analyze_runs([(" ", "<testsuite/>")])
        with self.assertRaises(TypeError):
            analyze_runs("not runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([["r1", "<testsuite/>"]])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            analyze_runs([("r1", "<!DOCTYPE t>")])

    def test_deterministic(self) -> None:
        self.assertEqual(to_json(analyze_runs(_runs())), to_json(analyze_runs(_runs())))


class TestRendering(unittest.TestCase):
    def test_json_is_sorted_and_complete(self) -> None:
        text = to_json(analyze_runs(_runs()))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["skipped_only"], ["C.e"])
        self.assertEqual(
            [t["identifier"] for t in payload["trends"]], ["C.b", "C.d", "C.a", "C.c"]
        )
        self.assertEqual(payload["trends"][0]["pass_rate"], 0.3333)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table_ranked(self) -> None:
        lines = to_markdown(analyze_runs(_runs())).splitlines()
        self.assertEqual(lines[0], "# Flaky-test triage (3 runs)")
        self.assertIn("| 1 | C.b | flaky | 3 | 1 | 2 | 0 | 0.3333 | 0.3333 | 0.500 |", lines)
        self.assertIn("| 2 | C.d | newly_regressed | 3 | 2 | 1 | 0 | 0.6667 | 0.3333 | 0.200 |", lines)
        self.assertEqual(lines[-1], "Skipped in every run: C.e")


if __name__ == "__main__":
    unittest.main()
