import json
import unittest

from repo_ready.junit_flakiness_d27o9a_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRecord,
    analyze_runs,
    parse_junit_run,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def rec(name: str, status: str, duration: float | None = None) -> CaseRecord:
    return CaseRecord(identifier=name, status=status, duration=duration)


def by_id(report, identifier):
    matches = [test for test in report.tests if test.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        xml = """\
            <testsuites>
              <testsuite name="unit">
                <testcase classname="pkg.a" name="ok" time="0.5"/>
                <testcase classname="pkg.a" name="bad" time="1.25"><failure/></testcase>
                <testcase classname="pkg.a" name="err"><error/></testcase>
                <testcase classname="pkg.a" name="skip" time="0"><skipped/></testcase>
              </testsuite>
            </testsuites>
            """
        records = parse_junit_run(xml)
        self.assertEqual(
            records,
            (
                CaseRecord("pkg.a.ok", "passed", 0.5),
                CaseRecord("pkg.a.bad", "failed", 1.25),
                CaseRecord("pkg.a.err", "failed", None),
                CaseRecord("pkg.a.skip", "skipped", 0.0),
            ),
        )

    def test_namespaces_and_nesting_are_ignored(self) -> None:
        xml = (
            '<t:testsuites xmlns:t="urn:x"><t:testsuite>'
            '<t:testcase classname="C" name="n"><t:failure/></t:testcase>'
            "</t:testsuite></t:testsuites>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseRecord("C.n", "failed", None),))

    def test_unnamed_testcase(self) -> None:
        records = parse_junit_run("<testsuite><testcase/></testsuite>")
        self.assertEqual(records[0].identifier, "<unnamed>")

    def test_empty_inputs_yield_no_records(self) -> None:
        for text in ("", "  \n\t", BOM, "<testsuites/>", "<testsuite></testsuite>"):
            self.assertEqual(parse_junit_run(text), ())

    def test_byte_order_mark_is_tolerated(self) -> None:
        records = parse_junit_run(BOM + "<testsuite><testcase name='a'/></testsuite>")
        self.assertEqual(records, (CaseRecord("a", "passed", None),))

    def test_malformed_xml_rejected_without_content(self) -> None:
        for text in ("<testsuite>", "secret=hunter2", "<a><b></a>"):
            with self.assertRaises(ValueError) as ctx:
                parse_junit_run(text)
            self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="a" time="{value}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_doctype_and_entities_rejected(self) -> None:
        external = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>\n'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        laughs = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        for text in (external, laughs):
            with self.assertRaisesRegex(ValueError, "DOCTYPE"):
                parse_junit_run(text)

    def test_doctype_inside_cdata_is_allowed(self) -> None:
        xml = (
            "<testsuite><testcase name='html'><system-out>"
            "<![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(len(parse_junit_run(xml)), 1)

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [
            [rec("a", "passed"), rec("b", "failed")],
            [rec("a", "passed"), rec("b", "failed")],
            [rec("a", "passed"), rec("b", "failed")],
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 3)
        a = by_id(report, "a")
        b = by_id(report, "b")
        self.assertEqual(a.classification, STABLE_PASS)
        self.assertEqual((a.passed, a.failed, a.skipped), (3, 0, 0))
        self.assertEqual(a.pass_rate, 1.0)
        self.assertEqual(a.flakiness, 0.0)
        self.assertEqual(b.classification, STABLE_FAIL)
        self.assertEqual(b.pass_rate, 0.0)

    def test_flaky_alternating(self) -> None:
        runs = [
            [rec("t", "passed")],
            [rec("t", "failed")],
            [rec("t", "passed")],
            [rec("t", "passed")],
        ]
        t = by_id(analyze_runs(runs), "t")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual((t.passed, t.failed), (3, 1))
        self.assertEqual(t.pass_rate, 0.75)
        # transitions: P->F, F->P, P->P = 2 changes over 3 gaps
        self.assertAlmostEqual(t.flakiness, 2 / 3)

    def test_newly_regressed_pass_then_fail(self) -> None:
        runs = [
            [rec("r", "passed")],
            [rec("r", "passed")],
            [rec("r", "failed")],
            [rec("r", "failed")],
        ]
        r = by_id(analyze_runs(runs), "r")
        self.assertEqual(r.classification, NEWLY_REGRESSED)
        self.assertEqual(r.pass_rate, 0.5)
        self.assertAlmostEqual(r.flakiness, 1 / 3)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        runs = [[rec("f", "failed")], [rec("f", "passed")]]
        self.assertEqual(by_id(analyze_runs(runs), "f").classification, FLAKY)

    def test_single_run_is_stable_with_zero_flakiness(self) -> None:
        report = analyze_runs([[rec("s", "passed")]])
        self.assertEqual(by_id(report, "s").classification, STABLE_PASS)
        self.assertEqual(by_id(report, "s").flakiness, 0.0)

    def test_skipped_runs_are_excluded_from_rate(self) -> None:
        runs = [
            [rec("k", "passed")],
            [rec("k", "skipped")],
            [rec("k", "failed")],
        ]
        k = by_id(analyze_runs(runs), "k")
        self.assertEqual((k.passed, k.failed, k.skipped), (1, 1, 1))
        self.assertEqual(k.pass_rate, 0.5)
        self.assertEqual(k.classification, NEWLY_REGRESSED)

    def test_only_skipped_test_is_omitted(self) -> None:
        runs = [[rec("only", "skipped")], [rec("only", "skipped")]]
        self.assertEqual(analyze_runs(runs).tests, ())

    def test_test_absent_from_some_runs(self) -> None:
        runs = [[rec("x", "failed")], [], [rec("x", "passed")]]
        x = by_id(analyze_runs(runs), "x")
        self.assertEqual((x.passed, x.failed), (1, 1))
        self.assertEqual(x.classification, FLAKY)

    def test_duplicate_entries_in_one_run_collapse(self) -> None:
        # Run 1 has a failing entry, so the run counts as failed; run 2 passes.
        runs = [[rec("d", "passed"), rec("d", "failed")], [rec("d", "passed")]]
        d = by_id(analyze_runs(runs), "d")
        self.assertEqual((d.passed, d.failed), (1, 1))
        self.assertEqual(d.classification, FLAKY)

    def test_empty_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests), (0, ()))
        self.assertEqual(analyze_runs([[], []]).tests, ())


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_p95(self) -> None:
        runs = [[rec("p", "passed", float(i))] for i in range(1, 21)]
        # 20 samples: rank ceil(0.95*20)=19 -> value 19.0
        self.assertEqual(by_id(analyze_runs(runs), "p").duration_p95, 19.0)

    def test_single_sample_and_missing_durations(self) -> None:
        report = analyze_runs([[rec("q", "passed", 2.5)], [rec("n", "passed")]])
        self.assertEqual(by_id(report, "q").duration_p95, 2.5)
        self.assertIsNone(by_id(report, "n").duration_p95)

    def test_durations_from_failed_runs_count(self) -> None:
        runs = [[rec("m", "failed", 4.0)], [rec("m", "passed", 1.0)]]
        self.assertEqual(by_id(analyze_runs(runs), "m").duration_p95, 4.0)


class TestRankingAndOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [rec("steady", "passed"), rec("bad", "failed"), rec("wobble", "passed")],
            [rec("steady", "passed"), rec("bad", "failed"), rec("wobble", "failed")],
            [rec("steady", "passed"), rec("bad", "failed"), rec("wobble", "passed")],
        ]
        self.report = analyze_runs(self.runs)

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["wobble", "bad", "steady"],
        )

    def test_json_is_sorted_and_stable(self) -> None:
        text = self.report.to_json()
        self.assertTrue(text.endswith("\n"))
        self.assertEqual(text, analyze_runs(self.runs).to_json())
        data = json.loads(text)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["tests"][0]["identifier"], "wobble")
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))

    def test_markdown_table(self) -> None:
        md = self.report.to_markdown()
        lines = md.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertIn("| 1 | wobble | flaky | 0.6667 | 1.0000 | 1 | 0 | n/a |", lines)
        self.assertIn("| 2 | bad | stable_fail | 0.0000 | 0.0000 | 3 | 0 | n/a |", lines)
        self.assertIn("| 3 | steady | stable_pass | 1.0000 | 0.0000 | 0 | 0 | n/a |", lines)

    def test_markdown_escapes_pipes(self) -> None:
        report = analyze_runs([[rec("a|b", "passed")]])
        self.assertIn("a\\|b", report.to_markdown())

    def test_invalid_inputs_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("not runs")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([{"a": 1}])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            analyze_runs([["not a record"]])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
