import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_167 import (
    CaseResult,
    FlakinessRecord,
    UnsafeXmlError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

BODIES = {"P": "", "F": "<failure>token=hunter2</failure>", "E": "<error/>", "S": "<skipped/>"}


def report(**outcomes: str) -> str:
    """Build a report; each letter of a value is one execution of that test."""
    cases = "".join(
        f'<testcase classname="pkg" name="{name}">{BODIES[letter]}</testcase>'
        for name, letters in outcomes.items()
        for letter in letters
    )
    return f"<testsuites><testsuite>{cases}</testsuite></testsuites>"


def record_for(*runs: str) -> FlakinessRecord:
    """Classify one test given its executions in each run."""
    (record,) = analyze_junit_runs([report(t=letters) for letters in runs]).tests
    return record


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_identifiers_and_durations(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
            <testsuites><testsuite><testsuite>
              <testcase classname="C" name="ok" time="0.5"/>
              <testcase classname="C" name="bad" time="1,234.5"><failure/></testcase>
              <testcase name="err" time="nan"><error/></testcase>
            </testsuite>
              <testcase classname="C" name="skip" time="-1"><skipped/></testcase>
              <testcase classname="C" name="both" time="x"><skipped/><failure/></testcase>
              <testcase/>
            </testsuite></testsuites>"""
        expected = (
            CaseResult("C.ok", "passed", 0.5),
            CaseResult("C.bad", "failed", 1234.5),
            CaseResult("err", "failed", None),
            CaseResult("C.skip", "skipped", None),
            CaseResult("C.both", "failed", None),
            CaseResult("<unnamed>", "passed", None),
        )
        self.assertEqual(parse_junit_run(xml), expected)
        self.assertEqual(parse_junit_run(xml.encode()), expected)

    def test_namespaces_and_byte_order_mark(self) -> None:
        xml = (
            "\N{ZERO WIDTH NO-BREAK SPACE}"
            '<t:testsuite xmlns:t="urn:x"><t:testcase name="n"><t:failure/>'
            "</t:testcase></t:testsuite>"
        )
        expected = (CaseResult("n", "failed"),)
        self.assertEqual(parse_junit_run(xml), expected)
        self.assertEqual(parse_junit_run(xml.encode()), expected)

    def test_empty_suites(self) -> None:
        for xml in ("", " \n", b"", "<testsuites/>", "<testsuites><testsuite/></testsuites>"):
            with self.subTest(xml=xml):
                self.assertEqual(parse_junit_run(xml), ())

    def test_doctype_and_entities_are_rejected(self) -> None:
        payloads = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="n">&x;</testcase></testsuite>',
            '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY b "&a;&a;">]>'
            '<testsuite><testcase name="&b;"/></testsuite>',
            '<!DOCTYPE t [<!ENTITY % p SYSTEM "http://invalid/x"> %p;]><testsuite/>',
            '<!DOCTYPE testsuite SYSTEM "junit.dtd"><testsuite/>',
            "<!DOCTYPE testsuite><testsuite/>",
        )
        for payload in payloads:
            commented = '<?xml version="1.0"?>\n<!-- c -->\n' + payload
            documents = (
                payload, commented, commented.encode(), payload.encode("utf-16")
            )
            for xml in documents:
                with self.subTest(xml=xml):
                    with self.assertRaisesRegex(UnsafeXmlError, "DOCTYPE/ENTITY"):
                        parse_junit_run(xml)

    def test_entities_without_doctype_are_rejected(self) -> None:
        for xml in (
            '<!ENTITY x "y"><testsuite/>',
            "<testsuite>&x;</testsuite>",
            '<testsuite><!ENTITY x "y"></testsuite>',
        ):
            with self.subTest(xml=xml), self.assertRaisesRegex(ValueError, "malformed"):
                parse_junit_run(xml)

    def test_doctype_text_in_captured_output_is_allowed(self) -> None:
        xml = (
            "<testsuite><testcase name='n'><system-out>"
            "<![CDATA[<!DOCTYPE html><!ENTITY x>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("n", "passed"),))

    def test_invalid_documents_raise_without_content(self) -> None:
        for xml in (
            "hunter2",
            "<testsuite>hunter2",
            "<html>hunter2</html>",
            "<testsuite>hunter2\ud800</testsuite>",
            b'<?xml version="1.0" encoding="hunter2"?><testsuite/>',
        ):
            with self.subTest(xml=xml):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(xml)
                self.assertNotIn("hunter2", str(ctx.exception))
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        expected = {
            ("P",): "stable_pass",
            ("P", "P", "P"): "stable_pass",
            ("F",): "stable_fail",
            ("F", "E", "F"): "stable_fail",
            ("P", "F"): "newly_regressed",
            ("P", "P", "F", "E"): "newly_regressed",
            ("P", "F", "P"): "flaky",
            ("F", "P", "F"): "flaky",
            ("F", "P"): "flaky",
            ("P", "FP"): "flaky",
            ("P", "PF"): "flaky",
        }
        for runs, classification in expected.items():
            with self.subTest(runs=runs):
                self.assertEqual(record_for(*runs).classification, classification)

    def test_run_order_matters(self) -> None:
        self.assertEqual(record_for("P", "P", "F").classification, "newly_regressed")
        self.assertEqual(record_for("F", "P", "P").classification, "flaky")

    def test_exact_pass_rate_and_flakiness(self) -> None:
        record = record_for("P", "F", "P", "P")
        self.assertEqual((record.passed, record.failed), (3, 1))
        self.assertEqual(record.pass_rate, Fraction(3, 4))
        self.assertEqual(record.transitions, 2)
        self.assertEqual(record.flakiness, Fraction(2, 3))
        self.assertEqual(record_for("P", "F", "F").pass_rate, Fraction(1, 3))
        self.assertEqual(record_for("P", "F", "F").flakiness, 0)

    def test_skipped_and_absent_runs_are_neutral(self) -> None:
        record = record_for("S", "P", "S", "", "F", "S")
        self.assertEqual(record.classification, "newly_regressed")
        self.assertEqual(record.pass_rate, Fraction(1, 2))
        self.assertEqual(record.skipped, 3)
        self.assertEqual(
            record.history,
            ("skipped", "passed", "skipped", "absent", "failed", "skipped"),
        )
        self.assertEqual(record_for("P", "S", "P").classification, "stable_pass")
        self.assertEqual(record_for("PF").history, ("mixed",))

    def test_never_executed_tests_are_listed_separately(self) -> None:
        result = analyze_junit_runs([report(z="S", a="S"), report(z="S")])
        self.assertEqual(result.tests, ())
        self.assertEqual(result.not_executed, ("pkg.a", "pkg.z"))

    def test_duration_p95(self) -> None:
        def p95(*durations: float | None) -> float | None:
            runs = [[CaseResult("t", "passed", value)] for value in durations]
            return classify_runs(runs).tests[0].duration_p95_s

        self.assertEqual(p95(*(float(n) for n in range(21, 0, -1))), 20.0)
        self.assertEqual(p95(0.1, 0.2), 0.195)
        self.assertEqual(p95(0.3, None), 0.3)
        self.assertIsNone(p95(None))

    def test_skipped_durations_are_ignored(self) -> None:
        runs = [[CaseResult("t", "passed", 1.0)], [CaseResult("t", "skipped", 9.0)]]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 1.0)

    def test_errors_name_the_run(self) -> None:
        with self.assertRaisesRegex(UnsafeXmlError, "^run 2: "):
            analyze_junit_runs([report(t="P"), "<!DOCTYPE t><testsuite/>"])
        with self.assertRaisesRegex(ValueError, "^run 1: malformed"):
            analyze_junit_runs(["<testsuite>"])
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuite/>")


class TestRendering(unittest.TestCase):
    RUNS = (
        report(ok="P", dead="F", reg="P", often="P", b="P", a="P", more="F", off="S"),
        report(ok="P", dead="F", reg="P", often="F", b="F", a="F", more="P", off="S"),
        report(ok="P", dead="F", reg="F", often="P", b="P", a="P", more="F", off="S"),
        report(ok="P", dead="F", reg="F", often="F", b="P", a="P", more="F", off="S"),
    )
    RANKED = [f"pkg.{n}" for n in ("often", "more", "a", "b", "dead", "reg", "ok")]

    def test_json_is_ranked_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.RUNS))
        payload = json.loads(text)
        self.assertEqual([t["identifier"] for t in payload["tests"]], self.RANKED)
        self.assertEqual([t["rank"] for t in payload["tests"]], list(range(1, 8)))
        self.assertEqual(
            payload["summary"],
            {"flaky": 4, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 1},
        )
        self.assertEqual(payload["run_count"], 4)
        self.assertEqual(payload["not_executed"], ["pkg.off"])
        self.assertEqual(payload["tests"][1]["pass_rate"], 0.25)
        self.assertEqual(payload["tests"][1]["pass_rate_exact"], "1/4")
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        rows = [line for line in text.splitlines() if "`pkg." in line and line[0] == "|"]
        self.assertEqual([row.split("`")[1] for row in rows], self.RANKED)
        self.assertEqual(rows[0], "| 1 | `pkg.often` | flaky | 1/1 | 2 | 1/2 | 0 | n/a |")
        self.assertIn("| newly_regressed | 1 |", text)
        self.assertIn("## Not executed\n\n- `pkg.off`\n", text)

    def test_output_does_not_depend_on_case_order(self) -> None:
        runs = [parse_junit_run(xml) for xml in self.RUNS]
        first = classify_runs(runs)
        second = classify_runs([run[::-1] for run in runs])
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_markdown_escapes_identifiers(self) -> None:
        text = render_markdown(classify_runs([[CaseResult("a|b\n`c`", "passed", 0.5)]]))
        self.assertIn("| 1 | `` a\\|b `c` `` | stable_pass | 0/1 | 0 | 1/1 | 0 | 0.5 |", text)

    def test_empty_report(self) -> None:
        for reports, count in (([], 0), (["<testsuites/>", "<testsuite/>"], 2)):
            result = analyze_junit_runs(reports)
            payload = json.loads(render_json(result))
            self.assertEqual((payload["run_count"], payload["tests"]), (count, []))
            self.assertIn("No executed tests.", render_markdown(result))


if __name__ == "__main__":
    unittest.main()
