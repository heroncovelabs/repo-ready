import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_055 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _run(**statuses: str) -> tuple[TestResult, ...]:
    return tuple(TestResult(test_id, status, 1.0) for test_id, status in statuses.items())


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_statuses_durations_and_ids(self) -> None:
        xml = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="s">
    <testcase classname="pkg.A" name="ok" time="0.5"/>
    <testcase classname="pkg.A" name="bad" time="1.25"><failure message="x"/></testcase>
    <testcase name="boom"><error/></testcase>
    <testcase classname="pkg.B" name="skip"><skipped/></testcase>
  </testsuite>
</testsuites>"""
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestResult("boom", FAILED, 0.0),
                TestResult("pkg.A.bad", FAILED, 1.25),
                TestResult("pkg.A.ok", PASSED, 0.5),
                TestResult("pkg.B.skip", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root_and_duplicate_ids(self) -> None:
        xml = (
            '<testsuite><testcase name="t" time="2"/>'
            '<testcase name="t" time="1"><failure/></testcase></testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml), (TestResult("t", FAILED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY x "y"> --></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        payloads = [
            "<testsuites>",
            "<report/>",
            '<testsuite><testcase time="1"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            '<testsuite><testcase name="t" time="nan"/></testsuite>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        p, f = PASSED, FAILED
        runs = [
            _run(stable=p, broken=f, regressed=p, flaky=p, fixed=f),
            _run(stable=p, broken=f, regressed=p, flaky=f, fixed=f),
            _run(stable=p, broken=f, regressed=f, flaky=p, fixed=p),
            _run(stable=p, broken=f, regressed=f, flaky=f, fixed=p),
        ]
        report = classify_runs(runs)
        by_id = {test.test_id: test for test in report.tests}
        self.assertEqual(by_id["stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flaky"].classification, FLAKY)
        self.assertEqual(by_id["fixed"].classification, FLAKY)
        self.assertEqual(by_id["flaky"].flip_rate, Fraction(1))
        self.assertEqual(by_id["regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["flaky"].history, "PFPF")
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["flaky", "fixed", "regressed", "broken", "stable"],
        )

    def test_exact_pass_rate_and_nearest_rank_p95(self) -> None:
        runs = [
            (TestResult("t", PASSED if i % 3 else FAILED, float(i)),) for i in range(1, 21)
        ]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        self.assertEqual(test.duration_p95, 19.0)
        self.assertEqual(test.failures, 6)

    def test_skipped_runs_are_ignored_for_classification(self) -> None:
        runs = [
            _run(t="passed", s="skipped"),
            _run(t="skipped", s="skipped"),
            (TestResult("t", FAILED, 1.0),),
        ]
        report = classify_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.skips, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.history, "PSF")
        self.assertEqual(report.skipped_only, ("s",))

    def test_empty_runs(self) -> None:
        report = classify_runs([(), ()])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(
                '<testsuite><testcase classname="c" name="a|b" time="0.2"/>'
                '<testcase classname="c" name="z" time="0.1"><failure/></testcase></testsuite>'
            ),
            parse_junit_xml(
                '<testsuite><testcase classname="c" name="z" time="0.3"/>'
                '<testcase classname="c" name="a|b" time="0.4"/></testsuite>'
            ),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = render_json(classify_runs(self.runs))
        self.assertEqual(first, render_json(classify_runs(list(self.runs))))
        data = json.loads(first)
        self.assertEqual([t["test_id"] for t in data["tests"]], ["c.z", "c.a|b"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["duration_p95"], 0.3)
        self.assertEqual(list(data), sorted(data))

    def test_markdown_table_is_ranked_and_escaped(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith(("| 1 ", "| 2 "))]
        self.assertEqual(len(rows), 2)
        self.assertIn("`c.z`", rows[0])
        self.assertIn("flaky", rows[0])
        self.assertIn("`c.a\\|b`", rows[1])


if __name__ == "__main__":
    unittest.main()
