import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_261 import (
    ALWAYS_SKIPPED,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitXmlError,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)
from repo_ready.junit_flakiness_d24e1_261 import TestCaseResult as Result


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


def by_id(summaries):
    return {summary.test_id: summary for summary in summaries}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = report(
            passed("a", "1.5"),
            failed("b"),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            skipped("d"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                Result("pkg::a", PASSED, 1.5),
                Result("pkg::b", FAILED, 0.1),
                Result("pkg::c", FAILED, 0.0),
                Result("pkg::d", SKIPPED, 0.0),
                Result("bare", PASSED, 0.0),
            ),
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'\xef\xbb\xbf<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (Result("t", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(report()), ())

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;">]>'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        external = (
            '<!doctype t [<!entity xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        for payload in (billion_laughs, external, billion_laughs.encode()):
            with self.assertRaises(JUnitXmlError):
                parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in (
            "<testsuites>",
            "<html/>",
            report('<testcase classname="pkg"/>'),
            report('<testcase name="t" time="soon"/>'),
            report('<testcase name="t" time="-1"/>'),
            report('<testcase name="t" time="nan"/>'),
            b"\xff\xfe",
        ):
            with self.assertRaises(JUnitXmlError):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *reports: str):
        return by_id(classify_runs([parse_junit_xml(xml) for xml in reports]))

    def test_multi_run_transitions(self) -> None:
        summaries = self.classify(
            report(passed("steady"), failed("broken"), passed("regress"), passed("flip")),
            report(passed("steady"), failed("broken"), passed("regress"), failed("flip")),
            report(passed("steady"), failed("broken"), failed("regress"), passed("flip")),
            report(passed("steady"), failed("broken"), failed("regress"), failed("flip")),
        )
        self.assertEqual(summaries["pkg::steady"].classification, STABLE_PASS)
        self.assertEqual(summaries["pkg::broken"].classification, STABLE_FAIL)
        self.assertEqual(summaries["pkg::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(summaries["pkg::flip"].classification, FLAKY)
        self.assertEqual(summaries["pkg::steady"].pass_rate, Fraction(1))
        self.assertEqual(summaries["pkg::broken"].pass_rate, Fraction(0))
        self.assertEqual(summaries["pkg::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(summaries["pkg::regress"].flakiness, Fraction(1, 3))
        self.assertEqual(summaries["pkg::flip"].flakiness, Fraction(1))

    def test_recovery_after_failure_is_flaky(self) -> None:
        summaries = self.classify(report(failed("t")), report(passed("t")))
        self.assertEqual(summaries["pkg::t"].classification, FLAKY)

    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        summaries = self.classify(
            report(passed("t"), skipped("never")),
            report(skipped("t"), skipped("never")),
            report(failed("t"), skipped("never")),
        )
        regress = summaries["pkg::t"]
        self.assertEqual(regress.classification, NEWLY_REGRESSED)
        self.assertEqual((regress.runs, regress.passes, regress.failures, regress.skips), (3, 1, 1, 1))
        self.assertEqual(regress.pass_rate, Fraction(1, 2))
        never = summaries["pkg::never"]
        self.assertEqual(never.classification, ALWAYS_SKIPPED)
        self.assertIsNone(never.pass_rate)
        self.assertEqual(never.duration_p95, 0.0)

    def test_duplicate_case_in_run_takes_worst_outcome(self) -> None:
        summaries = self.classify(report(passed("t"), failed("t")))
        self.assertEqual(summaries["pkg::t"].classification, STABLE_FAIL)
        self.assertEqual(summaries["pkg::t"].runs, 1)

    def test_duration_p95_nearest_rank(self) -> None:
        reports = [report(passed("t", str(seconds))) for seconds in range(20, 0, -1)]
        self.assertEqual(self.classify(*reports)["pkg::t"].duration_p95, 19.0)
        self.assertEqual(self.classify(report(passed("t", "3")))["pkg::t"].duration_p95, 3.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), ())

    def test_ranking_by_flakiness_then_failures(self) -> None:
        summaries = classify_runs(
            [
                parse_junit_xml(report(passed("a"), failed("b"), passed("c"), failed("d"))),
                parse_junit_xml(report(passed("a"), failed("b"), failed("c"), passed("d"))),
                parse_junit_xml(report(passed("a"), failed("b"), passed("c"), failed("d"))),
            ]
        )
        self.assertEqual([s.test_id for s in summaries], ["pkg::d", "pkg::c", "pkg::b", "pkg::a"])


class TestReports(unittest.TestCase):
    def setUp(self) -> None:
        self.summaries = classify_runs(
            [
                parse_junit_xml(report(passed("ok"), passed("flip|pipe"))),
                parse_junit_xml(report(passed("ok"), failed("flip|pipe"))),
                parse_junit_xml(report(passed("ok"), passed("flip|pipe"))),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.summaries)
        self.assertEqual(text, to_json(reversed(self.summaries)))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg::flip|pipe", "pkg::ok"])
        flip = payload["tests"][0]
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["pass_rate_exact"], "2/3")
        self.assertEqual(flip["pass_rate"], 0.666667)
        self.assertEqual(payload["totals"][FLAKY], 1)
        self.assertEqual(payload["totals"][STABLE_PASS], 1)

    def test_markdown_table(self) -> None:
        lines = to_markdown(self.summaries).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg::flip\\|pipe` | flaky | 2/3 (66.7%) | 1 | 0 | 1.000 | 0.100 |",
        )
        self.assertTrue(lines[3].startswith("| 2 | `pkg::ok` | stable_pass | 3/3 (100.0%) |"))

    def test_empty_reports(self) -> None:
        self.assertEqual(json.loads(to_json([]))["tests"], [])
        self.assertIn("_No test cases found._", to_markdown([]))


if __name__ == "__main__":
    unittest.main()
