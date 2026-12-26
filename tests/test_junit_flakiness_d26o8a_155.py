import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_155 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit report from (name, outcome, seconds) tuples in class ``pkg.T``."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    xml_cases = "".join(
        f'<testcase classname="pkg.T" name="{name}" time="{seconds}">{body[outcome]}</testcase>'
        for name, outcome, seconds in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{xml_cases}</testsuite></testsuites>'


def by_id(results):
    return {r.test_id: r for r in results}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<testsuites><testsuite name='a'>"
            "<testcase classname='m.C' name='ok' time='0.5'/>"
            "<testcase classname='m.C' name='bad' time='1.25'><failure/></testcase>"
            "<testcase classname='m.C' name='err'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            {
                "m.C::ok": CaseResult(PASSED, 0.5),
                "m.C::bad": CaseResult(FAILED, 1.25),
                "m.C::err": CaseResult(FAILED, 0.0),
                "skip": CaseResult(SKIPPED, 0.0),
            },
        )

    def test_accepts_bare_testsuite_bytes(self) -> None:
        xml = b"<testsuite name='a'><testcase name='t' time='2'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), {"t": CaseResult(PASSED, 2.0)})

    def test_duplicate_case_keeps_failure(self) -> None:
        xml = report(("t", PASSED, 1.0), ("t", FAILED, 3.0))
        self.assertEqual(parse_junit_xml(xml), {"pkg.T::t": CaseResult(FAILED, 3.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), {})
        self.assertEqual(classify_runs([{}, {}]), [])
        self.assertEqual(render_json([]), "[]\n")
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            b'<!DOCTYPE x [<!ENTITY e "x">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_allows_comments_and_cdata(self) -> None:
        xml = (
            "<!-- generated --><testsuites><testsuite name='s'>"
            "<testcase name='t'><failure><![CDATA[a < b]]></failure></testcase>"
            "</testsuite></testsuites>"
        )
        self.assertEqual(parse_junit_xml(xml), {"t": CaseResult(FAILED, 0.0)})

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            "<testsuite><testcase name='t' time='soon'/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(
                report(
                    ("steady", PASSED, 1.0),
                    ("broken", FAILED, 0.1),
                    ("flip", PASSED, 0.2),
                    ("regress", PASSED, 0.3),
                    ("recover", FAILED, 0.4),
                    ("skip", SKIPPED, 0.0),
                )
            ),
            parse_junit_xml(
                report(
                    ("steady", PASSED, 2.0),
                    ("broken", FAILED, 0.1),
                    ("flip", FAILED, 0.2),
                    ("regress", PASSED, 0.3),
                    ("recover", PASSED, 0.4),
                    ("skip", SKIPPED, 0.0),
                )
            ),
            parse_junit_xml(
                report(
                    ("steady", SKIPPED, 0.0),
                    ("broken", FAILED, 0.1),
                    ("flip", PASSED, 0.2),
                    ("regress", FAILED, 0.3),
                    ("recover", PASSED, 0.4),
                )
            ),
            parse_junit_xml(
                report(
                    ("steady", PASSED, 3.0),
                    ("broken", FAILED, 0.1),
                    ("flip", FAILED, 0.2),
                    ("regress", FAILED, 0.9),
                    ("recover", PASSED, 0.4),
                )
            ),
        ]

    def test_multi_run_transitions(self) -> None:
        results = by_id(classify_runs(self.runs))
        self.assertEqual(
            {test_id: r.classification for test_id, r in results.items()},
            {
                "pkg.T::steady": STABLE_PASS,
                "pkg.T::broken": STABLE_FAIL,
                "pkg.T::flip": FLAKY,
                "pkg.T::regress": NEWLY_REGRESSED,
                "pkg.T::recover": FLAKY,
                "pkg.T::skip": SKIPPED_ONLY,
            },
        )
        flip = results["pkg.T::flip"]
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(results["pkg.T::recover"].pass_rate, Fraction(3, 4))
        self.assertEqual(results["pkg.T::recover"].flakiness, Fraction(1, 3))
        self.assertEqual(results["pkg.T::regress"].duration_p95, 0.9)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        results = by_id(classify_runs(self.runs))
        steady = results["pkg.T::steady"]
        self.assertEqual((steady.runs, steady.passed, steady.skipped), (4, 3, 1))
        self.assertEqual(steady.pass_rate, Fraction(1))
        self.assertEqual(steady.duration_p95, 3.0)
        self.assertEqual(steady.history, (PASSED, PASSED, SKIPPED, PASSED))
        skip = results["pkg.T::skip"]
        self.assertIsNone(skip.pass_rate)
        self.assertIsNone(skip.duration_p95)

    def test_skipped_between_failures_keeps_regression(self) -> None:
        runs = [
            parse_junit_xml(report(("t", PASSED, 1.0))),
            parse_junit_xml(report(("t", FAILED, 1.0))),
            parse_junit_xml(report(("t", SKIPPED, 0.0))),
        ]
        [result] = classify_runs(runs)
        self.assertEqual(result.classification, NEWLY_REGRESSED)

    def test_test_missing_from_some_runs(self) -> None:
        runs = [{}, parse_junit_xml(report(("new", FAILED, 1.0)))]
        [result] = classify_runs(runs)
        self.assertEqual((result.runs, result.classification), (1, STABLE_FAIL))

    def test_p95_nearest_rank(self) -> None:
        runs = [{"t": CaseResult(PASSED, float(i))} for i in range(1, 21)]
        [result] = classify_runs(runs)
        self.assertEqual(result.duration_p95, 19.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [r.test_id for r in classify_runs(self.runs)]
        self.assertEqual(
            order,
            [
                "pkg.T::flip",
                "pkg.T::regress",
                "pkg.T::recover",
                "pkg.T::broken",
                "pkg.T::skip",
                "pkg.T::steady",
            ],
        )


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            parse_junit_xml(report(("b", PASSED, 0.5), ("a|pipe", FAILED, 0.25))),
            parse_junit_xml(report(("a|pipe", PASSED, 0.75), ("b", FAILED, 1.5))),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        self.assertEqual(first, render_json(classify_runs(self.runs)))
        data = json.loads(first)
        # Equal flakiness and failure counts fall back to test id order.
        self.assertEqual([row["test_id"] for row in data], ["pkg.T::a|pipe", "pkg.T::b"])
        self.assertEqual(data[1]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data[1]["pass_rate"], 0.5)
        self.assertEqual(data[1]["pass_rate_exact"], "1/2")
        self.assertEqual(data[1]["duration_p95"], 1.5)
        self.assertEqual(list(data[1]), sorted(data[1]))

    def test_markdown_table(self) -> None:
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertIn("| 1 | `pkg.T::a\\|pipe` | flaky |", lines[2])
        self.assertEqual(
            lines[3], "| 2 | `pkg.T::b` | newly_regressed | 1/2 | 1 | 1.00 | 1.500 | P F |"
        )


if __name__ == "__main__":
    unittest.main()
