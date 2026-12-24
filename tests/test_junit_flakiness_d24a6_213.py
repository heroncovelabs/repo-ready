import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_213 import (
    FAIL,
    FLAKY,
    NEWLY_REGRESSED,
    PASS,
    SKIP,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def passed(name: str, time: float = 0.1) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"/>'


def failed(name: str, time: float = 0.1) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><failure message="x"/></testcase>'


def errored(name: str, time: float = 0.1) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}"><error message="x"/></testcase>'


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="0"><skipped/></testcase>'


def by_id(report):
    return {test.test_id: test for test in report.tests}


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(junit(passed("a", 1.5), failed("b"), errored("c"), skipped("d")))
        self.assertEqual(
            results,
            [
                CaseResult("pkg.T::a", PASS, 1.5),
                CaseResult("pkg.T::b", FAIL, 0.1),
                CaseResult("pkg.T::c", FAIL, 0.1),
                CaseResult("pkg.T::d", SKIP, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite name="s"><testcase name="solo" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [CaseResult("solo", PASS, 2.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_repeated_case_in_one_run_keeps_failure(self) -> None:
        results = parse_junit_xml(junit(failed("a", 1), passed("a", 2)))
        self.assertEqual(results, [CaseResult("pkg.T::a", FAIL, 3.0)])

    def test_rejects_internal_entity_payload(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name='&lol2;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_payload_as_bytes(self) -> None:
        payload = (
            b'<!doctype x [<!entity xxe SYSTEM "file:///etc/passwd">]>'
            b"<testsuites><testsuite><testcase name='&xxe;'/></testsuite></testsuites>"
        )
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_documents(self) -> None:
        for document in ("<testsuites>", "<html/>", junit('<testcase name="a" time="nan"/>')):
            with self.subTest(document=document), self.assertRaises(JUnitParseError):
                parse_junit_xml(document)
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(b"\xff\xfe<testsuites/>")


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = analyze_junit_runs(
            [
                junit(passed("stable"), failed("broken"), passed("regress"), passed("flaky")),
                junit(passed("stable"), failed("broken"), passed("regress"), failed("flaky")),
                junit(passed("stable"), failed("broken"), failed("regress"), passed("flaky")),
                junit(passed("stable"), failed("broken"), failed("regress"), failed("flaky")),
            ]
        )
        tests = by_id(report)
        self.assertEqual(tests["pkg.T::stable"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.T::broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.T::regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.T::flaky"].classification, FLAKY)
        self.assertEqual(tests["pkg.T::flaky"].flips, 3)
        self.assertEqual(tests["pkg.T::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(report.summary(), {FLAKY: 1, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1})

    def test_fail_then_recover_is_flaky(self) -> None:
        report = analyze_junit_runs([junit(failed("a")), junit(passed("a"))])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_excluded_from_classification(self) -> None:
        report = analyze_junit_runs(
            [
                junit(passed("a"), skipped("never")),
                junit(skipped("a"), skipped("never")),
                junit(failed("a")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, (PASS, SKIP, FAIL))
        self.assertEqual((test.passes, test.failures, test.skips, test.executed), (1, 1, 1, 2))
        self.assertEqual(report.skipped_only, ("pkg.T::never",))

    def test_pass_rate_is_exact_and_p95_uses_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASS if i % 3 else FAIL, float(i))] for i in range(1, 21)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        self.assertEqual(test.duration_p95_s, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs([junit(), "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertIn("Runs analysed: 2", render_markdown(report))


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit(passed("ok"), failed("z_fail"), failed("a_fail"), passed("b_flaky"), passed("c_flaky")),
            junit(passed("ok"), failed("z_fail"), passed("a_fail"), failed("b_flaky"), passed("c_flaky")),
            junit(passed("ok"), failed("z_fail"), failed("a_fail"), passed("b_flaky"), failed("c_flaky")),
        ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(self.runs)
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.T::a_fail", "pkg.T::b_flaky", "pkg.T::c_flaky", "pkg.T::z_fail", "pkg.T::ok"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.runs))
        second = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        top = payload["tests"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["pass_rate"], "1/3")
        self.assertEqual(top["flip_rate"], "1")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertIn("| Rank | Test | Classification | Pass rate | Failures | Skips | Flips | p95 (s) |", lines)
        self.assertIn("| 1 | `pkg.T::a_fail` | flaky | 1/3 | 2 | 0 | 2 | 0.100 |", lines)
        self.assertIn("| 5 | `pkg.T::ok` | stable_pass | 3/3 | 0 | 0 | 0 | 0.100 |", lines)

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[CaseResult("a|b", PASS, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
