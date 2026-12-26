import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8b_155 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    analyze_reports,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "\n".join(cases)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'
    )


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="boom"/></testcase>'
    )


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        document = report(
            passed("test_a", "0.5"),
            failed("test_b"),
            '<testcase name="test_c"><error type="E"/></testcase>',
            skipped("test_d"),
        )
        self.assertEqual(
            parse_junit_xml(document),
            [
                TestResult("pkg.test_a", PASSED, 0.5),
                TestResult("pkg.test_b", FAILED, 0.1),
                TestResult("pkg.test_d", SKIPPED, 0.0),
                TestResult("test_c", FAILED, 0.0),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        document = b'<testsuite><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(document), [TestResult("t", PASSED, 1.0)])

    def test_rerun_keeps_worst_outcome_and_sums_time(self) -> None:
        document = report(failed("test_a", "1"), passed("test_a", "2"))
        self.assertEqual(
            parse_junit_xml(document), [TestResult("pkg.test_a", FAILED, 3.0)]
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(report()), [])
        self.assertEqual(analyze_reports([report(), "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- <!ENTITY x "y"> --></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<html/>",
            '<testsuites><testcase time="1"/></testsuites>',
            '<testsuites><testcase name="t" time="nan"/></testsuites>',
            '<testsuites><testcase name="t" time="-1"/></testsuites>',
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *runs: str) -> dict:
        return {s.test_id: s for s in analyze_reports(runs)}

    def test_multi_run_transitions(self) -> None:
        stats = self.classify(
            report(passed("ok"), failed("bad"), passed("reg"), passed("flip")),
            report(passed("ok"), failed("bad"), passed("reg"), failed("flip")),
            report(passed("ok"), failed("bad"), failed("reg"), passed("flip")),
            report(passed("ok"), failed("bad"), failed("reg"), failed("flip")),
        )
        self.assertEqual(stats["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.flip"].classification, FLAKY)
        self.assertEqual(stats["pkg.flip"].flip_rate, Fraction(1))
        self.assertEqual(stats["pkg.reg"].flip_rate, Fraction(1, 3))
        self.assertEqual(stats["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(stats["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(stats["pkg.bad"].pass_rate, Fraction(0))

    def test_recovered_test_is_flaky(self) -> None:
        stats = self.classify(report(failed("t")), report(passed("t")))
        self.assertEqual(stats["pkg.t"].classification, FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        stats = self.classify(
            report(passed("t"), skipped("never")),
            report(skipped("t"), skipped("never")),
            report(failed("t"), skipped("never")),
        )
        self.assertNotIn("pkg.never", stats)
        item = stats["pkg.t"]
        self.assertEqual(item.classification, NEWLY_REGRESSED)
        self.assertEqual((item.passes, item.failures, item.skips), (1, 1, 1))
        self.assertEqual(item.pass_rate, Fraction(1, 2))
        self.assertEqual(item.outcomes, (PASSED, FAILED))

    def test_missing_from_a_run_is_not_counted(self) -> None:
        stats = self.classify(report(passed("t")), report(), report(passed("t")))
        self.assertEqual(stats["pkg.t"].executed, 2)
        self.assertEqual(stats["pkg.t"].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        runs = [[TestResult("t", PASSED, d)] for d in (3.0, 1.0, 2.0)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 3.0)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        stats = analyze_reports(
            [
                report(passed("a"), failed("b"), failed("c"), passed("d")),
                report(passed("a"), failed("b"), passed("c"), failed("d")),
                report(passed("a"), failed("b"), failed("c"), passed("d")),
            ]
        )
        self.assertEqual(
            [s.test_id for s in stats], ["pkg.c", "pkg.d", "pkg.b", "pkg.a"]
        )


class TestRender(unittest.TestCase):
    RUNS = [
        report(passed("stable", "0.2"), passed("flip"), skipped("s")),
        report(passed("stable", "0.4"), failed("flip")),
        report(passed("stable", "0.3"), passed("flip")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        stats = analyze_reports(self.RUNS)
        text = render_json(stats)
        self.assertEqual(text, render_json(analyze_reports(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first, second = payload["tests"]
        self.assertEqual(first["test_id"], "pkg.flip")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["flip_rate"], "1/1")
        self.assertEqual(second["duration_p95"], 0.4)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(analyze_reports(self.RUNS)),
            "| Rank | Test | Classification | Pass rate | Failures | Flip rate "
            "| p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.flip` | flaky | 2/3 (66.67%) | 1 | 1/1 | 0.100 |\n"
            "| 2 | `pkg.stable` | stable_pass | 3/3 (100.00%) | 0 | 0/1 | 0.400 |\n",
        )

    def test_empty_render(self) -> None:
        self.assertEqual(render_markdown([]), "_No executed tests._\n")
        self.assertEqual(
            json.loads(render_json([])),
            {
                "summary": {
                    FLAKY: 0,
                    NEWLY_REGRESSED: 0,
                    STABLE_FAIL: 0,
                    STABLE_PASS: 0,
                },
                "tests": [],
            },
        )

    def test_markdown_escapes_pipes(self) -> None:
        stats = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(stats))


if __name__ == "__main__":
    unittest.main()
