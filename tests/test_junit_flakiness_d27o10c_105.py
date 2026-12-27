import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_105 import (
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
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="unit">' + "".join(cases) + "</testsuite></testsuites>"
    )


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="{time}">'
        '<failure message="boom">trace</failure></testcase>'
    )


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


def by_id(summaries):
    return {summary.test_id: summary for summary in summaries}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        results = parse_junit_xml(
            report(
                passed("test_a", "1.5"),
                failed("test_b"),
                skipped("test_c"),
                '<testcase name="bare"><error message="x"/></testcase>',
            )
        )
        self.assertEqual(
            results,
            [
                TestResult("bare", FAILED, 0.0),
                TestResult("pkg.mod::test_a", PASSED, 1.5),
                TestResult("pkg.mod::test_b", FAILED, 0.1),
                TestResult("pkg.mod::test_c", SKIPPED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        document = ('<testsuite name="s">' + passed("test_a") + "</testsuite>").encode()
        self.assertEqual([r.test_id for r in parse_junit_xml(document)], ["pkg.mod::test_a"])

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(report(passed("test_a"), failed("test_a")))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "y"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload.encode())

    def test_rejects_non_utf8_bytes(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<!DOCTYPE x><testsuites/>".encode("utf-16"))

    def test_rejects_malformed_documents(self) -> None:
        for document in [
            "<testsuites>",
            "<html/>",
            "<testsuites><testcase/></testsuites>",
            report(passed("test_a", "fast")),
            report(passed("test_a", "-1")),
        ]:
            with self.subTest(document=document):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(document)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(passed("stable"), failed("broken"), passed("regress"), passed("flip")),
            report(passed("stable"), failed("broken"), passed("regress"), failed("flip")),
            report(passed("stable"), failed("broken"), failed("regress"), passed("flip")),
            report(passed("stable"), failed("broken"), failed("regress"), failed("flip")),
        ]
        summaries = by_id(analyze_reports(runs))

        stable = summaries["pkg.mod::stable"]
        self.assertEqual((stable.status, stable.pass_rate, stable.flips), (STABLE_PASS, 1, 0))

        broken = summaries["pkg.mod::broken"]
        self.assertEqual((broken.status, broken.pass_rate), (STABLE_FAIL, 0))

        regress = summaries["pkg.mod::regress"]
        self.assertEqual(regress.status, NEWLY_REGRESSED)
        self.assertEqual(regress.history, "PPFF")
        self.assertEqual(regress.pass_rate, Fraction(1, 2))

        flip = summaries["pkg.mod::flip"]
        self.assertEqual(flip.status, FLAKY)
        self.assertEqual(flip.history, "PFPF")
        self.assertEqual(flip.flips, 3)

    def test_recovered_failure_is_flaky(self) -> None:
        summaries = analyze_reports([report(failed("t")), report(passed("t"))])
        self.assertEqual(summaries[0].status, FLAKY)

    def test_skipped_and_absent_runs_are_not_executions(self) -> None:
        runs = [
            report(passed("t"), skipped("always_skipped")),
            report(skipped("t"), skipped("always_skipped")),
            report(),
            report(failed("t"), skipped("always_skipped")),
        ]
        summaries = by_id(analyze_reports(runs))
        self.assertNotIn("pkg.mod::always_skipped", summaries)
        summary = summaries["pkg.mod::t"]
        self.assertEqual(summary.history, "PS-F")
        self.assertEqual((summary.executions, summary.skips), (2, 1))
        self.assertEqual(summary.status, NEWLY_REGRESSED)
        self.assertEqual(summary.pass_rate, Fraction(1, 2))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [report(passed("t", str(i))) for i in range(1, 20)]
        runs.append(report(failed("t", "100")))
        runs.append(report(passed("t", "0.5")))
        (summary,) = analyze_reports(runs)
        self.assertEqual(summary.pass_rate, Fraction(20, 21))
        # Nearest rank: ceil(0.95 * 21) = 20th of 21 sorted durations.
        self.assertEqual(summary.duration_p95_s, 19.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuites/>"]), [])

    def test_ranking_by_flips_then_failures_then_id(self) -> None:
        runs = [
            report(passed("b"), failed("a"), passed("c"), passed("z")),
            report(failed("b"), failed("a"), failed("c"), passed("z")),
            report(passed("b"), failed("a"), failed("c"), passed("z")),
        ]
        order = [s.test_id for s in analyze_reports(runs)]
        self.assertEqual(order, ["pkg.mod::b", "pkg.mod::c", "pkg.mod::a", "pkg.mod::z"])


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.summaries = analyze_reports(
            [
                report(passed("x|y", "0.25"), passed("ok")),
                report(failed("x|y", "0.5"), passed("ok")),
                report(passed("x|y", "1"), passed("ok")),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.summaries)
        self.assertEqual(rendered, render_json(list(self.summaries)))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            payload["status_counts"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(first["test_id"], "pkg.mod::x|y")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["pass_rate_percent"], 66.67)
        self.assertEqual(first["duration_p95_s"], 1.0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.summaries).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.mod::x\\|y` | flaky | `PFP` | 2 | 1 | 2/3 (66.67%) | 1.000 |",
        )
        self.assertTrue(lines[3].startswith("| 2 | `pkg.mod::ok` | stable_pass |"))

    def test_markdown_empty(self) -> None:
        self.assertIn("_no executed tests_", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
