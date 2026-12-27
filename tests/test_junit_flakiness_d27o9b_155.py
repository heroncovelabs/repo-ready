import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_155 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    TestStats,
    classify_junit_reports,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS_CASE = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL_CASE = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<failure message="boom">token=hunter2</failure></testcase>'
)
SKIP_CASE = '<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def report(*cases: str) -> str:
    return "<testsuites><testsuite name='unit'>" + "".join(cases) + "</testsuite></testsuites>"


def run(*statuses: tuple[str, str], time: str = "1.0") -> str:
    templates = {PASSED: PASS_CASE, FAILED: FAIL_CASE, SKIPPED: SKIP_CASE}
    return report(*(templates[status].format(name=name, time=time) for name, status in statuses))


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations_in_order(self) -> None:
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="a">
    <testcase classname="pkg.A" name="ok" time="0.25"/>
    <testcase classname="pkg.A" name="err"><error type="RuntimeError"/></testcase>
  </testsuite>
  <testsuite name="b">
    <testcase name="skip"><skipped message="not here"/></testcase>
  </testsuite>
</testsuites>"""
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.A.ok", PASSED, 0.25),
                CaseResult("pkg.A.err", FAILED, 0.0),
                CaseResult("skip", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root_with_namespace(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, 2.0),))

    def test_empty_suites_and_input(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "aaaa">]>'
            "<testsuites><testsuite><testcase name='&a;'/></testsuite></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!-- c --><!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_input(self) -> None:
        cases = [
            "<testsuites><testsuite>",
            "<html/>",
            report('<testcase name="t" time="abc"/>'),
            report('<testcase name="t" time="-1"/>'),
            report('<testcase name="t" time="nan"/>'),
        ]
        for xml in cases:
            with self.subTest(xml=xml):
                with self.assertRaises(ValueError):
                    parse_junit_run(xml)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_error_message_omits_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(report('<testcase name="t" time="hunter2"/>') + "<")
        self.assertNotIn("hunter2", str(ctx.exception))


class ClassifyRunsTest(unittest.TestCase):
    def classify(self, *runs: str) -> dict[str, TestStats]:
        return {stats.identifier: stats for stats in classify_junit_reports(runs).tests}

    def test_multi_run_transitions(self) -> None:
        stats = self.classify(
            run(("a", PASSED), ("b", FAILED), ("c", PASSED), ("d", PASSED), ("e", FAILED)),
            run(("a", PASSED), ("b", FAILED), ("c", FAILED), ("d", PASSED), ("e", PASSED)),
            run(("a", PASSED), ("b", FAILED), ("c", PASSED), ("d", FAILED), ("e", PASSED)),
            run(("a", PASSED), ("b", FAILED), ("c", PASSED), ("d", FAILED), ("e", PASSED)),
        )
        self.assertEqual(stats["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.c"].classification, FLAKY)
        self.assertEqual(stats["pkg.c"].flips, 2)
        self.assertEqual(stats["pkg.c"].flakiness, Fraction(2, 3))
        self.assertEqual(stats["pkg.d"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.d"].flips, 1)
        # Fail-then-recover is not a regression; it is flaky.
        self.assertEqual(stats["pkg.e"].classification, FLAKY)
        self.assertEqual(stats["pkg.c"].pass_rate, Fraction(3, 4))
        self.assertEqual(stats["pkg.b"].pass_rate, Fraction(0))

    def test_skipped_outcomes_are_excluded(self) -> None:
        stats = self.classify(
            run(("a", PASSED), ("s", SKIPPED)),
            run(("a", SKIPPED), ("s", SKIPPED)),
            run(("a", FAILED), ("s", SKIPPED)),
        )
        a = stats["pkg.a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.passed, a.failed, a.skipped), (1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        self.assertEqual(a.flips, 1)
        s = stats["pkg.s"]
        self.assertEqual(s.classification, NEVER_EXECUTED)
        self.assertEqual((s.pass_rate, s.flakiness, s.duration_p95), (0, 0, 0.0))

    def test_test_missing_from_some_runs(self) -> None:
        stats = self.classify(run(("a", PASSED)), run(("b", PASSED)), run(("a", FAILED)))
        self.assertEqual(stats["pkg.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(stats["pkg.b"].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [CaseResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)
        ]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        (stats,) = classify_runs(runs).tests
        self.assertEqual(stats.duration_p95, 19.0)
        (single,) = classify_runs([[CaseResult("t", PASSED, 0.5)]]).tests
        self.assertEqual(single.duration_p95, 0.5)

    def test_empty_runs(self) -> None:
        report_ = classify_junit_reports([])
        self.assertEqual((report_.run_count, report_.tests), (0, ()))
        report_ = classify_junit_reports(["<testsuites/>", ""])
        self.assertEqual((report_.run_count, report_.tests), (2, ()))

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run(("stable_fail", FAILED), ("flip", PASSED), ("regress", PASSED), ("ok", PASSED),
                ("b_fail", FAILED)),
            run(("stable_fail", FAILED), ("flip", FAILED), ("regress", PASSED), ("ok", PASSED),
                ("b_fail", FAILED)),
            run(("stable_fail", FAILED), ("flip", PASSED), ("regress", FAILED), ("ok", PASSED),
                ("b_fail", FAILED)),
        ]
        order = [stats.identifier for stats in classify_junit_reports(runs).tests]
        self.assertEqual(
            order,
            ["pkg.flip", "pkg.regress", "pkg.b_fail", "pkg.stable_fail", "pkg.ok"],
        )


class RenderTest(unittest.TestCase):
    RUNS = [
        run(("a|b", PASSED), ("c", PASSED), time="0.5"),
        run(("a|b", FAILED), ("c", PASSED), time="1.5"),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(classify_junit_reports(self.RUNS))
        self.assertEqual(rendered, render_json(classify_junit_reports(list(self.RUNS))))
        payload = json.loads(rendered)
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["counts"], {NEWLY_REGRESSED: 1, STABLE_PASS: 1})
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.5,
                "failed": 1,
                "flakiness": 1.0,
                "flips": 1,
                "identifier": "pkg.a|b",
                "pass_rate": 0.5,
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        rendered = render_markdown(classify_junit_reports(self.RUNS))
        lines = rendered.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.a\\|b | newly_regressed | 50.0% | 1 | 1 | 0 | 1 | 1.500 |",
        )
        self.assertEqual(
            lines[5], "| 2 | pkg.c | stable_pass | 100.0% | 2 | 0 | 0 | 0 | 1.500 |"
        )
        self.assertEqual(len(lines), 6)

    def test_markdown_empty_report(self) -> None:
        rendered = render_markdown(classify_junit_reports([]))
        self.assertIn("_no tests_", rendered)


if __name__ == "__main__":
    unittest.main()
