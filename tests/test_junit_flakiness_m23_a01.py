import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_a01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, tuple[str, float]]) -> str:
    """Build a JUnit report from ``{name: (status, seconds)}``."""
    bodies = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="{seconds}">'
        f"{bodies[status]}</testcase>"
        for name, (status, seconds) in cases.items()
    )
    return f'<testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<testsuites><testsuite name="a">'
            '<testcase classname="m" name="ok" time="0.5"/>'
            '<testcase classname="m" name="bad" time="1"><failure message="x"/></testcase>'
            '<testcase classname="m" name="err"><error/></testcase>'
            '<testcase classname="m" name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestResult("m.bad", FAILED, 1.0),
                TestResult("m.err", FAILED, 0.0),
                TestResult("m.ok", PASSED, 0.5),
                TestResult("m.skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="e" tests="0"/>'), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())

    def test_duplicate_cases_merge_to_worst_outcome(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase name="t" time="2"><failure/></testcase>'
            '<testcase name="t" time="1"/>'
            "</testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), (TestResult("t", FAILED, 2.0),))

    def test_rejects_internal_entity(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE testsuites [<!ENTITY x "boom">]>'
            '<testsuites><testsuite><testcase name="&x;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_external_entity_and_lowercase_declarations(self) -> None:
        for xml in (
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY y "z"></testsuites>',
        ):
            with self.subTest(xml=xml), self.assertRaises(ValueError):
                parse_junit_xml(xml)

    def test_rejects_malformed_input_without_leaking_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))
        with self.assertRaises(ValueError):
            parse_junit_xml("")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="t" time="soon"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report(
                {
                    "stable": (PASSED, 1.0),
                    "broken": (FAILED, 0.1),
                    "flaky": (PASSED, 0.2),
                    "regressed": (PASSED, 0.3),
                    "skippy": (SKIPPED, 0.0),
                    "fixed": (FAILED, 0.4),
                }
            ),
            _report(
                {
                    "stable": (PASSED, 2.0),
                    "broken": (FAILED, 0.1),
                    "flaky": (FAILED, 0.2),
                    "regressed": (SKIPPED, 0.0),
                    "skippy": (SKIPPED, 0.0),
                    "fixed": (PASSED, 0.4),
                }
            ),
            _report(
                {
                    "stable": (PASSED, 3.0),
                    "broken": (FAILED, 0.1),
                    "flaky": (PASSED, 0.2),
                    "regressed": (FAILED, 0.9),
                    "skippy": (SKIPPED, 0.0),
                }
            ),
        ]
        self.report = {t.identifier: t for t in analyze_junit_runs(self.runs)}

    def test_multi_run_transitions(self) -> None:
        classes = {name: t.classification for name, t in self.report.items()}
        self.assertEqual(
            classes,
            {
                "pkg.stable": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.flaky": FLAKY,
                "pkg.regressed": NEWLY_REGRESSED,
                "pkg.fixed": FLAKY,
            },
        )
        self.assertEqual(self.report["pkg.flaky"].flips, 2)
        self.assertEqual(self.report["pkg.fixed"].history, "FP-")

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        regressed = self.report["pkg.regressed"]
        self.assertEqual(regressed.history, "PSF")
        self.assertEqual(regressed.skips, 1)
        self.assertEqual(regressed.pass_rate, Fraction(1, 2))
        self.assertEqual(regressed.duration_p95, 0.9)
        self.assertNotIn("pkg.skippy", self.report)

    def test_exact_pass_rate_and_p95(self) -> None:
        self.assertEqual(self.report["pkg.flaky"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.report["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(self.report["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.report["pkg.stable"].duration_p95, 3.0)

        durations = [TestResult("t", PASSED, float(i)) for i in range(1, 21)]
        (entry,) = classify_runs([[result] for result in durations])
        self.assertEqual(entry.duration_p95, 19.0)

    def test_regression_needs_trailing_failures_only(self) -> None:
        def classify(statuses: str) -> str:
            runs = [[TestResult("t", {"P": PASSED, "F": FAILED}[s], 0.0)] for s in statuses]
            return classify_runs(runs)[0].classification

        self.assertEqual(classify("PPFF"), NEWLY_REGRESSED)
        self.assertEqual(classify("PFPF"), FLAKY)
        self.assertEqual(classify("FPF"), FLAKY)
        self.assertEqual(classify("P"), STABLE_PASS)
        self.assertEqual(classify("F"), STABLE_FAIL)

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        ranked = [t.identifier for t in analyze_junit_runs(self.runs)]
        self.assertEqual(
            ranked,
            ["pkg.flaky", "pkg.fixed", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.runs)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(self.runs)))
        payload = json.loads(text)
        self.assertEqual(payload["tests"][0]["identifier"], "pkg.flaky")
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_triage_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.runs)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(len(lines), 2 + 5)
        self.assertEqual(
            lines[2], "| 1 | pkg.flaky | flaky | 2/3 | 1 | 2 | 0.200 | `PFP` |"
        )

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("| a\\|b |", render_markdown(report))

    def test_empty_report_renders(self) -> None:
        self.assertEqual(render_json(()), '{\n  "tests": []\n}\n')
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
