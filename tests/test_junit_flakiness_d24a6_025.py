import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_025 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitXmlError,
    TestCaseResult,
    aggregate_runs,
    classify_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: tuple[str, str, float]) -> str:
    """Build a JUnit XML report from (name, status, seconds) tuples."""
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg.Mod" name="{name}" time="{seconds}">'
        f"{body[status]}</testcase>"
        for name, status, seconds in cases
    )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<testsuite>"
            '<testcase classname="a.B" name="ok" time="0.5"/>'
            '<testcase classname="a.B" name="bad" time="1.25"><failure/></testcase>'
            '<testcase name="err"><error/></testcase>'
            '<testcase classname="a.B" name="skip"><skipped/></testcase>'
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml.encode("utf-8")),
            (
                TestCaseResult("a.B.ok", PASSED, 0.5),
                TestCaseResult("a.B.bad", FAILED, 1.25),
                TestCaseResult("err", FAILED, 0.0),
                TestCaseResult("a.B.skip", SKIPPED, 0.0),
            ),
        )

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ()
        )

    def test_rejects_internal_entity_payload(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            '<testsuites><testcase name="&lol2;"/></testsuites>'
        )
        with self.assertRaises(JunitXmlError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_external_entity_payload_as_bytes(self) -> None:
        xml = (
            b'<!doctype t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            b"<testsuites><testcase name='&xxe;'/></testsuites>"
        )
        with self.assertRaises(JunitXmlError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_anywhere(self) -> None:
        with self.assertRaises(JunitXmlError):
            parse_junit_xml("<testsuites><!-- x --><!ENTITY a 'b'></testsuites>")

    def test_rejects_malformed_and_unexpected_documents(self) -> None:
        for bad in ("", "<testsuites>", "<html/>", b"\xff\xfe<testsuites/>"):
            with self.subTest(bad=bad), self.assertRaises(JunitXmlError):
                parse_junit_xml(bad)
        with self.assertRaises(JunitXmlError):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]


class ClassificationTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(("steady", PASSED, 1), ("broken", FAILED, 1), ("regress", PASSED, 1),
                    ("flip", PASSED, 1), ("fixed", FAILED, 1)),
            _report(("steady", PASSED, 2), ("broken", FAILED, 2), ("regress", PASSED, 2),
                    ("flip", FAILED, 2), ("fixed", PASSED, 2)),
            _report(("steady", PASSED, 3), ("broken", FAILED, 3), ("regress", FAILED, 3),
                    ("flip", PASSED, 3), ("fixed", PASSED, 3)),
        ]
        tests = _by_id(classify_reports(runs))

        self.assertEqual(tests["pkg.Mod.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.Mod.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.Mod.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.Mod.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.Mod.fixed"].classification, FLAKY)

        flip = tests["pkg.Mod.flip"]
        self.assertEqual(flip.transitions, 2)
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.outcomes, (PASSED, FAILED, PASSED))
        self.assertEqual(tests["pkg.Mod.regress"].transitions, 1)

    def test_newly_regressed_requires_trailing_failures_only(self) -> None:
        runs = [_report(("t", status, 1)) for status in (PASSED, PASSED, FAILED, FAILED)]
        test = classify_reports(runs).tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _report(("t", PASSED, 1), ("never", SKIPPED, 0)),
            _report(("t", SKIPPED, 0), ("never", SKIPPED, 0)),
            _report(("other", PASSED, 1)),
            _report(("t", PASSED, 2)),
        ]
        report = classify_reports(runs)
        test = _by_id(report)["pkg.Mod.t"]

        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, None, PASSED))
        self.assertEqual(report.skipped_tests, ("pkg.Mod.never",))
        self.assertNotIn("pkg.Mod.never", _by_id(report))

    def test_skip_between_pass_and_fail_is_newly_regressed(self) -> None:
        runs = [_report(("t", status, 1)) for status in (PASSED, SKIPPED, FAILED)]
        self.assertEqual(classify_reports(runs).tests[0].classification, NEWLY_REGRESSED)

    def test_duration_p95_uses_nearest_rank_over_executed_runs(self) -> None:
        durations = [float(n) for n in range(1, 21)]
        runs = [[TestCaseResult("t", PASSED, d)] for d in durations]
        runs.append([TestCaseResult("t", SKIPPED, 999.0)])
        self.assertEqual(aggregate_runs(runs).tests[0].duration_p95, 19.0)

    def test_duplicate_cases_in_one_run_prefer_failure(self) -> None:
        run = [TestCaseResult("t", PASSED, 1.0), TestCaseResult("t", FAILED, 2.0)]
        test = aggregate_runs([run]).tests[0]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 2.0)

    def test_empty_inputs(self) -> None:
        for runs in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(runs=runs):
                report = classify_reports(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_tests, ())


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _report(("a", PASSED, 1), ("b", FAILED, 1), ("c", PASSED, 1), ("d", FAILED, 1)),
            _report(("a", FAILED, 1), ("b", FAILED, 1), ("c", PASSED, 1), ("d", PASSED, 1)),
            _report(("a", PASSED, 1), ("b", FAILED, 1), ("c", PASSED, 1), ("d", PASSED, 1)),
        ]

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [t.identifier for t in classify_reports(self.runs).tests]
        self.assertEqual(ranked, ["pkg.Mod.a", "pkg.Mod.d", "pkg.Mod.b", "pkg.Mod.c"])

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_reports(self.runs))
        second = render_json(classify_reports(list(self.runs)))
        self.assertEqual(first, second)

        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 2, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        top = payload["tests"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["identifier"], "pkg.Mod.a")
        self.assertEqual(top["pass_rate"], "2/3")
        self.assertEqual(top["outcomes"], [PASSED, FAILED, PASSED])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_reports(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertIn("| 1 | pkg.Mod.a | flaky | 2/3 | 2 | 1 | 0 | 2 | 1.000 |", lines)
        self.assertIn("| 3 | pkg.Mod.b | stable_fail | 0/3 | 0 | 3 | 0 | 0 | 1.000 |", lines)

    def test_markdown_empty_and_escaping(self) -> None:
        self.assertIn("_No executed tests._", render_markdown(classify_reports([])))
        run = [TestCaseResult("x|y", PASSED, 0.0), TestCaseResult("z", SKIPPED, 0.0)]
        markdown = render_markdown(aggregate_runs([run]))
        self.assertIn("| x\\|y |", markdown)
        self.assertIn("Never executed: `z`", markdown)


if __name__ == "__main__":
    unittest.main()
