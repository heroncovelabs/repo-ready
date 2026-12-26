import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_119 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str, time: str = "1.0") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body[outcome]}</testcase>'


def _run(**outcomes: str) -> str:
    cases = "".join(_case(name, outcome) for name, outcome in outcomes.items())
    return f"<testsuites><testsuite name='s'>{cases}</testsuite></testsuites>"


def _report(*runs: str):
    return classify_runs([parse_junit_xml(run) for run in runs])


def _by_id(report):
    return {t.test_id.split("::")[1]: t for t in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0' encoding='UTF-8'?><testsuite name='s'>"
            "<testcase classname='a.B' name='ok' time='0.5'/>"
            "<testcase classname='a.B' name='bad'><error/></testcase>"
            "<testcase name='skip'><skipped/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_xml(xml.encode()),
            {
                "a.B::ok": CaseResult(PASSED, 0.5),
                "a.B::bad": CaseResult(FAILED, 0.0),
                "skip": CaseResult(SKIPPED, 0.0),
            },
        )

    def test_duplicate_case_in_run_keeps_failure(self) -> None:
        xml = (
            "<testsuite><testcase name='t' time='2'><failure/></testcase>"
            "<testcase name='t' time='1'/></testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), {"t": CaseResult(FAILED, 2.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), {})

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!entity hidden --></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_non_utf8_bytes(self) -> None:
        payload = '<!DOCTYPE t [<!ENTITY x "y">]><testsuites/>'.encode("utf-16")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", "<testsuite><testcase/></testsuite>",
                        "<testsuite><testcase name='t' time='-1'/></testsuite>",
                        "<testsuite><testcase name='t' time='abc'/></testsuite>"]:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _report(
            _run(stable="passed", broken="failed", regress="passed", flip="passed", fixed="failed"),
            _run(stable="passed", broken="failed", regress="passed", flip="failed", fixed="failed"),
            _run(stable="passed", broken="failed", regress="failed", flip="passed", fixed="passed"),
            _run(stable="passed", broken="failed", regress="failed", flip="failed", fixed="passed"),
        )
        tests = _by_id(report)
        self.assertEqual(tests["stable"].classification, STABLE_PASS)
        self.assertEqual(tests["broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["flip"].classification, FLAKY)
        self.assertEqual(tests["fixed"].classification, FLAKY)
        self.assertEqual(tests["flip"].flips, 3)
        self.assertEqual(tests["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.T::flip", "pkg.T::fixed", "pkg.T::regress", "pkg.T::broken", "pkg.T::stable"],
        )

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report = _report(
            _run(t="passed", never="skipped"),
            _run(t="skipped", never="skipped"),
            _run(never="skipped"),
            _run(t="failed"),
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.history, (PASSED, SKIPPED, ABSENT, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.unexecuted, ("pkg.T::never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            {"t": CaseResult(PASSED, float(seconds))} for seconds in range(20, 0, -1)
        ]
        runs.append({"t": CaseResult(SKIPPED, 999.0)})
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests, report.unexecuted), (1, (), ()))
        self.assertEqual(classify_runs([]).run_count, 0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.report = _report(
            _run(a="passed", b="failed", c="skipped"),
            _run(a="failed", b="failed", c="skipped"),
            _run(a="passed", b="failed", c="skipped"),
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.T::a", "pkg.T::b"])
        self.assertEqual(payload["tests"][0]["pass_rate"], "2/3")
        self.assertEqual(payload["tests"][0]["classification"], FLAKY)
        self.assertEqual(payload["unexecuted"], ["pkg.T::c"])

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| pkg.T::a | flaky | 2 | 1 | 2 | 0 | 66.67% | 1.000 |"
        )
        self.assertEqual(
            lines[5], "| pkg.T::b | stable_fail | 0 | 3 | 0 | 0 | 0.00% | 1.000 |"
        )
        self.assertEqual(lines[-1], "- pkg.T::c")

    def test_markdown_escapes_pipes(self) -> None:
        report = classify_runs([{"a|b": CaseResult(PASSED, 0.0)}])
        self.assertIn("| a\\|b | stable_pass |", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
