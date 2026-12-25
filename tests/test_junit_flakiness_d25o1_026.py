import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_026 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def _report(cases: dict[str, str]) -> str:
    """Build a JUnit report from ``{identifier: "pass"|"fail"|"error"|"skip"}``."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }
    testcases = "".join(
        f'<testcase classname="pkg" name="{name}" time="1.0">{bodies[outcome]}</testcase>'
        for name, outcome in cases.items()
    )
    return f'<testsuites><testsuite name="s">{testcases}</testsuite></testsuites>'


def _classify(*runs: dict[str, str]):
    return classify_runs([parse_junit_xml(_report(run)) for run in runs])


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class TestParseJunitXml(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            "<testsuites>"
            '<testsuite name="a">'
            '<testcase classname="m.C" name="ok" time="0.25"/>'
            '<testcase classname="m.C" name="bad" time="1.5"><failure/></testcase>'
            '<testcase classname="m.C" name="err"><error/></testcase>'
            '<testcase name="skip"><skipped/></testcase>'
            "</testsuite>"
            "</testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("m.C.ok", PASSED, 0.25),
                CaseResult("m.C.bad", FAILED, 1.5),
                CaseResult("m.C.err", FAILED, None),
                CaseResult("skip", SKIPPED, None),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = '<testsuite><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("t", PASSED, None),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite tests="0"/></testsuites>'), ()
        )

    def test_rejects_internal_entity(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE t [<!ENTITY boom "secret">]>'
            '<testsuites><testsuite><testcase name="&boom;"/></testsuite></testsuites>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY") as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("secret", str(ctx.exception))

    def test_rejects_external_entity_and_billion_laughs(self) -> None:
        payloads = [
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]><testsuites/>',
            '<!doctype t [<!entity a "aaaa"><!entity b "&a;&a;">]><testsuites/>',
            "<!DOCTYPE testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_xml("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _classify(
            {"steady": "pass", "broken": "fail", "regress": "pass", "flip": "pass", "fixed": "fail"},
            {"steady": "pass", "broken": "error", "regress": "pass", "flip": "fail", "fixed": "pass"},
            {"steady": "pass", "broken": "fail", "regress": "fail", "flip": "pass", "fixed": "pass"},
            {"steady": "pass", "broken": "fail", "regress": "fail", "flip": "fail", "fixed": "pass"},
        )
        tests = _by_id(report)
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)

        self.assertEqual(tests["pkg.flip"].transitions, 3)
        self.assertEqual(tests["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_pass_rate_is_exact(self) -> None:
        report = _classify({"t": "fail"}, {"t": "pass"}, {"t": "pass"})
        self.assertEqual(report.tests[0].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_excluded(self) -> None:
        report = _classify(
            {"t": "pass", "ghost": "skip"},
            {"t": "skip", "ghost": "skip"},
            {"t": "fail"},
        )
        test = _by_id(report)["pkg.t"]
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(report.never_executed, ("pkg.ghost",))
        self.assertNotIn("pkg.ghost", _by_id(report))

    def test_absent_runs_are_ignored(self) -> None:
        report = _classify({"t": "pass"}, {}, {"t": "pass"})
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.tests[0].executed, 2)

    def test_empty_runs(self) -> None:
        report = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, ())
        self.assertEqual(classify_runs([]).run_count, 0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            (CaseResult("t", PASSED, float(seconds)),) for seconds in range(1, 21)
        ]
        runs.append((CaseResult("t", SKIPPED, 999.0),))
        runs.append((CaseResult("t", PASSED, None),))
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 19.0)
        self.assertEqual(test.executed, 21)

    def test_duplicate_cases_keep_failure(self) -> None:
        run = (CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0))
        test = classify_runs([run]).tests[0]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 2.0)

    def test_ties_rank_by_failures_then_identifier(self) -> None:
        report = _classify(
            {"a": "fail", "b": "fail", "c": "pass"},
            {"a": "fail", "b": "fail", "c": "pass"},
            {"a": "pass", "b": "fail", "c": "pass"},
        )
        self.assertEqual(
            [test.identifier for test in report.tests], ["pkg.a", "pkg.b", "pkg.c"]
        )
        report = _classify({"z": "fail", "y": "fail"})
        self.assertEqual([test.identifier for test in report.tests], ["pkg.y", "pkg.z"])


class TestRendering(unittest.TestCase):
    def _report(self):
        return _classify(
            {"good": "pass", "fl|ip": "pass", "gone": "skip"},
            {"good": "pass", "fl|ip": "fail"},
            {"good": "pass", "fl|ip": "pass"},
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = report_to_json(self._report())
        self.assertEqual(rendered, report_to_json(self._report()))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["never_executed"], ["pkg.gone"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "executed": 3,
                "failed": 1,
                "flakiness": "1",
                "identifier": "pkg.fl|ip",
                "pass_rate": "2/3",
                "passed": 2,
                "rank": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["identifier"], "pkg.good")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            report_to_markdown(self._report()),
            "| Rank | Test | Classification | Pass rate | Failures | Executed | Flakiness | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.fl\\|ip | flaky | 2/3 | 1 | 3 | 1 | 1.000 |\n"
            "| 2 | pkg.good | stable_pass | 1 | 0 | 3 | 0 | 1.000 |\n"
            "\n"
            "Never executed: pkg.gone\n",
        )

    def test_markdown_empty_report(self) -> None:
        rendered = report_to_markdown(classify_runs([]))
        self.assertEqual(len(rendered.splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
