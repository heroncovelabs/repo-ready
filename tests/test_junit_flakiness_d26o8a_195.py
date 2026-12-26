import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    JUnitFlakinessError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='pkg' name='{name}' time='{time}'><failure/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='pkg' name='{name}'><skipped/></testcase>"


def _classify(*reports: str):
    return classify_runs([parse_junit_xml(r) for r in reports])


class ParseTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _report(
            _ok("a", "0.5"),
            _fail("b"),
            "<testcase name='c'><error/></testcase>",
            _skip("d"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.a", PASSED, 0.5),
                CaseResult("pkg.b", FAILED, 1.0),
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root(self) -> None:
        xml = "<testsuite>" + _ok("a") + "</testsuite>"
        self.assertEqual(len(parse_junit_xml(xml)), 1)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuite tests='0'></testsuite>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_undefined_entity_and_malformed(self) -> None:
        for payload in ["<testsuites>&x;</testsuites>", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)

    def test_rejects_invalid_time(self) -> None:
        for time in ("abc", "-1", "nan"):
            with self.subTest(time=time):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(_report(_ok("a", time)))


class ClassifyTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _classify(
            _report(_ok("stable"), _fail("broken"), _ok("regress"), _ok("flaky")),
            _report(_ok("stable"), _fail("broken"), _ok("regress"), _fail("flaky")),
            _report(_ok("stable"), _fail("broken"), _fail("regress"), _ok("flaky")),
            _report(_ok("stable"), _fail("broken"), _fail("regress"), _fail("flaky")),
        )
        by_id = {s.identifier: s for s in report.tests}
        self.assertEqual(by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flaky"].classification, FLAKY)
        self.assertEqual(by_id["pkg.flaky"].transitions, 3)
        self.assertEqual(by_id["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [s.identifier for s in report.tests],
            ["pkg.flaky", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_recovered_failure_is_flaky(self) -> None:
        report = _classify(_report(_fail("a")), _report(_ok("a")))
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_exact_pass_rate(self) -> None:
        report = _classify(_report(_ok("a")), _report(_fail("a")), _report(_fail("a")))
        self.assertEqual(report.tests[0].pass_rate, Fraction(1, 3))

    def test_skipped_runs_are_ignored(self) -> None:
        report = _classify(
            _report(_ok("a"), _skip("never")),
            _report(_skip("a"), _skip("never")),
            _report(_fail("a")),
        )
        (stats,) = report.tests
        self.assertEqual(stats.classification, NEWLY_REGRESSED)
        self.assertEqual((stats.passed, stats.failed, stats.skipped), (1, 1, 1))
        self.assertEqual(report.never_executed, ("pkg.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report(_ok("a", str(t))) for t in range(1, 21)]
        self.assertEqual(_classify(*runs).tests[0].duration_p95, 19.0)
        self.assertEqual(_classify(_report(_ok("a", "2.5"))).tests[0].duration_p95, 2.5)

    def test_duplicate_case_in_run_counts_as_failure(self) -> None:
        report = _classify(_report(_ok("a"), _fail("a")))
        self.assertEqual(report.tests[0].classification, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (0, (), ()))
        report = _classify("<testsuites/>", "<testsuite/>")
        self.assertEqual((report.run_count, report.tests), (2, ()))


class RenderTest(unittest.TestCase):
    def _report(self):
        return _classify(
            _report(_ok("b"), _ok("a|pipe"), _skip("z")),
            _report(_fail("b"), _ok("a|pipe")),
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(self._report())
        self.assertEqual(first, render_json(self._report()))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["never_executed"], ["pkg.z"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.0,
                "failed": 1,
                "identifier": "pkg.b",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "transitions": 1,
            },
        )

    def test_markdown_table(self) -> None:
        text = render_markdown(self._report())
        self.assertIn("| 1 | pkg.b | newly_regressed | 1 | 1 | 1/2 | 1.000 |", text)
        self.assertIn("| 2 | pkg.a\\|pipe | stable_pass | 0 | 0 | 2/2 | 1.000 |", text)
        self.assertIn("- pkg.z", text)
        self.assertEqual(text, render_markdown(self._report()))


if __name__ == "__main__":
    unittest.main()
