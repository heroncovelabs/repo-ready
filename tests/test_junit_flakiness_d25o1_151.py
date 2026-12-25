import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_151 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    classify_junit_runs,
    classify_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure>token=hunter2</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class TestParseJUnitRun(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            ok("a", "1.5"),
            fail("b"),
            '<testcase classname="pkg" name="c"><error type="E"/></testcase>',
            skip("d"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                TestResult("pkg.a", PASSED, 1.5),
                TestResult("pkg.b", FAILED, 0.1),
                TestResult("pkg.c", FAILED, 0.0),
                TestResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestResult("t", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(junit()), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("boom", str(ctx.exception))

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for bad in ["<testsuites>", "", "<report/>", junit(ok("a", "-1")), junit(ok("a", "x"))]:
            with self.subTest(bad=bad):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(bad)
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            junit(ok("stable"), fail("broken"), ok("regressed"), fail("flaky"), ok("recovered")),
            junit(ok("stable"), fail("broken"), ok("regressed"), ok("flaky"), fail("recovered")),
            junit(ok("stable"), fail("broken"), fail("regressed"), fail("flaky"), ok("recovered")),
            junit(ok("stable"), fail("broken"), fail("regressed"), ok("flaky"), ok("recovered")),
        ]
        report = classify_junit_runs(runs)
        by_id = {test.test_id: test for test in report.tests}

        self.assertEqual(report.run_count, 4)
        self.assertEqual(by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.flaky"].classification, FLAKY)
        self.assertEqual(by_id["pkg.recovered"].classification, FLAKY)
        self.assertEqual(by_id["pkg.flaky"].flips, 3)
        self.assertEqual(by_id["pkg.flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.recovered"].pass_rate, Fraction(3, 4))
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.flaky", "pkg.recovered", "pkg.regressed", "pkg.broken", "pkg.stable"],
        )

    def test_skipped_runs_are_not_executed(self) -> None:
        runs = [
            junit(ok("t"), skip("never")),
            junit(skip("t"), skip("never")),
            junit(fail("t")),
        ]
        report = classify_junit_runs(runs)
        (test,) = report.tests
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 99.0)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duplicate_ids_in_one_run_keep_worst_outcome(self) -> None:
        run = [TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)]
        (test,) = classify_runs([run]).tests
        self.assertEqual(test.outcomes, (FAILED,))
        self.assertEqual(test.duration_p95, 2.0)

    def test_no_runs_and_empty_suites(self) -> None:
        for runs in ([], [junit(), "<testsuites/>"]):
            with self.subTest(runs=runs):
                report = classify_junit_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    RUNS = [
        junit(ok("a|b", "0.25"), fail("z"), ok("y")),
        junit(fail("a|b", "0.5"), fail("z"), fail("y")),
        junit(ok("a|b", "1"), skip("s"), ok("y")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = classify_junit_runs(self.RUNS)
        text = report_to_json(report)
        self.assertEqual(text, report_to_json(classify_junit_runs(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            [test["test_id"] for test in payload["tests"]], ["pkg.a|b", "pkg.y", "pkg.z"]
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], 0.6667)
        self.assertEqual(payload["tests"][0]["duration_p95"], 1.0)
        self.assertEqual(payload["skipped_only"], ["pkg.s"])

    def test_markdown_triage_table(self) -> None:
        lines = report_to_markdown(classify_junit_runs(self.RUNS)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2], "| 1 | pkg.a\\|b | flaky | 2/3 (66.67%) | 1 | 2 | 3 | 1.000 |"
        )
        self.assertIn("| 3 | pkg.z | stable_fail |", lines[4])
        self.assertEqual(lines[-1], "Skipped in every run: pkg.s")


if __name__ == "__main__":
    unittest.main()
