import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    UnsafeXMLError,
    classify_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure>x</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseJunitXmlTest(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        text = junit(
            ok("a", "1.5"),
            fail("b"),
            '<testcase name="c"><error type="E"/></testcase>',
            skip("d"),
            '<testcase classname="pkg" name="e" time="bogus"/>',
        )
        self.assertEqual(
            parse_junit_xml(text),
            (
                CaseResult("pkg.a", PASSED, 1.5),
                CaseResult("pkg.b", FAILED, 0.1),
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
                CaseResult("pkg.e", PASSED, 0.0),
            ),
        )

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="x" tests="0"></testsuite>'), ())
        report = classify_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(UnsafeXMLError):
                parse_junit_xml(payload)

    def test_rejects_malformed_and_foreign_roots(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuites>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_junit_runs(
            [
                junit(ok("steady"), fail("broken"), ok("regress"), ok("flip"), fail("fixed"), skip("off")),
                junit(ok("steady"), fail("broken"), ok("regress"), fail("flip"), ok("fixed"), skip("off")),
                junit(ok("steady"), fail("broken"), fail("regress"), ok("flip"), ok("fixed"), skip("off")),
                junit(ok("steady"), fail("broken"), fail("regress"), fail("flip"), ok("fixed")),
            ]
        )
        self.by_id = {test.test_id: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(
            {test_id: test.classification for test_id, test in self.by_id.items()},
            {
                "pkg.steady": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.regress": NEWLY_REGRESSED,
                "pkg.flip": FLAKY,
                "pkg.fixed": FLAKY,
            },
        )
        self.assertEqual(self.by_id["pkg.flip"].flips, 3)
        self.assertEqual(self.by_id["pkg.regress"].flips, 1)
        self.assertEqual(self.by_id["pkg.flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.fixed"].pass_rate, Fraction(3, 4))

    def test_ranking_by_flips_then_failures(self) -> None:
        self.assertEqual(
            [test.test_id for test in self.report.tests],
            ["pkg.flip", "pkg.regress", "pkg.fixed", "pkg.broken", "pkg.steady"],
        )

    def test_skipped_outcomes_are_not_executions(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.off",))
        report = classify_runs(
            [
                [CaseResult("t", PASSED, 1.0)],
                [CaseResult("t", SKIPPED, 0.0)],
                [CaseResult("t", PASSED, 3.0)],
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.skipped, test.flips), (2, 0, 1, 0))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.history, (PASSED, SKIPPED, PASSED))

    def test_skip_between_pass_and_fail_still_regresses(self) -> None:
        report = classify_runs(
            [[CaseResult("t", PASSED, 0.0)], [CaseResult("t", SKIPPED, 0.0)], [CaseResult("t", FAILED, 0.0)]]
        )
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        runs = [[CaseResult("t", PASSED, 2.0)], [CaseResult("t", FAILED, 7.0)]]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 7.0)


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [junit(ok("b|pipe"), fail("a")), junit(fail("b|pipe"), fail("a"), skip("z"))]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_junit_runs(self.reports))
        self.assertEqual(first, render_json(classify_junit_runs(self.reports)))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual([test["test_id"] for test in data["tests"]], ["pkg.b|pipe", "pkg.a"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(data["skipped_only"], ["pkg.z"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_junit_runs(self.reports))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.b\\|pipe | newly_regressed | 1/2 | 1 | 1 | 0 | 1 | 0.100 |"
        )
        self.assertEqual(lines[5], "| 2 | pkg.a | stable_fail | 0/1 | 0 | 2 | 0 | 0 | 0.100 |")
        self.assertEqual(lines[-1], "Skipped in every run: pkg.z")


if __name__ == "__main__":
    unittest.main()
