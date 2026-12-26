import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_131 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        "<failure message='boom'>token=hunter2</failure></testcase>"
    )


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = junit(
            ok("a", "1.5"),
            fail("b"),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            skip("d"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.a", PASSED, 1.5),
                CaseResult("pkg.b", FAILED, 0.1),
                CaseResult("pkg.c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", PASSED, 0.0),))

    def test_empty_suites_and_empty_input(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(junit()), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY a "x">]>'
            "<testsuites>&a;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --></testsuites><!entity a 'x'>",
            "<!-- lead --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_wrong_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase></testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_rejects_invalid_time_without_echoing_content(self) -> None:
        for raw in ("abc", "-1", "nan"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, "invalid time") as ctx:
                    parse_junit_run(junit(ok("a", raw)))
                self.assertNotIn(raw, str(ctx.exception))


class TestClassification(unittest.TestCase):
    def classify(self, *runs: str) -> dict[str, object]:
        report = analyze_junit_runs(list(runs))
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self.classify(
            junit(ok("steady"), fail("broken"), ok("regress"), ok("flip"), fail("fixed")),
            junit(ok("steady"), fail("broken"), ok("regress"), fail("flip"), fail("fixed")),
            junit(ok("steady"), fail("broken"), fail("regress"), ok("flip"), ok("fixed")),
            junit(ok("steady"), fail("broken"), fail("regress"), fail("flip"), ok("fixed")),
        )
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].flips, 3)
        self.assertEqual(tests["pkg.regress"].flips, 1)
        self.assertEqual(tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.steady"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))

    def test_regression_then_recovery_is_flaky(self) -> None:
        tests = self.classify(junit(ok("t")), junit(fail("t")), junit(ok("t")))
        self.assertEqual(tests["pkg.t"].classification, FLAKY)
        self.assertEqual(tests["pkg.t"].pass_rate, Fraction(2, 3))

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report = analyze_junit_runs(
            [
                junit(ok("t"), skip("never")),
                junit(skip("t"), skip("never")),
                junit(fail("t")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_tests_missing_from_some_runs(self) -> None:
        tests = self.classify(junit(ok("a")), junit(), junit(ok("a"), fail("b")))
        self.assertEqual(tests["pkg.a"].history, (PASSED, PASSED))
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)

    def test_empty_runs(self) -> None:
        report = aggregate_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = analyze_junit_runs([junit(), "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests), (2, ()))

    def test_duplicate_cases_in_one_run_take_worst_outcome(self) -> None:
        tests = self.classify(junit(fail("t", "1"), ok("t", "2")))
        self.assertEqual(tests["pkg.t"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.t"].duration_p95, 2.0)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [junit(ok("t", str(i))) for i in range(1, 21)]
        runs.append(junit(skip("t")))
        tests = self.classify(*runs)
        self.assertEqual(tests["pkg.t"].duration_p95, 19.0)
        self.assertEqual(self.classify(junit(ok("t", "3")))["pkg.t"].duration_p95, 3.0)
        tests = self.classify(*[junit(ok("t", str(i))) for i in (5, 1, 9)])
        self.assertEqual(tests["pkg.t"].duration_p95, 9.0)

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        report = analyze_junit_runs(
            [
                junit(ok("z"), ok("y"), fail("x"), fail("w"), ok("v")),
                junit(fail("z"), fail("y"), fail("x"), fail("w"), ok("v")),
                junit(ok("z"), fail("y"), fail("x"), ok("w"), ok("v")),
            ]
        )
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.z", "pkg.w", "pkg.y", "pkg.x", "pkg.v"],
        )


class TestRendering(unittest.TestCase):
    RUNS = [
        junit(ok("stable"), ok("flip", "0.5"), skip("gone")),
        junit(ok("stable"), fail("flip", "1.25")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        payload = json.loads(text)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        self.assertEqual(payload["skipped_only"], ["pkg.gone"])
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            first,
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 1.25,
                "executed": 2,
                "failed": 1,
                "flips": 1,
                "history": [PASSED, FAILED],
                "identifier": "pkg.flip",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(payload["tests"][1]["pass_rate"], "1")
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.RUNS))
        lines = text.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | pkg.flip | newly_regressed | 50.00% | 1/2 | 1 | 1 | 1.250 |",
        )
        self.assertEqual(
            lines[5],
            "| 2 | pkg.stable | stable_pass | 100.00% | 2/2 | 0 | 0 | 0.100 |",
        )
        self.assertIn("- pkg.gone", lines)
        self.assertTrue(text.endswith("\n"))

    def test_markdown_escapes_and_empty_report(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        self.assertIn("| a\\|b |", render_markdown(analyze_junit_runs([xml])))
        self.assertIn("_no executed tests_", render_markdown(aggregate_runs([])))


if __name__ == "__main__":
    unittest.main()
