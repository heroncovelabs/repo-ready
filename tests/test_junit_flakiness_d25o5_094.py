import json
import unittest

from repo_ready.junit_flakiness_d25o5_094 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_cases,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'><failure message='x'/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='m' name='{name}' time='0'><skipped/></testcase>"


class TestParseJunitCases(unittest.TestCase):
    def test_parses_passed_failed_skipped_and_durations(self) -> None:
        cases = parse_junit_cases(_suite(_ok("a", "0.5"), _fail("b", "2"), _skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("m.a", "passed", 0.5), ("m.b", "failed", 2.0), ("m.c", "skipped", 0.0)],
        )

    def test_error_child_counts_as_failure_and_namespaces_are_ignored(self) -> None:
        xml = (
            "<ns:testsuites xmlns:ns='urn:x'><ns:testcase name='e'>"
            "<ns:error/></ns:testcase></ns:testsuites>"
        )
        cases = parse_junit_cases(xml)
        self.assertEqual([(c.identifier, c.status) for c in cases], [("e", "failed")])

    def test_empty_and_whitespace_input_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_cases(""), ())
        self.assertEqual(parse_junit_cases("   \n"), ())

    def test_empty_suite_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_cases(_suite()), ())

    def test_missing_time_defaults_to_zero(self) -> None:
        cases = parse_junit_cases("<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual(cases[0].duration, 0.0)

    def test_rejects_doctype_fail_closed(self) -> None:
        xml = "<?xml version='1.0'?><!DOCTYPE testsuites><testsuites/>"
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_rejects_entity_declaration_and_expansion(self) -> None:
        payload = (
            "<?xml version='1.0'?>\n"
            "<!DOCTYPE testsuites [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]>\n"
            "<testsuites><testcase name='&xxe;'/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_cases(payload)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_lowercase_entity_declaration_inside_comment(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_cases("<!-- <!entity a 'b'> --><testsuite/>")

    def test_undefined_entity_without_doctype_is_malformed(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML"):
            parse_junit_cases("<testsuite><testcase name='&nope;'/></testsuite>")

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "line 1"):
            parse_junit_cases("<testsuite><testcase>")

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_cases(_suite(_ok("a", bad)))

    def test_non_string_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_cases(None)  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        runs = [_suite(_ok("a"), _fail("b")), _suite(_ok("a"), _fail("b"))]
        report = analyze_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["m.a"].classification, STABLE_PASS)
        self.assertEqual(by_id["m.b"].classification, STABLE_FAIL)
        self.assertEqual(by_id["m.a"].pass_rate, 1.0)
        self.assertEqual(by_id["m.b"].pass_rate, 0.0)
        self.assertEqual(by_id["m.a"].flakiness, 0.0)

    def test_newly_regressed_requires_passes_then_final_failure(self) -> None:
        runs = [_suite(_ok("a")), _suite(_ok("a")), _suite(_fail("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 1)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)
        self.assertAlmostEqual(test.flakiness, 0.5)

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        (test,) = analyze_runs([_suite(_fail("a"))]).tests
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_recovery_after_failure_is_flaky(self) -> None:
        runs = [_suite(_fail("a")), _suite(_ok("a")), _suite(_ok("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)
        self.assertAlmostEqual(test.flakiness, 0.5)

    def test_alternating_outcomes_are_flaky_with_full_flakiness(self) -> None:
        runs = [_suite(_ok("a")), _suite(_fail("a")), _suite(_ok("a")), _suite(_fail("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        runs = [_suite(_ok("a")), _suite(_skip("a")), _suite(_fail("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)

    def test_skipped_only_test_is_listed_but_not_classified(self) -> None:
        report = analyze_runs([_suite(_skip("z")), _suite(_skip("z"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("m.z",))

    def test_test_missing_from_some_runs_counts_only_where_present(self) -> None:
        runs = [_suite(_ok("a")), _suite(), _suite(_fail("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(analyze_runs(runs).run_count, 3)

    def test_duplicate_case_in_one_run_fails_if_any_instance_fails(self) -> None:
        runs = [_suite(_ok("a"), _fail("a")), _suite(_ok("a"), _ok("a"))]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.classification, FLAKY)

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [_suite(_ok("a", str(float(i)))) for i in range(1, 21)]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_single_run(self) -> None:
        (test,) = analyze_runs([_suite(_ok("a", "0.25"))]).tests
        self.assertEqual(test.duration_p95, 0.25)

    def test_empty_runs_and_empty_suites(self) -> None:
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        report = analyze_runs([_suite(), ""])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_rejects_bad_runs_argument(self) -> None:
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs([None])  # type: ignore[list-item]

    def test_entity_payload_in_any_run_fails_closed(self) -> None:
        bad = "<!DOCTYPE testsuites [<!ENTITY e 'x'>]><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([_suite(_ok("a")), bad])


class TestOutputs(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _suite(_ok("a"), _fail("b"), _ok("c"), _skip("d")),
            _suite(_ok("a"), _ok("b"), _fail("c")),
            _suite(_fail("a"), _ok("b"), _fail("c")),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = analyze_runs(self.runs).to_json()
        second = analyze_runs(self.runs).to_json()
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["m.a", "m.b", "m.c"])
        self.assertEqual(data["skipped_only"], ["m.d"])
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))
        by_id = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_id["m.a"]["classification"], "newly_regressed")
        self.assertEqual(by_id["m.b"]["classification"], "flaky")

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        md = analyze_runs(self.runs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertTrue(rows[0].startswith("| Rank |"))
        ranked = [row.split("|")[2].strip() for row in rows[1:]]
        # a: [p, p, f] flakiness 0.5, failed 1
        # b: [f, p, p] flakiness 0.5, failed 1
        # c: [p, f, f] flakiness 0.5, failed 2 -> ranked first by failures
        self.assertEqual(ranked, ["m.c", "m.a", "m.b"])

    def test_markdown_escapes_pipes(self) -> None:
        md = analyze_runs([_suite(_ok("a|b"))]).to_markdown()
        self.assertIn("m.a\\|b", md)


if __name__ == "__main__":
    unittest.main()
