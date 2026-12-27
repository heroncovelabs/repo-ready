import json
import unittest

from repo_ready.junit_flakiness_d27o9a_170 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_cases,
    report_to_json,
    report_to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="0.5"><skipped/></testcase>'


def run_with(name: str, status: str, time: str = "1.0") -> str:
    case = {"P": ok, "F": bad}[status](name, time)
    return suite(case)


class TestParseJUnitCases(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_cases(suite(ok("a", "0.25"), bad("b"), skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("pkg.t.a", "passed", 0.25), ("pkg.t.b", "failed", 1.0), ("pkg.t.c", "skipped", 0.5)],
        )

    def test_error_element_fails_and_missing_time_is_zero(self):
        xml = '<testsuite><testcase name="e"><error type="E"/></testcase><testcase name="n"/></testsuite>'
        cases = parse_junit_cases(xml)
        self.assertEqual([c.status for c in cases], ["failed", "passed"])
        self.assertEqual([c.duration for c in cases], [0.0, 0.0])
        self.assertEqual(cases[1].identifier, "n")

    def test_namespaced_root_is_accepted(self):
        xml = '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="a"/></ns:testsuites>'
        self.assertEqual(parse_junit_cases(xml)[0].identifier, "a")

    def test_unnamed_case(self):
        self.assertEqual(parse_junit_cases("<testsuite><testcase/></testsuite>")[0].identifier, "<unnamed>")

    def test_empty_and_whitespace_input_yield_no_cases(self):
        self.assertEqual(parse_junit_cases(""), ())
        self.assertEqual(parse_junit_cases("  \n"), ())
        self.assertEqual(parse_junit_cases("\N{ZERO WIDTH NO-BREAK SPACE}" + suite()), ())

    def test_empty_suite_has_no_cases(self):
        self.assertEqual(parse_junit_cases("<testsuites><testsuite/></testsuites>"), ())

    def test_doctype_is_rejected(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_cases(xml)

    def test_entity_declaration_is_rejected_fail_closed(self):
        xml = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuite><testcase name=\"&lol;\"/></testsuite>"
        )
        with self.assertRaises(ValueError):
            parse_junit_cases(xml)

    def test_entity_declaration_after_prolog_is_rejected(self):
        xml = '<testsuite><!ENTITY x "y"><testcase name="a"/></testsuite>'
        with self.assertRaises(ValueError):
            parse_junit_cases(xml)

    def test_lowercase_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_cases("<!doctype testsuites><testsuites/>")

    def test_malformed_xml_raises_without_content(self):
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML at line 1"):
            parse_junit_cases("<testsuite><testcase name=secret></testsuite>")

    def test_invalid_time_is_rejected(self):
        for bad_time in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad_time), self.assertRaises(ValueError):
                parse_junit_cases(f'<testsuite><testcase name="a" time="{bad_time}"/></testsuite>')

    def test_non_string_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_cases(None)  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def classify(self, sequence: str):
        """Build runs for a test named 'a' from a string like 'PPFS'."""
        runs = []
        for symbol in sequence:
            if symbol == "S":
                runs.append(suite(skip("a")))
            else:
                runs.append(run_with("a", symbol))
        report = classify_runs(runs)
        return report.tests[0] if report.tests else None

    def test_stable_pass(self):
        test = self.classify("PPPP")
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flakiness, 0.0)

    def test_stable_fail(self):
        test = self.classify("FFF")
        self.assertEqual(test.category, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.failed, 3)

    def test_newly_regressed_when_passing_history_turns_to_persistent_failure(self):
        test = self.classify("PPFF")
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertAlmostEqual(test.flakiness, 1 / 3)

    def test_single_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(self.classify("PF").category, NEWLY_REGRESSED)

    def test_interleaved_outcomes_are_flaky(self):
        test = self.classify("PFPF")
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_fail_then_pass_is_flaky_not_regression(self):
        self.assertEqual(self.classify("FP").category, FLAKY)

    def test_fail_pass_fail_is_flaky(self):
        self.assertEqual(self.classify("FPF").category, FLAKY)

    def test_skipped_runs_are_excluded_from_rates(self):
        test = self.classify("PSFS")
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)

    def test_skip_between_identical_outcomes_does_not_add_flakiness(self):
        test = self.classify("PSP")
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.flakiness, 0.0)

    def test_test_only_skipped_is_omitted(self):
        self.assertIsNone(self.classify("SSS"))

    def test_absent_test_contributes_nothing(self):
        runs = [suite(ok("a")), suite(ok("b")), suite(ok("a"))]
        report = classify_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["pkg.t.a"].runs, 2)
        self.assertEqual(by_id["pkg.t.b"].runs, 1)
        self.assertEqual(by_id["pkg.t.a"].category, STABLE_PASS)

    def test_p95_uses_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20 seconds
        runs = [suite(ok("a", d)) for d in durations]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.p95_duration, 19.0)

    def test_p95_single_run(self):
        self.assertEqual(classify_runs([suite(ok("a", "2.5"))]).tests[0].p95_duration, 2.5)

    def test_p95_ignores_skipped_durations(self):
        test = classify_runs([suite(skip("a")), suite(ok("a", "3"))]).tests[0]
        self.assertEqual(test.p95_duration, 3.0)

    def test_empty_runs_and_empty_suites(self):
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        report = classify_runs(["<testsuites/>", ""])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            suite(ok("z"), bad("b"), ok("c"), bad("a")),
            suite(bad("z"), ok("b"), ok("c"), bad("a")),
        ]
        report = classify_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["pkg.t.b", "pkg.t.z", "pkg.t.a", "pkg.t.c"],
        )

    def test_rejects_str_runs_and_bad_documents(self):
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([None])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            classify_runs(['<!DOCTYPE x [<!ENTITY a "b">]><x/>'])


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.report = classify_runs(
            [suite(ok("a"), bad("b")), suite(bad("a"), bad("b")), suite(ok("a"), bad("b"))]
        )

    def test_json_is_sorted_and_deterministic(self):
        text = report_to_json(self.report)
        self.assertEqual(text, report_to_json(self.report))
        payload = json.loads(text)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(list(payload["tests"][0].keys()), sorted(payload["tests"][0].keys()))
        self.assertEqual(payload["tests"][0]["identifier"], "pkg.t.a")
        self.assertAlmostEqual(payload["tests"][0]["pass_rate"], 2 / 3)
        self.assertEqual(payload["tests"][1]["category"], "stable_fail")

    def test_markdown_table_is_ranked(self):
        text = report_to_markdown(self.report)
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 2)
        self.assertIn("| 1 | pkg.t.a | flaky | 3 | 0.6667 | 1 | 0 | 1.0000 |", rows[0])
        self.assertIn("| 2 | pkg.t.b | stable_fail |", rows[1])

    def test_markdown_escapes_pipes(self):
        report = classify_runs([suite('<testcase name="x|y"/>')])
        self.assertIn("x\\|y", report_to_markdown(report))

    def test_empty_report_renders(self):
        report = classify_runs([])
        self.assertIn("No executed tests.", report_to_markdown(report))
        self.assertEqual(json.loads(report_to_json(report)), {"run_count": 0, "tests": []})


if __name__ == "__main__":
    unittest.main()
