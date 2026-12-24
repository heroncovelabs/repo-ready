import json
import unittest

from repo_ready.junit_flakiness_d24a6_088 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    FlakinessReport,
    analyze_junit_runs,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def suite(*cases: str) -> str:
    return "<testsuites><testsuite name='unit'>" + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='pkg.t' name='{name}' time='{time}'/>"


def bad(name: str, time: str = "1.0") -> str:
    return (
        f"<testcase classname='pkg.t' name='{name}' time='{time}'>"
        "<failure message='x'/></testcase>"
    )


def err(name: str) -> str:
    return f"<testcase classname='pkg.t' name='{name}'><error type='E'/></testcase>"


def skip(name: str) -> str:
    return f"<testcase classname='pkg.t' name='{name}'><skipped/></testcase>"


def by_id(report: FlakinessReport) -> dict:
    return {test.identifier: test for test in report.tests}


class MultiRunClassificationTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        report = analyze_junit_runs([suite(ok("a"), bad("b")), suite(ok("a"), bad("b"))])
        tests = by_id(report)
        self.assertEqual(tests["pkg.t.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.t.a"].pass_rate, 1.0)
        self.assertEqual(tests["pkg.t.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.t.b"].pass_rate, 0.0)
        self.assertEqual(report.run_count, 2)

    def test_alternating_results_are_flaky(self):
        report = analyze_junit_runs(
            [suite(ok("a")), suite(bad("a")), suite(ok("a")), suite(bad("a"))]
        )
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.runs, 4)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.transitions, 3)
        self.assertEqual(test.flakiness, 1.0)

    def test_newly_regressed_when_only_latest_run_fails(self):
        report = analyze_junit_runs([suite(ok("a")), suite(ok("a")), suite(bad("a"))])
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.flakiness, 0.5)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        report = analyze_junit_runs([suite(bad("a")), suite(ok("a"))])
        self.assertEqual(by_id(report)["pkg.t.a"].classification, FLAKY)

    def test_failing_then_passing_then_failing_is_flaky(self):
        report = analyze_junit_runs([suite(bad("a")), suite(ok("a")), suite(bad("a"))])
        self.assertEqual(by_id(report)["pkg.t.a"].classification, FLAKY)

    def test_single_run_has_zero_flakiness(self):
        report = analyze_junit_runs([suite(ok("a"), bad("b"))])
        tests = by_id(report)
        self.assertEqual(tests["pkg.t.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.t.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.t.a"].flakiness, 0.0)
        self.assertEqual(tests["pkg.t.a"].transitions, 0)

    def test_test_absent_from_some_runs_uses_only_executed_runs(self):
        report = analyze_junit_runs([suite(ok("a")), suite(), suite(ok("a"))])
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_error_element_counts_as_failure(self):
        report = analyze_junit_runs([suite(err("a")), suite(err("a"))])
        self.assertEqual(by_id(report)["pkg.t.a"].classification, STABLE_FAIL)

    def test_duplicate_case_in_one_run_failure_wins(self):
        report = analyze_junit_runs([suite(ok("a"), bad("a"))])
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.runs, 1)
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.classification, STABLE_FAIL)


class SkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_affect_pass_rate(self):
        report = analyze_junit_runs([suite(ok("a")), suite(skip("a")), suite(ok("a"))])
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_is_not_a_transition(self):
        report = analyze_junit_runs([suite(ok("a")), suite(skip("a")), suite(bad("a"))])
        test = by_id(report)["pkg.t.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_only_skipped_tests_are_not_reported(self):
        report = analyze_junit_runs([suite(skip("a")), suite(skip("a"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 2)


class EmptyInputTests(unittest.TestCase):
    def test_empty_documents_yield_no_tests(self):
        for xml_text in ("", "   \n", suite()):
            with self.subTest(xml_text=xml_text):
                report = analyze_junit_runs([xml_text, xml_text])
                self.assertEqual(report.tests, ())
                self.assertEqual(report.run_count, 2)

    def test_bom_prefixed_document_is_accepted(self):
        report = analyze_junit_runs([BOM + suite(ok("a"))])
        self.assertIn("pkg.t.a", by_id(report))

    def test_no_runs_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_junit_runs([])

    def test_non_sequence_inputs_are_rejected(self):
        with self.assertRaises(TypeError):
            analyze_junit_runs(suite(ok("a")))
        with self.assertRaises(TypeError):
            analyze_junit_runs(None)
        with self.assertRaises(TypeError):
            analyze_junit_runs([None])

    def test_unnamed_testcase_identifier(self):
        report = analyze_junit_runs(["<testsuites><testcase/></testsuites>"])
        self.assertIn("<unnamed>", by_id(report))


class DurationTests(unittest.TestCase):
    def test_p95_uses_nearest_rank(self):
        runs = [suite(ok("a", str(value))) for value in range(1, 21)]
        test = by_id(analyze_junit_runs(runs))["pkg.t.a"]
        # ceil(0.95 * 20) = 19 -> 19th smallest value
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_of_single_run(self):
        test = by_id(analyze_junit_runs([suite(ok("a", "0.25"))]))["pkg.t.a"]
        self.assertEqual(test.duration_p95, 0.25)

    def test_missing_time_is_zero(self):
        xml_text = "<testsuites><testcase classname='c' name='n'/></testsuites>"
        self.assertEqual(by_id(analyze_junit_runs([xml_text]))["c.n"].duration_p95, 0.0)

    def test_skipped_durations_are_excluded_from_p95(self):
        runs = [suite(ok("a", "5.0")), suite(skip("a"))]
        self.assertEqual(by_id(analyze_junit_runs(runs))["pkg.t.a"].duration_p95, 5.0)

    def test_invalid_time_is_rejected(self):
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    analyze_junit_runs([suite(ok("a", value))])


class XmlRejectionTests(unittest.TestCase):
    ENTITY_BOMB = (
        '<?xml version="1.0"?>\n'
        "<!DOCTYPE testsuites [\n"
        '  <!ENTITY a "aaaaaaaaaa">\n'
        '  <!ENTITY b "&a;&a;&a;&a;&a;">\n'
        "]>\n"
        "<testsuites><testsuite name='x'>"
        "<testcase name='&b;'/></testsuite></testsuites>"
    )

    def test_entity_declaration_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_junit_runs([self.ENTITY_BOMB])
        self.assertNotIn("aaaa", str(ctx.exception))

    def test_doctype_after_comment_and_pi_is_rejected(self):
        xml_text = (
            "<?xml version='1.0'?><!-- c --><?pi x?>"
            "<!DOCTYPE testsuites SYSTEM 'http://example.invalid/x.dtd'>"
            "<testsuites/>"
        )
        with self.assertRaises(ValueError):
            analyze_junit_runs([xml_text])

    def test_doctype_after_bom_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_junit_runs([BOM + "<!DOCTYPE testsuites><testsuites/>"])

    def test_entity_rejected_in_any_run(self):
        with self.assertRaises(ValueError):
            analyze_junit_runs([suite(ok("a")), self.ENTITY_BOMB])

    def test_malformed_xml_is_rejected_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_junit_runs(["<testsuites><testcase name='secret-token'"])
        self.assertIn("malformed JUnit XML", str(ctx.exception))
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_namespaced_junit_is_accepted(self):
        xml_text = (
            "<testsuites xmlns='urn:junit'><testsuite>"
            "<testcase name='a' classname='c'/></testsuite></testsuites>"
        )
        self.assertIn("c.a", by_id(analyze_junit_runs([xml_text])))

    def test_non_string_run_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_junit_runs([b"<testsuites/>"])


class RankingAndRenderingTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_junit_runs(
            [
                suite(ok("steady"), bad("broken"), ok("flip"), ok("reg")),
                suite(ok("steady"), bad("broken"), bad("flip"), ok("reg")),
                suite(ok("steady"), bad("broken"), ok("flip"), bad("reg")),
            ]
        )

    def test_ranked_by_flakiness_then_failures_then_identifier(self):
        identifiers = [test.identifier for test in self.report.tests]
        self.assertEqual(
            identifiers, ["pkg.t.flip", "pkg.t.reg", "pkg.t.broken", "pkg.t.steady"]
        )

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(self.report))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["tests"][0]["identifier"], "pkg.t.flip")
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertTrue(first.endswith("\n"))

    def test_markdown_table(self):
        markdown = to_markdown(self.report)
        self.assertIn("| Rank | Test | Classification |", markdown)
        self.assertIn("| 1 | pkg.t.flip | flaky |", markdown)
        self.assertIn("| 2 | pkg.t.reg | newly_regressed |", markdown)
        self.assertIn("| 3 | pkg.t.broken | stable_fail |", markdown)
        self.assertIn("| 4 | pkg.t.steady | stable_pass |", markdown)
        self.assertEqual(markdown, to_markdown(self.report))

    def test_markdown_escapes_pipes(self):
        report = analyze_junit_runs(
            ["<testsuites><testcase classname='a|b' name='c'/></testsuites>"]
        )
        self.assertIn(r"a\|b.c", to_markdown(report))

    def test_markdown_for_empty_report(self):
        report = analyze_junit_runs([suite()])
        markdown = to_markdown(report)
        self.assertIn("_No executed tests found._", markdown)
        self.assertNotIn("| Rank |", markdown)


if __name__ == "__main__":
    unittest.main()
