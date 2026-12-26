import json
import unittest

from repo_ready.junit_flakiness_d26o7a_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x"/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class MultiRunTransitionTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        runs = [_suite(_ok("a"), _fail("b")), _suite(_ok("a"), _fail("b"))]
        report = analyze_runs(runs)
        tests = _by_id(report)
        self.assertEqual(tests["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.a"].pass_rate, 1.0)
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.b"].pass_rate, 0.0)
        self.assertEqual(tests["pkg.b"].flips, 0)

    def test_newly_regressed_on_pass_then_fail(self):
        runs = [_suite(_ok("a")), _suite(_ok("a")), _suite(_fail("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 1)

    def test_flaky_when_fail_then_pass(self):
        runs = [_suite(_fail("a")), _suite(_ok("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, 0.5)

    def test_flaky_with_multiple_flips_and_exact_rate(self):
        runs = [_suite(_ok("a")), _suite(_fail("a")), _suite(_ok("a")), _suite(_ok("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 2)
        self.assertEqual(test.pass_rate, 0.75)

    def test_repeated_failure_after_regression_is_flaky_not_new(self):
        runs = [_suite(_ok("a")), _suite(_fail("a")), _suite(_fail("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, FLAKY)

    def test_single_failing_run_is_stable_fail(self):
        test = _by_id(analyze_runs([_suite(_fail("a"))]))["pkg.a"]
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_missing_test_in_some_runs_uses_present_runs_only(self):
        runs = [_suite(_ok("a")), _suite(), _suite(_ok("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.runs, 2)
        self.assertEqual(analyze_runs(runs).runs, 3)

    def test_p95_nearest_rank(self):
        durations = [str(i) for i in range(1, 21)]  # 1..20 seconds
        runs = [_suite(_ok("a", d)) for d in durations]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.p95_duration, 19.0)

    def test_p95_single_value_and_missing_time(self):
        runs = [_suite('<testcase classname="pkg" name="a"/>')]
        self.assertEqual(_by_id(analyze_runs(runs))["pkg.a"].p95_duration, 0.0)
        runs = [_suite(_ok("b", "2.5"))]
        self.assertEqual(_by_id(analyze_runs(runs))["pkg.b"].p95_duration, 2.5)


class SkippedTests(unittest.TestCase):
    def test_skipped_runs_are_ignored_for_rate_and_classification(self):
        runs = [_suite(_skip("a")), _suite(_ok("a")), _suite(_skip("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.runs, 1)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skipped_between_failures_is_not_a_flip(self):
        runs = [_suite(_fail("a")), _suite(_skip("a")), _suite(_fail("a"))]
        test = _by_id(analyze_runs(runs))["pkg.a"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flips, 0)

    def test_skipped_only_tests_are_listed_separately(self):
        runs = [_suite(_skip("z"), _ok("a")), _suite(_skip("z"))]
        report = analyze_runs(runs)
        self.assertEqual(report.skipped_only, ("pkg.z",))
        self.assertNotIn("pkg.z", _by_id(report))

    def test_skipped_durations_excluded_from_p95(self):
        skipped = '<testcase classname="pkg" name="a" time="99"><skipped/></testcase>'
        runs = [_suite(skipped), _suite(_ok("a", "1"))]
        self.assertEqual(_by_id(analyze_runs(runs))["pkg.a"].p95_duration, 1.0)


class EmptyInputTests(unittest.TestCase):
    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_suites_and_blank_documents(self):
        report = analyze_runs(["", "   ", _suite(), '<testsuites/>'])
        self.assertEqual(report.runs, 4)
        self.assertEqual(report.tests, ())

    def test_empty_run_renders(self):
        report = analyze_runs([_suite()])
        self.assertIn("# Flakiness triage (1 runs)", to_markdown(report))
        self.assertEqual(json.loads(to_json(report))["tests"], [])


class RankingAndOutputTests(unittest.TestCase):
    def test_ranking_by_flips_then_failures_then_name(self):
        runs = [
            _suite(_ok("a"), _fail("b"), _ok("c"), _ok("d")),
            _suite(_fail("a"), _fail("b"), _ok("c"), _fail("d")),
            _suite(_ok("a"), _fail("b"), _ok("c"), _ok("d")),
        ]
        ids = [t.identifier for t in analyze_runs(runs).tests]
        self.assertEqual(ids[:2], ["pkg.a", "pkg.d"])
        self.assertEqual(ids[2:], ["pkg.b", "pkg.c"])

    def test_json_is_sorted_and_deterministic(self):
        runs = [_suite(_ok("b"), _ok("a")), _suite(_fail("a"), _ok("b"))]
        first = to_json(analyze_runs(runs))
        self.assertEqual(first, to_json(analyze_runs(runs)))
        data = json.loads(first)
        self.assertEqual(data["runs"], 2)
        self.assertEqual(data["tests"][0]["identifier"], "pkg.a")
        self.assertEqual(data["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_escapes_pipes(self):
        runs = [_suite(_ok("a|b")), _suite(_fail("a|b"))]
        md = to_markdown(analyze_runs(runs))
        self.assertIn("| 1 | pkg.a\\|b | newly_regressed | 2 | 1 | 0.5000 | 1 | 1.000 |", md)

    def test_markdown_lists_skipped_only(self):
        md = to_markdown(analyze_runs([_suite(_skip("z"))]))
        self.assertIn("## Skipped only", md)
        self.assertIn("- pkg.z", md)


class EntityRejectionTests(unittest.TestCase):
    def test_doctype_with_entity_is_rejected(self):
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE testsuites [<!ENTITY x "boom">]>\n'
            "<testsuites><testsuite><testcase name=\"&x;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            analyze_runs([_suite(_ok("a")), payload])

    def test_doctype_after_comment_is_rejected(self):
        payload = "<!-- c --><!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([payload])

    def test_doctype_with_bom_is_rejected(self):
        payload = "\N{ZERO WIDTH NO-BREAK SPACE}<!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([payload])

    def test_external_entity_is_rejected(self):
        payload = '<!DOCTYPE r [<!ENTITY e SYSTEM "file:///etc/passwd">]><r>&e;</r>'
        with self.assertRaises(ValueError):
            analyze_runs([payload])

    def test_undefined_entity_reference_is_malformed(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites><testcase name=\"&nope;\"/></testsuites>"])

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_runs(["<testsuites><secret-token-xyz"])
        self.assertNotIn("secret-token-xyz", str(ctx.exception))


class ValidationTests(unittest.TestCase):
    def test_single_string_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs(_suite(_ok("a")))

    def test_non_string_document_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs([None])

    def test_invalid_time_attributes_are_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    analyze_runs([_suite(_ok("a", bad))])

    def test_tuple_input_is_accepted(self):
        report = analyze_runs((_suite(_ok("a")),))
        self.assertEqual(report.runs, 1)


if __name__ == "__main__":
    unittest.main()
