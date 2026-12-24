import json
import unittest

from repo_ready.junit_flakiness_d24a6_161 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    to_json,
    to_markdown,
)


def _run(**cases: str) -> str:
    """Build a JUnit report; values are 'p' (pass), 'f' (fail), 's' (skip)."""
    body = []
    for name, outcome in cases.items():
        time = "0.5"
        if outcome == "p":
            body.append(f'<testcase classname="m" name="{name}" time="{time}"/>')
        elif outcome == "f":
            body.append(
                f'<testcase classname="m" name="{name}" time="{time}">'
                '<failure message="boom"/></testcase>'
            )
        else:
            body.append(
                f'<testcase classname="m" name="{name}"><skipped/></testcase>'
            )
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def _by_name(report):
    return {test.identifier: test for test in report.tests}


class ClassificationTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self):
        report = analyze_runs([_run(a="p", b="f"), _run(a="p", b="f")])
        tests = _by_name(report)
        self.assertEqual(tests["m.a"].classification, STABLE_PASS)
        self.assertEqual(tests["m.a"].pass_rate, 1.0)
        self.assertEqual(tests["m.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["m.b"].pass_rate, 0.0)

    def test_newly_regressed_when_passes_end_in_failure_streak(self):
        report = analyze_runs([_run(a="p"), _run(a="p"), _run(a="f"), _run(a="f")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_single_failing_run_after_passes_is_newly_regressed(self):
        report = analyze_runs([_run(a="p"), _run(a="p"), _run(a="f")])
        self.assertEqual(_by_name(report)["m.a"].classification, NEWLY_REGRESSED)

    def test_flip_flop_is_flaky(self):
        report = analyze_runs([_run(a="p"), _run(a="f"), _run(a="p"), _run(a="f")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_rate, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_fail_then_recover_is_flaky_not_regression(self):
        report = analyze_runs([_run(a="f"), _run(a="p")])
        self.assertEqual(_by_name(report)["m.a"].classification, FLAKY)

    def test_fail_pass_fail_pattern_with_partial_streak_is_flaky(self):
        report = analyze_runs([_run(a="p"), _run(a="f"), _run(a="p"), _run(a="p"), _run(a="f")])
        self.assertEqual(_by_name(report)["m.a"].classification, FLAKY)

    def test_flip_rate_for_single_run_is_zero(self):
        report = analyze_runs([_run(a="f")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.flip_rate, 0.0)
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_pass_rate_is_exact_fraction(self):
        report = analyze_runs([_run(a="p"), _run(a="p"), _run(a="f")])
        self.assertEqual(_by_name(report)["m.a"].pass_rate, 2 / 3)

    def test_test_absent_from_some_runs_uses_executed_runs_only(self):
        report = analyze_runs([_run(a="p"), _run(b="p"), _run(a="p")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.classification, STABLE_PASS)


class SkippedTests(unittest.TestCase):
    def test_skipped_outcomes_do_not_count_towards_pass_rate(self):
        report = analyze_runs([_run(a="p"), _run(a="s"), _run(a="p")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_fail_and_pass_does_not_create_flip(self):
        report = analyze_runs([_run(a="f"), _run(a="s"), _run(a="f")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flip_rate, 0.0)

    def test_only_skipped_test_is_listed_without_verdict(self):
        report = analyze_runs([_run(a="s", b="p"), _run(a="s", b="p")])
        self.assertEqual(report.skipped_only, ("m.a",))
        self.assertEqual([t.identifier for t in report.tests], ["m.b"])

    def test_skipped_only_tests_do_not_appear_in_markdown_table(self):
        md = to_markdown(analyze_runs([_run(a="s")]))
        self.assertIn("Skipped only (no verdict): m.a", md)
        self.assertIn("_No executed tests._", md)


class EmptyInputTests(unittest.TestCase):
    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_suite_and_blank_documents_have_no_tests(self):
        report = analyze_runs(
            [
                '<testsuites><testsuite name="empty"/></testsuites>',
                "   \n",
                '<testsuites><testsuite name="e" tests="0"></testsuite></testsuites>',
            ]
        )
        self.assertEqual(report.runs, 3)
        self.assertEqual(report.tests, ())

    def test_empty_suite_in_one_run_keeps_other_runs(self):
        report = analyze_runs(["<testsuites/>", _run(a="p")])
        test = _by_name(report)["m.a"]
        self.assertEqual(test.runs, 1)
        self.assertEqual(test.classification, STABLE_PASS)


class DurationTests(unittest.TestCase):
    def test_p95_uses_nearest_rank(self):
        runs = []
        for seconds in range(1, 21):
            runs.append(
                f'<testsuites><testsuite><testcase classname="m" name="a" '
                f'time="{seconds}"/></testsuite></testsuites>'
            )
        # ceil(0.95 * 20) = 19 -> 19th smallest of 1..20
        self.assertEqual(_by_name(analyze_runs(runs))["m.a"].duration_p95, 19.0)

    def test_missing_time_counts_as_zero(self):
        run = '<testsuites><testsuite><testcase classname="m" name="a"/></testsuite></testsuites>'
        self.assertEqual(_by_name(analyze_runs([run]))["m.a"].duration_p95, 0.0)

    def test_negative_time_is_rejected(self):
        run = '<testsuites><testcase classname="m" name="a" time="-1"/></testsuites>'
        with self.assertRaises(ValueError):
            analyze_runs([run])

    def test_non_numeric_time_is_rejected(self):
        run = '<testsuites><testcase classname="m" name="a" time="soon"/></testsuites>'
        with self.assertRaises(ValueError):
            analyze_runs([run])

    def test_nan_time_is_rejected(self):
        run = '<testsuites><testcase classname="m" name="a" time="nan"/></testsuites>'
        with self.assertRaises(ValueError):
            analyze_runs([run])


class RankingAndRenderingTests(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs(
            [
                _run(stable="p", flaky="p", broken="f"),
                _run(stable="p", flaky="f", broken="f"),
                _run(stable="p", flaky="p", broken="f"),
            ]
        )

    def test_ranked_by_flakiness_then_failures(self):
        names = [t.identifier for t in self.report.tests]
        self.assertEqual(names, ["m.flaky", "m.broken", "m.stable"])

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(analyze_runs(
            [
                _run(stable="p", flaky="p", broken="f"),
                _run(stable="p", flaky="f", broken="f"),
                _run(stable="p", flaky="p", broken="f"),
            ]
        )))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["tests"][0]["identifier"], "m.flaky")
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertTrue(first.endswith("\n"))

    def test_markdown_table_rows_follow_ranking(self):
        lines = to_markdown(self.report).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test |"))
        self.assertIn("| 1 | m.flaky | flaky | 3 | 0.6667 |", lines[2])
        self.assertIn("| 2 | m.broken | stable_fail |", lines[3])
        self.assertIn("| 3 | m.stable | stable_pass |", lines[4])

    def test_markdown_escapes_pipes_in_names(self):
        md = to_markdown(analyze_runs([_run(**{"x|y": "p"})]))
        self.assertIn("m.x\\|y", md)

    def test_empty_report_renders(self):
        self.assertIn("_No executed tests._", to_markdown(analyze_runs([])))
        self.assertEqual(json.loads(to_json(analyze_runs([])))["tests"], [])


class XmlSafetyTests(unittest.TestCase):
    def test_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(['<!DOCTYPE testsuites><testsuites/>'])

    def test_entity_payload_is_rejected_without_expansion(self):
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testcase name=\"&lol;\"/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([_run(a="p"), payload])
        self.assertNotIn("lol", str(ctx.exception))

    def test_doctype_after_comment_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<!-- c --><!DOCTYPE x><testsuites/>"])

    def test_lowercase_entity_declaration_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(['<testsuites><!entity x "y"></testsuites>'])

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_runs(["<testsuites><testcase></testsuites>"])
        self.assertIn("malformed JUnit XML", str(ctx.exception))

    def test_non_string_run_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs([b"<testsuites/>"])

    def test_string_instead_of_sequence_is_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_non_sequence_runs_are_rejected(self):
        with self.assertRaises(TypeError):
            analyze_runs(None)

    def test_bom_prefixed_report_is_accepted(self):
        report = analyze_runs(["\ufeff" + _run(a="p")])
        self.assertEqual(_by_name(report)["m.a"].classification, STABLE_PASS)


if __name__ == "__main__":
    unittest.main()
