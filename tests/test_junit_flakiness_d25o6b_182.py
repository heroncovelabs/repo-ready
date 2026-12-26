import json
import unittest

from repo_ready.junit_flakiness_d25o6b_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestCase,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(identifier, status, duration=None):
    return TestCase(identifier, status, duration)


def by_id(report):
    return {test.identifier: test for test in report.tests}


def junit(*cases):
    body = []
    for name, extra, attrs in cases:
        body.append(f'<testcase classname="pkg" name="{name}"{attrs}>{extra}</testcase>')
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


class ParseJunitTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        xml = junit(
            ("ok", "", ' time="0.5"'),
            ("bad", "<failure>x</failure>", ' time="1.25"'),
            ("err", "<error>y</error>", ""),
            ("skip", "<skipped/>", ' time="0"'),
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.ok", PASSED, 0.5),
                ("pkg.bad", FAILED, 1.25),
                ("pkg.err", FAILED, None),
                ("pkg.skip", SKIPPED, 0.0),
            ],
        )

    def test_rejects_doctype_before_root(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_internal_entity_expansion_payload(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_with_lowercase_keyword(self):
        xml = '<testsuites><!entity x "y"><testcase name="t"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_doctype_hidden_inside_comment(self):
        # Fail-closed: any declaration-looking text is refused, even in a comment.
        xml = "<testsuites><!-- <!DOCTYPE x> --><testcase name=\"t\"/></testsuites>"
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_invalid_time(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(junit(("t", "", f' time="{bad}"')))

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_empty_suites_and_empty_input(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("   \n"), ())
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())
        self.assertEqual(classify_runs([]).tests, ())
        self.assertEqual(classify_runs([[]]).run_count, 1)


class ClassificationTests(unittest.TestCase):
    def test_stable_pass(self):
        report = classify_runs([[case("t", PASSED)], [case("t", PASSED)]])
        test = by_id(report)["t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flakiness, 0.0)

    def test_stable_fail(self):
        report = classify_runs([[case("t", FAILED)], [case("t", FAILED)], [case("t", FAILED)]])
        test = by_id(report)["t"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.failure_count, 3)
        self.assertEqual(test.pass_rate, 0.0)

    def test_newly_regressed_after_passing_history(self):
        report = classify_runs(
            [[case("t", PASSED)], [case("t", PASSED)], [case("t", FAILED)]]
        )
        test = by_id(report)["t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 1)

    def test_single_failing_run_is_stable_fail_not_regression(self):
        report = classify_runs([[case("t", FAILED)]])
        self.assertEqual(by_id(report)["t"].classification, STABLE_FAIL)

    def test_alternating_outcomes_are_flaky_with_flakiness_score(self):
        runs = [[case("t", s)] for s in (PASSED, FAILED, PASSED, FAILED)]
        test = by_id(classify_runs(runs))["t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_fail_then_recover_is_flaky_not_regression(self):
        runs = [[case("t", FAILED)], [case("t", PASSED)], [case("t", PASSED)]]
        test = by_id(classify_runs(runs))["t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertAlmostEqual(test.flakiness, 0.5)

    def test_regression_after_flaky_history_is_flaky(self):
        runs = [[case("t", FAILED)], [case("t", PASSED)], [case("t", FAILED)]]
        self.assertEqual(by_id(classify_runs(runs))["t"].classification, FLAKY)

    def test_exact_pass_rate_is_ratio_of_counts(self):
        runs = [[case("t", PASSED)], [case("t", FAILED)], [case("t", PASSED)]]
        test = by_id(classify_runs(runs))["t"]
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual((test.passed, test.failed, test.runs), (2, 1, 3))

    def test_skipped_runs_excluded_from_classification_and_rate(self):
        runs = [[case("t", PASSED)], [case("t", SKIPPED)], [case("t", PASSED)]]
        test = by_id(classify_runs(runs))["t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.runs, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skipped_between_pass_and_fail_still_newly_regressed(self):
        runs = [[case("t", PASSED)], [case("t", SKIPPED)], [case("t", FAILED)]]
        self.assertEqual(by_id(classify_runs(runs))["t"].classification, NEWLY_REGRESSED)

    def test_only_skipped_is_not_classified(self):
        report = classify_runs([[case("t", SKIPPED)], [case("t", SKIPPED)]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ("t",))

    def test_test_absent_from_some_runs_uses_present_runs_only(self):
        runs = [[case("a", PASSED)], [case("b", FAILED)], [case("a", PASSED)]]
        report = classify_runs(runs)
        self.assertEqual(by_id(report)["a"].runs, 2)
        self.assertEqual(by_id(report)["b"].runs, 1)

    def test_duplicate_identifier_in_one_run_is_merged_worst_wins(self):
        report = classify_runs([[case("t", PASSED, 1.0), case("t", FAILED, 2.0)]])
        test = by_id(report)["t"]
        self.assertEqual(test.runs, 1)
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 3.0)

    def test_duration_p95_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[case("t", PASSED, d)] for d in durations]
        self.assertEqual(by_id(classify_runs(runs))["t"].duration_p95, 19.0)

    def test_duration_p95_ignores_skipped_and_missing(self):
        runs = [[case("t", PASSED, 4.0)], [case("t", SKIPPED, 100.0)], [case("t", PASSED)]]
        self.assertEqual(by_id(classify_runs(runs))["t"].duration_p95, 4.0)

    def test_duration_p95_none_without_durations(self):
        runs = [[case("t", PASSED)], [case("t", FAILED)]]
        self.assertIsNone(by_id(classify_runs(runs))["t"].duration_p95)

    def test_ranking_by_flakiness_then_failures_then_name(self):
        runs = [
            [case("steady_fail", FAILED), case("flaky", PASSED), case("zz", FAILED), case("aa", FAILED)],
            [case("steady_fail", FAILED), case("flaky", FAILED), case("zz", FAILED), case("aa", FAILED)],
            [case("steady_fail", FAILED), case("flaky", PASSED), case("zz", FAILED), case("aa", FAILED)],
        ]
        order = [t.identifier for t in classify_runs(runs).tests]
        self.assertEqual(order, ["flaky", "aa", "steady_fail", "zz"])


class RenderTests(unittest.TestCase):
    def setUp(self):
        runs = [
            [case("a|b", PASSED, 0.1), case("steady", FAILED, 0.2), case("never", SKIPPED)],
            [case("a|b", FAILED, 0.3), case("steady", FAILED, 0.2), case("never", SKIPPED)],
            [case("a|b", PASSED, 0.2), case("steady", FAILED, 0.2), case("never", SKIPPED)],
        ]
        self.report = classify_runs(runs)

    def test_json_is_sorted_and_deterministic(self):
        first = render_json(self.report)
        self.assertEqual(first, render_json(classify_runs(self._runs())))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(payload["summary"][FLAKY], 1)
        self.assertEqual(payload["summary"][STABLE_FAIL], 1)
        self.assertEqual(payload["not_executed"], ["never"])
        self.assertEqual([t["identifier"] for t in payload["tests"]], ["a|b", "steady"])
        self.assertEqual(payload["tests"][0]["pass_rate"], 2 / 3)
        self.assertEqual(first, json.dumps(payload, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_ranked_and_escaped(self):
        md = render_markdown(self.report)
        self.assertIn("| 1 | a\\|b | flaky | 2/3 |", md)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertEqual(rows[0].split("|")[1].strip(), "Rank")
        self.assertEqual(rows[1].split("|")[1].strip(), "1")
        self.assertIn("a\\|b", rows[1])
        self.assertIn("flaky", rows[1])
        self.assertIn("steady", rows[2])
        self.assertIn("## Never executed", md)
        self.assertIn("- never", md)

    def test_markdown_empty_report(self):
        md = render_markdown(classify_runs([]))
        self.assertIn("_No executed tests._", md)
        self.assertNotIn("| Rank", md)

    def test_markdown_deterministic(self):
        self.assertEqual(render_markdown(self.report), render_markdown(classify_runs(self._runs())))

    def _runs(self):
        return [
            [case("a|b", PASSED, 0.1), case("steady", FAILED, 0.2), case("never", SKIPPED)],
            [case("a|b", FAILED, 0.3), case("steady", FAILED, 0.2), case("never", SKIPPED)],
            [case("a|b", PASSED, 0.2), case("steady", FAILED, 0.2), case("never", SKIPPED)],
        ]


if __name__ == "__main__":
    unittest.main()
