import json
import unittest

from repo_ready.junit_flakiness_d25o5_095 import (
    FLAKY,
    FAILED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(identifier, status, duration=0.0):
    return CaseRun(identifier, status, duration)


def _suite(*cases):
    """Build a JUnit document from (name, status, time) tuples."""
    parts = []
    for name, status, time in cases:
        body = {
            "pass": "",
            "fail": "<failure message='x'>boom</failure>",
            "error": "<error message='x'>boom</error>",
            "skip": "<skipped/>",
        }[status]
        parts.append(f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>')
    return "<testsuites><testsuite name='s'>" + "".join(parts) + "</testsuite></testsuites>"


class TestParseJunitXml(unittest.TestCase):
    def test_parses_pass_fail_error_and_skip(self):
        xml = _suite(("a", "pass", "0.5"), ("b", "fail", "1.25"), ("c", "error", "2"), ("d", "skip", "0"))
        runs = parse_junit_xml(xml)
        self.assertEqual(
            runs,
            (
                _case("pkg.mod.a", PASSED, 0.5),
                _case("pkg.mod.b", FAILED, 1.25),
                _case("pkg.mod.c", FAILED, 2.0),
                _case("pkg.mod.d", SKIPPED, 0.0),
            ),
        )

    def test_namespaced_document_and_unnamed_case(self):
        xml = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testcase name="t" time="1"/>'
            "<ns:testcase/></ns:testsuites>"
        )
        runs = parse_junit_xml(xml)
        self.assertEqual(runs, (_case("t", PASSED, 1.0), _case("<unnamed>", PASSED, 0.0)))

    def test_missing_time_defaults_to_zero(self):
        runs = parse_junit_xml("<testsuite><testcase name='t'/></testsuite>")
        self.assertEqual(runs, (_case("t", PASSED, 0.0),))

    def test_duplicate_identifier_in_one_run_collapses(self):
        xml = (
            "<testsuite>"
            "<testcase name='t' time='1'/><testcase name='t' time='2'><failure/></testcase>"
            "<testcase name='u' time='1'><skipped/></testcase>"
            "<testcase name='u' time='1'/>"
            "</testsuite>"
        )
        runs = parse_junit_xml(xml)
        self.assertEqual(runs, (_case("t", FAILED, 3.0), _case("u", PASSED, 2.0)))

    def test_empty_inputs_yield_no_cases(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("   \n"), ())
        self.assertEqual(parse_junit_xml("\ufeff<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='e'/></testsuites>"), ())

    def test_type_error_for_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")
        with self.assertRaises(TypeError):
            parse_junit_xml(None)

    def test_malformed_xml_raises_value_error_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'></testsuites>")
        self.assertIn("malformed JUnit XML", str(ctx.exception))
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_doctype_is_rejected(self):
        xml = '<?xml version="1.0"?>\n<!DOCTYPE testsuites SYSTEM "http://x/evil.dtd">\n<testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_doctype_after_comment_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!-- hi --><!DOCTYPE testsuites><testsuites/>")

    def test_internal_entity_expansion_is_rejected(self):
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testcase name='&lol2;'/></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_entity_declaration_without_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!ENTITY x 'y'><testsuites/>")

    def test_lowercase_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_invalid_time_attributes_are_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_xml(f"<testsuite><testcase name='t' time='{bad}'/></testsuite>")


class TestClassifyRuns(unittest.TestCase):
    def _classes(self, histories):
        runs = [[_case(name, status, 1.0) for name, status in run] for run in self._transpose(histories)]
        report = classify_runs(runs)
        return {test.identifier: test.classification for test in report.tests}

    @staticmethod
    def _transpose(histories):
        """histories: {name: [status per run]} -> per-run lists."""
        length = max(len(seq) for seq in histories.values())
        runs = []
        for index in range(length):
            run = []
            for name, seq in histories.items():
                if index < len(seq) and seq[index] is not None:
                    run.append((name, seq[index]))
            runs.append(run)
        return runs

    def test_stable_pass_and_stable_fail(self):
        classes = self._classes({"a": [PASSED, PASSED, PASSED], "b": [FAILED, FAILED]})
        self.assertEqual(classes, {"a": STABLE_PASS, "b": STABLE_FAIL})

    def test_newly_regressed_only_when_latest_run_fails_after_all_passes(self):
        classes = self._classes({"a": [PASSED, PASSED, FAILED]})
        self.assertEqual(classes, {"a": NEWLY_REGRESSED})

    def test_single_failing_run_is_stable_fail_not_regression(self):
        self.assertEqual(self._classes({"a": [FAILED]}), {"a": STABLE_FAIL})

    def test_pass_then_fail_then_pass_is_flaky(self):
        self.assertEqual(self._classes({"a": [PASSED, FAILED, PASSED]}), {"a": FLAKY})

    def test_fail_then_pass_is_flaky_not_regressed(self):
        self.assertEqual(self._classes({"a": [FAILED, PASSED]}), {"a": FLAKY})

    def test_pass_fail_pass_fail_is_flaky_not_regressed(self):
        self.assertEqual(self._classes({"a": [PASSED, FAILED, PASSED, FAILED]}), {"a": FLAKY})

    def test_skipped_runs_are_ignored_for_classification_and_rate(self):
        runs = [
            [_case("a", PASSED, 1.0)],
            [_case("a", SKIPPED, 0.0)],
            [_case("a", FAILED, 3.0)],
            [_case("a", SKIPPED, 0.0)],
        ]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flakiness, 1.0)

    def test_skipped_in_every_run_is_unclassified(self):
        report = classify_runs([[_case("z", SKIPPED)], [_case("z", SKIPPED)]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ("z",))

    def test_empty_runs_and_empty_suites(self):
        report = classify_runs([])
        self.assertEqual((report.run_count, report.tests, report.unclassified), (0, (), ()))
        report = classify_runs([(), ()])
        self.assertEqual((report.run_count, report.tests), (2, ()))
        report = analyze_junit_runs(["<testsuites/>", ""])
        self.assertEqual((report.run_count, report.tests, report.unclassified), (2, (), ()))

    def test_exact_pass_rate_and_nearest_rank_p95(self):
        durations = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0,
                     11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0]
        runs = [
            [_case("t", PASSED if index % 3 else FAILED, duration)]
            for index, duration in enumerate(durations)
        ]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.executed_runs, 20)
        self.assertEqual(test.passed_runs, 13)
        self.assertEqual(test.failed_runs, 7)
        self.assertEqual(test.pass_rate, 0.65)
        # nearest rank: ceil(0.95 * 20) = 19th smallest value
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_of_single_run_and_pass_rate_rounding(self):
        test = classify_runs([[_case("t", PASSED, 0.25)]]).tests[0]
        self.assertEqual(test.duration_p95, 0.25)
        runs = [[_case("t", PASSED)], [_case("t", PASSED)], [_case("t", FAILED)]]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, 0.6667)

    def test_ranking_by_flakiness_then_failures_then_identifier(self):
        runs = [
            [_case("calm_fail", FAILED), _case("flip_once", PASSED), _case("flip_many", PASSED), _case("b_flip", PASSED)],
            [_case("calm_fail", FAILED), _case("flip_once", FAILED), _case("flip_many", FAILED), _case("b_flip", FAILED)],
            [_case("calm_fail", FAILED), _case("flip_once", FAILED), _case("flip_many", PASSED), _case("b_flip", PASSED)],
            [_case("calm_fail", FAILED), _case("flip_once", FAILED), _case("flip_many", FAILED), _case("b_flip", PASSED)],
        ]
        order = [test.identifier for test in classify_runs(runs).tests]
        # flakiness: flip_many 3/3, b_flip 2/3, flip_once 1/3, calm_fail 0
        self.assertEqual(order, ["flip_many", "b_flip", "flip_once", "calm_fail"])

    def test_ties_broken_by_failure_count_then_identifier(self):
        runs = [
            [_case("b", PASSED), _case("a", PASSED)],
            [_case("b", FAILED), _case("a", FAILED)],
            [_case("b", PASSED), _case("a", PASSED)],
            [_case("b", FAILED), _case("a", PASSED)],
        ]
        order = [test.identifier for test in classify_runs(runs).tests]
        # both flip 3 times out of 3 -> same flakiness; b has more failures
        self.assertEqual(order, ["b", "a"])


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.runs = [
            [_case("pkg.a", PASSED, 0.5), _case("pkg.b|x", FAILED, 1.0)],
            [_case("pkg.a", FAILED, 0.75), _case("pkg.b|x", PASSED, 1.0), _case("pkg.s", SKIPPED)],
            [_case("pkg.a", PASSED, 0.5), _case("pkg.b|x", FAILED, 2.0), _case("pkg.s", SKIPPED)],
        ]
        self.report = classify_runs(self.runs)

    def test_json_is_sorted_deterministic_and_parses(self):
        first = render_json(self.report)
        self.assertEqual(first, render_json(classify_runs(self.runs)))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["unclassified"], ["pkg.s"])
        # both flaky with flakiness 1.0; pkg.b|x has more failures so ranks first
        self.assertEqual(
            [test["identifier"] for test in data["tests"]], ["pkg.b|x", "pkg.a"]
        )
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["tests"][0]["pass_rate"], 0.3333)
        self.assertEqual(first, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_ranked_and_escaped(self):
        text = render_markdown(self.report)
        self.assertIn("| Rank | Test | Classification | Pass rate | Flakiness | Failures | p95 (s) |", text)
        lines = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0], r"| 1 | pkg.b\|x | flaky | 0.3333 | 1.0000 | 2 | 2.000 |")
        self.assertEqual(lines[1], "| 2 | pkg.a | flaky | 0.6667 | 1.0000 | 1 | 0.750 |")
        self.assertIn("- pkg.s", text)

    def test_markdown_for_empty_report(self):
        text = render_markdown(classify_runs([]))
        self.assertIn("Runs analysed: 0", text)
        self.assertNotIn("| 1 |", text)

    def test_analyze_rejects_bare_string_and_non_string_items(self):
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_junit_runs([None])

    def test_analyze_propagates_entity_rejection(self):
        with self.assertRaises(ValueError):
            analyze_junit_runs(["<!DOCTYPE x><testsuites/>"])


if __name__ == "__main__":
    unittest.main()
