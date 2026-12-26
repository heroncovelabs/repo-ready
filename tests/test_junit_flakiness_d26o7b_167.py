import json
import unittest

from repo_ready.junit_flakiness_d26o7b_167 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitRejectedError,
    analyze_runs,
    parse_junit_run,
    percentile_nearest_rank,
    to_json,
    to_markdown,
)


def run_xml(*cases: str, suite_tag: str = "testsuite") -> str:
    """Build a JUnit document. Each case is ``name:status[:time]``."""
    parts = []
    for spec in cases:
        bits = spec.split(":")
        name, status = bits[0], bits[1]
        time = bits[2] if len(bits) > 2 else "0.1"
        attrs = f'classname="pkg.mod" name="{name}" time="{time}"'
        if status == "pass":
            parts.append(f"<testcase {attrs}/>")
        elif status == "fail":
            parts.append(f"<testcase {attrs}><failure message=\"x\"/></testcase>")
        elif status == "error":
            parts.append(f"<testcase {attrs}><error message=\"x\"/></testcase>")
        elif status == "skip":
            parts.append(f"<testcase {attrs}><skipped/></testcase>")
        else:
            raise AssertionError(status)
    body = "".join(parts)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<testsuites><{suite_tag} name="s">{body}</{suite_tag}></testsuites>\n'
    )


def only(report, name):
    matches = [t for t in report.tests if t.identifier == f"pkg.mod.{name}"]
    assert len(matches) == 1, name
    return matches[0]


class TestParseJUnitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_run(
            run_xml("a:pass:0.5", "b:fail:1.5", "c:error:2", "d:skip:3")
        )
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("pkg.mod.a", "passed", 0.5),
                ("pkg.mod.b", "failed", 1.5),
                ("pkg.mod.c", "failed", 2.0),
                ("pkg.mod.d", "skipped", 3.0),
            ],
        )

    def test_counts_testcases_at_any_depth_and_ignores_namespaces(self):
        xml = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testcase classname="c" name="n"/>'
            "</ns:testsuite></ns:testsuites>"
        )
        cases = parse_junit_run(xml)
        self.assertEqual([c.identifier for c in cases], ["c.n"])

    def test_blank_input_yields_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_non_string_input_is_rejected(self):
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")

    def test_malformed_xml_is_rejected_without_echoing_content(self):
        with self.assertRaises(JUnitRejectedError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_duplicate_test_in_one_run_fails_if_any_instance_fails(self):
        cases = parse_junit_run(run_xml("a:pass", "a:fail"))
        self.assertEqual([(c.identifier, c.status) for c in cases],
                         [("pkg.mod.a", "failed")])


class TestEntityRejection(unittest.TestCase):
    def test_internal_entity_billion_laughs_is_rejected(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lol [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testsuite><testcase classname='c' name='&lol2;'/>"
            "</testsuite></testsuites>"
        )
        with self.assertRaises(JUnitRejectedError):
            parse_junit_run(xml)

    def test_external_system_entity_is_rejected(self):
        xml = (
            '<!DOCTYPE r [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testcase name='&xxe;'/></testsuites>"
        )
        with self.assertRaises(JUnitRejectedError):
            parse_junit_run(xml)

    def test_doctype_after_comment_is_rejected(self):
        xml = "<!-- hi --><!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(JUnitRejectedError):
            parse_junit_run(xml)

    def test_entity_declaration_without_doctype_is_rejected(self):
        xml = '<testsuites><!ENTITY x "y"><testcase name="a"/></testsuites>'
        with self.assertRaises(JUnitRejectedError):
            parse_junit_run(xml)

    def test_rejection_aborts_whole_analysis(self):
        bad = "<!DOCTYPE x [<!ENTITY e 'e'>]><testsuites/>"
        with self.assertRaises(JUnitRejectedError):
            analyze_runs([run_xml("a:pass"), bad])


class TestMultiRunTransitions(unittest.TestCase):
    def test_always_passing_is_stable_pass(self):
        report = analyze_runs([run_xml("a:pass"), run_xml("a:pass")])
        t = only(report, "a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flips, 0)

    def test_always_failing_is_stable_fail(self):
        report = analyze_runs([run_xml("a:fail"), run_xml("a:error")])
        self.assertEqual(only(report, "a").classification, STABLE_FAIL)
        self.assertEqual(only(report, "a").pass_rate, 0.0)

    def test_pass_fail_pass_is_flaky(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:fail"), run_xml("a:pass")]
        )
        t = only(report, "a")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flips, 2)
        self.assertEqual(t.flakiness, 1.0)

    def test_fail_then_recover_is_flaky_not_regression(self):
        report = analyze_runs([run_xml("a:fail"), run_xml("a:pass")])
        self.assertEqual(only(report, "a").classification, FLAKY)

    def test_pass_then_fail_is_newly_regressed(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:pass"), run_xml("a:fail")]
        )
        t = only(report, "a")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, 2 / 3)

    def test_single_failing_run_is_not_newly_regressed(self):
        report = analyze_runs([run_xml("a:fail")])
        self.assertEqual(only(report, "a").classification, STABLE_FAIL)

    def test_regression_that_persists_is_newly_regressed(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:fail"), run_xml("a:fail")]
        )
        self.assertEqual(only(report, "a").classification, NEWLY_REGRESSED)

    def test_regression_after_flaky_history_is_flaky(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:fail"), run_xml("a:pass"),
             run_xml("a:fail")]
        )
        self.assertEqual(only(report, "a").classification, FLAKY)

    def test_tests_missing_from_some_runs_use_only_executed_runs(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("b:pass"), run_xml("a:fail")]
        )
        t = only(report, "a")
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_run_count_and_exact_pass_rate_and_p95(self):
        runs = [
            run_xml("a:pass:1"),
            run_xml("a:pass:2"),
            run_xml("a:fail:3"),
            run_xml("a:pass:4"),
        ]
        report = analyze_runs(runs)
        self.assertEqual(report.run_count, 4)
        t = only(report, "a")
        self.assertEqual((t.passed, t.failed, t.executed), (3, 1, 4))
        self.assertEqual(t.pass_rate, 0.75)
        self.assertEqual(t.duration_p95, 4.0)

    def test_counts_cover_all_classes(self):
        report = analyze_runs(
            [
                run_xml("p:pass", "f:fail", "x:pass", "r:pass", "y:pass"),
                run_xml("p:pass", "f:fail", "x:fail", "r:fail", "y:pass"),
                run_xml("p:pass", "f:fail", "x:pass", "r:fail", "y:pass"),
            ]
        )
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 2, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_toward_pass_rate(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:skip"), run_xml("a:pass")]
        )
        t = only(report, "a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.pass_rate, 1.0)

    def test_skipped_between_pass_and_fail_does_not_create_flip(self):
        report = analyze_runs(
            [run_xml("a:pass"), run_xml("a:skip"), run_xml("a:fail")]
        )
        t = only(report, "a")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.flips, 1)

    def test_only_skipped_test_is_not_classified(self):
        report = analyze_runs([run_xml("a:skip"), run_xml("a:skip")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ("pkg.mod.a",))
        self.assertEqual(report.counts()[STABLE_PASS], 0)

    def test_skipped_duration_is_ignored_for_p95(self):
        report = analyze_runs(
            [run_xml("a:pass:1"), run_xml("a:skip:100")]
        )
        self.assertEqual(only(report, "a").duration_p95, 1.0)


class TestEmptySuites(unittest.TestCase):
    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())

    def test_empty_testsuites_document_has_no_tests(self):
        report = analyze_runs(["<testsuites/>", "<testsuites></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0,
                                           FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_empty_suite_run_between_real_runs_is_ignored(self):
        report = analyze_runs(
            [run_xml("a:pass"), "<testsuites/>", run_xml("a:fail")]
        )
        t = only(report, "a")
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_empty_document_renders_without_rows(self):
        report = analyze_runs(["<testsuites/>"])
        self.assertEqual(json.loads(to_json(report))["tests"], [])
        self.assertEqual(to_markdown(report).count("\n"), 2)


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self):
        self.assertEqual(percentile_nearest_rank([1, 2, 3, 4, 5], 95), 5)
        self.assertEqual(percentile_nearest_rank([1, 2, 3, 4], 50), 2)
        self.assertIsNone(percentile_nearest_rank([], 95))


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            run_xml("a:pass", "b:fail", "c:pass", "d:pass:9"),
            run_xml("a:fail", "b:fail", "c:pass", "d:pass:2"),
            run_xml("a:pass", "b:fail", "c:pass", "d:fail:5"),
        ]

    def test_ranking_is_flakiness_then_failures_then_name(self):
        report = analyze_runs(self.runs)
        ids = [t.identifier for t in report.tests]
        self.assertEqual(
            ids, ["pkg.mod.a", "pkg.mod.d", "pkg.mod.b", "pkg.mod.c"]
        )

    def test_json_is_sorted_and_stable(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data.keys()),
                         sorted(data.keys()))
        self.assertEqual(data["tests"][0]["identifier"], "pkg.mod.a")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.666667)
        self.assertEqual(data["tests"][0]["duration_p95"], 0.1)

    def test_markdown_rows_follow_ranking(self):
        md = to_markdown(analyze_runs(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "`" in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("`pkg.mod.a`", rows[0])
        self.assertIn("`pkg.mod.d`", rows[1])
        self.assertIn("`pkg.mod.b`", rows[2])
        self.assertIn("`pkg.mod.c`", rows[3])
        self.assertIn("| 1 | `pkg.mod.a` | flaky |", md)

    def test_markdown_lists_not_executed_tests(self):
        md = to_markdown(analyze_runs([run_xml("z:skip")]))
        self.assertIn("Not executed", md)
        self.assertIn("`pkg.mod.z`", md)


if __name__ == "__main__":
    unittest.main()
