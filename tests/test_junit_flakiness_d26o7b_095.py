import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_095 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def suite(*cases: str, name: str = "s") -> str:
    """Build a JUnit document. Each case is 'name:status[:time]'."""
    parts = []
    for case in cases:
        fields = case.split(":")
        test, status = fields[0], fields[1]
        time = fields[2] if len(fields) > 2 else "1.0"
        body = {
            "pass": "",
            "fail": '<failure message="boom">x</failure>',
            "error": '<error type="E"/>',
            "skip": "<skipped/>",
        }[status]
        parts.append(
            f'<testcase classname="pkg.{name}" name="{test}" time="{time}">{body}</testcase>'
        )
    return f'<testsuites><testsuite name="{name}">{"".join(parts)}</testsuite></testsuites>'


def run_of(*cases: str) -> str:
    return suite(*cases)


def by_id(report):
    return {t.identifier: t for t in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_testsuites_with_statuses_and_durations(self):
        cases = parse_junit_run(suite("a:pass:0.5", "b:fail:2", "c:error", "d:skip:0.1"))
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in cases],
            [
                ("pkg.s.a", "passed", 0.5),
                ("pkg.s.b", "failed", 2.0),
                ("pkg.s.c", "failed", 1.0),
                ("pkg.s.d", "skipped", 0.1),
            ],
        )

    def test_rejects_doctype_before_parsing(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(xml)
        self.assertIn("DOCTYPE", str(ctx.exception))

    def test_rejects_internal_entity_bomb(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(xml)
        self.assertIn("ENTITY", str(ctx.exception))
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_external_entity_reference(self):
        xml = (
            '<!DOCTYPE t [<!ENTITY ext SYSTEM "file:///etc/passwd">]>'
            "<testsuites><testsuite><testcase name=\"&ext;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run(xml)

    def test_rejects_doctype_after_comment_and_in_any_run(self):
        xml = "<!-- c --><!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            analyze_runs([run_of("a:pass"), xml])

    def test_comments_and_cdata_are_not_declarations(self):
        xml = "<testsuites><!-- note --><testsuite><testcase name=\"a\"><system-out><![CDATA[ok]]></system-out></testcase></testsuite></testsuites>"
        self.assertEqual([c.identifier for c in parse_junit_run(xml)], ["a"])

    def test_malformed_xml_and_bad_time_are_rejected_without_echo(self):
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuites><testsuite>")
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run('<testsuites><testsuite><testcase name="secret-name" time="nan"/></testsuite></testsuites>')
        self.assertNotIn("secret-name", str(ctx.exception))
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuites><testsuite><testcase name="a" time="-1"/></testsuite></testsuites>')

    def test_type_errors(self):
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")


class TransitionTests(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:pass"), run_of("a:pass")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.flakiness, Fraction(0))

    def test_stable_fail(self):
        report = analyze_runs([run_of("a:fail"), run_of("a:error")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.failure_count, 2)
        self.assertEqual(t.pass_rate, Fraction(0))

    def test_newly_regressed_pass_then_fail(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:pass"), run_of("a:fail")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.transitions, 1)
        self.assertEqual(t.flakiness, Fraction(1, 2))

    def test_persistent_regression_after_passes_is_newly_regressed(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:pass"), run_of("a:fail"), run_of("a:fail")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.flakiness, Fraction(1, 3))

    def test_alternating_is_flaky(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:fail"), run_of("a:pass"), run_of("a:fail")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.transitions, 3)
        self.assertEqual(t.flakiness, Fraction(1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))

    def test_fail_then_recover_is_flaky_not_regressed(self):
        report = analyze_runs([run_of("a:fail"), run_of("a:pass")])
        self.assertEqual(by_id(report)["pkg.s.a"].classification, FLAKY)

    def test_fail_pass_fail_is_flaky_not_newly_regressed(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:fail"), run_of("a:pass"), run_of("a:fail")])
        self.assertEqual(by_id(report)["pkg.s.a"].classification, FLAKY)

    def test_single_run_is_stable(self):
        report = analyze_runs([run_of("a:pass", "b:fail")])
        self.assertEqual(by_id(report)["pkg.s.a"].classification, STABLE_PASS)
        self.assertEqual(by_id(report)["pkg.s.b"].classification, STABLE_FAIL)

    def test_test_absent_from_some_runs_uses_executed_runs_only(self):
        report = analyze_runs([run_of("a:pass"), run_of("b:pass"), run_of("a:fail")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.runs_executed, 2)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_exact_pass_rate_and_p95(self):
        runs = [run_of(f"a:{s}:{d}") for s, d in [("pass", "1"), ("fail", "2"), ("pass", "3"), ("pass", "4")]]
        t = by_id(analyze_runs(runs))["pkg.s.a"]
        self.assertEqual(t.pass_rate, Fraction(3, 4))
        # durations 1,2,3,4 -> rank 0.95*3 = 2.85 -> 3 + 0.85*1
        self.assertAlmostEqual(t.duration_p95_s, 3.85)

    def test_single_duration_p95_and_empty_run_list(self):
        t = by_id(analyze_runs([run_of("a:pass:0.25")]))["pkg.s.a"]
        self.assertEqual(t.duration_p95_s, 0.25)
        report = analyze_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 0)


class SkippedAndEmptyTests(unittest.TestCase):
    def test_skipped_runs_excluded_from_rate_and_classification(self):
        report = analyze_runs([run_of("a:pass:1"), run_of("a:skip:0"), run_of("a:pass:3")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual(t.runs_executed, 2)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertAlmostEqual(t.duration_p95_s, 3.0 * 0.95 + 1.0 * 0.05)

    def test_skipped_only_test_is_not_classified(self):
        report = analyze_runs([run_of("a:skip", "b:pass"), run_of("a:skip", "b:pass")])
        self.assertEqual(report.skipped_only, ("pkg.s.a",))
        self.assertEqual(list(by_id(report)), ["pkg.s.b"])

    def test_skipped_runs_do_not_create_transitions(self):
        report = analyze_runs([run_of("a:pass"), run_of("a:skip"), run_of("a:pass")])
        self.assertEqual(by_id(report)["pkg.s.a"].transitions, 0)

    def test_empty_suites_contribute_nothing(self):
        report = analyze_runs(["<testsuites/>", "", "  \n", '<testsuites><testsuite name="x"/></testsuites>'])
        self.assertEqual(report.run_count, 4)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_empty_suite_between_runs_keeps_neighbours_adjacent(self):
        report = analyze_runs([run_of("a:pass"), "<testsuites/>", run_of("a:fail")])
        self.assertEqual(by_id(report)["pkg.s.a"].classification, NEWLY_REGRESSED)

    def test_duplicate_identifier_within_one_run(self):
        report = analyze_runs([run_of("a:pass", "a:fail")])
        t = by_id(report)["pkg.s.a"]
        self.assertEqual((t.passed, t.failed), (0, 1))


class RankingAndOutputTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            run_of("steady:pass", "flip:pass", "bad:fail", "reg:pass", "zz:fail"),
            run_of("steady:pass", "flip:fail", "bad:fail", "reg:pass", "zz:fail"),
            run_of("steady:pass", "flip:pass", "bad:fail", "reg:fail", "zz:fail"),
            run_of("steady:pass", "flip:fail", "bad:fail", "reg:fail", "zz:fail"),
        ]

    def test_ranking_by_flakiness_then_failures_then_name(self):
        order = [t.identifier for t in analyze_runs(self.runs).tests]
        self.assertEqual(order[0], "pkg.s.flip")
        self.assertEqual(order[1], "pkg.s.reg")
        self.assertEqual(order[2:], ["pkg.s.bad", "pkg.s.zz", "pkg.s.steady"])

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["flakiness"], "1/1")
        self.assertEqual(data["tests"][1]["classification"], "newly_regressed")

    def test_markdown_table_ranked_and_escaped(self):
        report = analyze_runs([run_of("a|b:pass"), run_of("a|b:fail")])
        md = to_markdown(report)
        self.assertIn("| Rank | Test |", md)
        self.assertIn("| 1 | pkg.s.a\\|b | newly_regressed |", md)
        self.assertEqual(md, to_markdown(analyze_runs([run_of("a|b:pass"), run_of("a|b:fail")])))

    def test_markdown_lists_skipped_only(self):
        md = to_markdown(analyze_runs([run_of("a:skip")]))
        self.assertIn("- pkg.s.a", md)


if __name__ == "__main__":
    unittest.main()
