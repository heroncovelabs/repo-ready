import json
import unittest

from repo_ready.junit_flakiness_d26o7b_055 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    build_report,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"><failure message="x"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}"><skipped/></testcase>'


def run(rid: str, *cases: str) -> tuple[str, str]:
    return (rid, suite(*cases))


def by_id(report, identifier):
    return next(t for t in report.tests if t.identifier == identifier)


class TestParseJunit(unittest.TestCase):
    def test_parses_outcomes_and_durations_in_order(self) -> None:
        cases = parse_junit_xml(suite(ok("a", "0.5"), bad("b", "2"), skip("c")))
        self.assertEqual([c.identifier for c in cases], ["m.a", "m.b", "m.c"])
        self.assertEqual([c.status for c in cases], ["passed", "failed", "skipped"])
        self.assertEqual([c.duration for c in cases], [0.5, 2.0, None])

    def test_error_child_counts_as_failure(self) -> None:
        xml = suite('<testcase classname="m" name="e"><error type="E"/></testcase>')
        self.assertEqual(parse_junit_xml(xml)[0].status, "failed")

    def test_namespaced_report_is_read(self) -> None:
        xml = '<r xmlns="urn:x"><testcase name="n" classname="c"/></r>'
        self.assertEqual(parse_junit_xml(xml)[0].identifier, "c.n")

    def test_rejects_doctype(self) -> None:
        xml = '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaisesRegex(ValueError, "rejected"):
            parse_junit_xml(xml)

    def test_rejects_doctype_after_comment_and_declaration(self) -> None:
        xml = '<?xml version="1.0"?><!-- c --><!DOCTYPE t SYSTEM "file:///etc/passwd"><t/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_without_doctype(self) -> None:
        xml = '<testsuites><!ENTITY boom "x"><testcase name="a"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_expansion_payload(self) -> None:
        # Billion-laughs style payload: must fail closed, never expand.
        xml = (
            '<!DOCTYPE l [<!ENTITY a "aaaaaaaaaa"><!ENTITY b "&a;&a;&a;">]>'
            "<testsuites>&b;</testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("aaaa", str(ctx.exception))

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_bad_time_attribute(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml(suite('<testcase name="a" time="soon"/>'))
        with self.assertRaises(ValueError):
            parse_junit_xml(suite('<testcase name="a" time="-1"/>'))

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<x/>")  # type: ignore[arg-type]


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text_has_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_empty_suite_has_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'), ())

    def test_no_runs_gives_empty_report(self) -> None:
        report = build_report([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ())
        self.assertEqual(report.counts["flaky"], 0)

    def test_run_with_empty_suite_contributes_nothing(self) -> None:
        report = build_report([run("r1", ok("a")), ("r2", suite())])
        t = by_id(report, "m.a")
        self.assertEqual(t.executed_runs, 1)
        self.assertEqual(report.run_ids, ("r1", "r2"))

    def test_bad_run_pair_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            build_report([("only-one",)])  # type: ignore[list-item]


class TestClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = build_report([run("1", ok("a")), run("2", ok("a")), run("3", ok("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.transitions, 0)
        self.assertEqual(t.flakiness, 0.0)

    def test_stable_fail(self) -> None:
        report = build_report([run("1", bad("a")), run("2", bad("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, 0.0)
        self.assertEqual(t.failed_runs, 2)

    def test_newly_regressed_pass_then_persistent_fail(self) -> None:
        report = build_report([run("1", ok("a")), run("2", ok("a")), run("3", bad("a")), run("4", bad("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.outcomes, ("passed", "passed", "failed", "failed"))
        self.assertEqual(t.transitions, 1)

    def test_single_failing_latest_run_after_passes_is_newly_regressed(self) -> None:
        report = build_report([run("1", ok("a")), run("2", bad("a"))])
        self.assertEqual(by_id(report, "m.a").classification, NEWLY_REGRESSED)

    def test_flaky_alternating(self) -> None:
        report = build_report([run("1", ok("a")), run("2", bad("a")), run("3", ok("a")), run("4", bad("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.transitions, 3)
        self.assertAlmostEqual(t.flakiness, 1.0)
        self.assertEqual(t.pass_rate, 0.5)

    def test_flaky_when_fail_recovers_to_pass(self) -> None:
        # Failing then passing is not a regression that persists: flaky.
        report = build_report([run("1", bad("a")), run("2", ok("a"))])
        self.assertEqual(by_id(report, "m.a").classification, FLAKY)

    def test_flaky_when_regression_is_followed_by_recovery(self) -> None:
        report = build_report([run("1", ok("a")), run("2", bad("a")), run("3", ok("a"))])
        self.assertEqual(by_id(report, "m.a").classification, FLAKY)

    def test_flaky_when_failing_streak_precedes_passes(self) -> None:
        report = build_report([run("1", bad("a")), run("2", bad("a")), run("3", ok("a"))])
        self.assertEqual(by_id(report, "m.a").classification, FLAKY)

    def test_counts_per_classification(self) -> None:
        report = build_report(
            [
                run("1", ok("p"), bad("f"), ok("r"), ok("x")),
                run("2", ok("p"), bad("f"), bad("r"), bad("x")),
                run("3", ok("p"), bad("f"), bad("r"), ok("x")),
            ]
        )
        self.assertEqual(by_id(report, "m.p").classification, STABLE_PASS)
        self.assertEqual(by_id(report, "m.f").classification, STABLE_FAIL)
        self.assertEqual(by_id(report, "m.r").classification, NEWLY_REGRESSED)
        self.assertEqual(by_id(report, "m.x").classification, FLAKY)
        self.assertEqual(report.counts, {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1})


class TestSkipped(unittest.TestCase):
    def test_skipped_run_is_not_an_outcome(self) -> None:
        report = build_report([run("1", ok("a")), run("2", skip("a")), run("3", ok("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed_runs, 2)
        self.assertEqual(t.skipped_runs, 1)
        self.assertEqual(t.pass_rate, 1.0)

    def test_skip_does_not_hide_later_failure(self) -> None:
        report = build_report([run("1", skip("a")), run("2", bad("a"))])
        t = by_id(report, "m.a")
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.skipped_runs, 1)

    def test_skipped_only_test_is_not_classified(self) -> None:
        report = build_report([run("1", skip("a"), ok("b")), run("2", skip("a"), ok("b"))])
        self.assertEqual(report.skipped_only, ("m.a",))
        self.assertEqual([t.identifier for t in report.tests], ["m.b"])

    def test_skipped_durations_are_excluded_from_p95(self) -> None:
        report = build_report([run("1", ok("a", "9")), run("2", skip("a"))])
        self.assertEqual(by_id(report, "m.a").duration_p95, 9.0)


class TestDurationAndRates(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        cases = [ok("a", str(v)) for v in range(1, 21)]
        report = build_report([run("1", *cases)])
        # ceil(0.95 * 20) = 19 -> 19th smallest value.
        self.assertEqual(by_id(report, "m.a").duration_p95, 19.0)

    def test_p95_spans_all_runs(self) -> None:
        report = build_report([run("1", ok("a", "1")), run("2", ok("a", "5"))])
        self.assertEqual(by_id(report, "m.a").duration_p95, 5.0)

    def test_p95_none_without_durations(self) -> None:
        report = build_report([run("1", '<testsuite><testcase name="a"/></testsuite>')])
        self.assertIsNone(by_id(report, "a").duration_p95)

    def test_exact_pass_rate_fraction(self) -> None:
        report = build_report([run("1", ok("a")), run("2", bad("a")), run("3", ok("a"))])
        self.assertEqual(by_id(report, "m.a").pass_rate, 2 / 3)

    def test_duplicate_case_in_one_run_fails_if_any_fails(self) -> None:
        report = build_report([run("1", ok("a"), bad("a"))])
        self.assertEqual(by_id(report, "m.a").outcomes, ("failed",))


RUNS = [
    run("1", ok("steady"), bad("broken"), ok("wobble"), ok("regress")),
    run("2", ok("steady"), bad("broken"), bad("wobble"), bad("regress")),
    run("3", ok("steady"), bad("broken"), ok("wobble"), bad("regress")),
]


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = build_report(RUNS)

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(self.report)
        self.assertEqual(first, to_json(build_report(RUNS)))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_ids"], ["1", "2", "3"])
        self.assertEqual(data["counts"][FLAKY], 1)

    def test_json_ranks_flakiest_then_most_failures(self) -> None:
        names = [t["identifier"] for t in json.loads(to_json(self.report))["tests"]]
        # wobble alternates every run (flakiness 1.0, 1 failure) and regress
        # has flakiness 0.5; the always-failing test sorts before the others
        # only on failure count, and the always-passing test ranks last.
        self.assertEqual(names[0], "m.wobble")
        self.assertEqual(names[-1], "m.steady")

    def test_json_contains_exact_fields(self) -> None:
        test = json.loads(to_json(self.report))["tests"][0]
        self.assertEqual(
            sorted(test),
            sorted([
                "identifier", "classification", "outcomes", "executed_runs", "passed_runs",
                "failed_runs", "skipped_runs", "pass_rate", "transitions", "flakiness",
                "duration_p95",
            ]),
        )

    def test_markdown_has_classification_and_ranked_tables(self) -> None:
        md = to_markdown(self.report)
        self.assertIn("| flaky | 1 |", md)
        self.assertIn("| newly_regressed | 1 |", md)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "m." in line]
        self.assertTrue(rows[0].split("|")[2].strip() == "m.wobble")
        self.assertEqual(md, to_markdown(self.report))

    def test_markdown_lists_skipped_only_tests(self) -> None:
        report = build_report([run("1", skip("z"), ok("a"))])
        self.assertIn("- m.z", to_markdown(report))
