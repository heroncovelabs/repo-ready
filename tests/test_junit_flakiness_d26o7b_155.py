import json
import unittest

from repo_ready.junit_flakiness_d26o7b_155 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRecord,
    build_report,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"><failure message="x"/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.t" name="{name}"><skipped/></testcase>'


def _rec(identifier: str, status: str, duration: float = 0.1) -> CaseRecord:
    return CaseRecord(identifier=identifier, status=status, duration=duration)


def _runs_for(name: str, outcomes: str) -> list[list[CaseRecord]]:
    """outcomes: string of 'p' (passed), 'f' (failed), 's' (skipped) per run."""
    mapping = {"p": "passed", "f": "failed", "s": "skipped"}
    return [[_rec(name, mapping[c])] for c in outcomes]


def _classification(outcomes: str) -> str:
    report = classify_runs(_runs_for("t", outcomes))
    assert len(report.tests) == 1, report
    return report.tests[0].classification


class ParseJUnitRunTests(unittest.TestCase):
    def test_statuses_and_identifiers(self) -> None:
        records = parse_junit_run(
            '<testsuites><testsuite name="s">'
            + _ok("a") + _fail("b") + _skip("c")
            + '<testcase name="d"><error/></testcase>'
            + "</testsuite></testsuites>"
        )
        self.assertEqual(
            [(r.identifier, r.status) for r in records],
            [("pkg.t.a", "passed"), ("pkg.t.b", "failed"), ("pkg.t.c", "skipped"), ("d", "failed")],
        )

    def test_durations_parsed_and_missing_time_defaults_to_zero(self) -> None:
        records = parse_junit_run(_suite(_ok("a", "1.5"), '<testcase name="b"/>'))
        self.assertEqual([r.duration for r in records], [1.5, 0.0])

    def test_rejects_doctype(self) -> None:
        payload = '<?xml version="1.0"?><!DOCTYPE testsuites [<!ELEMENT testsuites ANY>]>' + _suite(_ok("a"))
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_rejects_entity_declaration_in_internal_subset(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n<!DOCTYPE testsuites [\n'
            '  <!ENTITY xxe "expanded">\n]>\n<testsuites><testsuite>'
            '<testcase name="&xxe;"/></testsuite></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(payload)
        self.assertNotIn("expanded", str(ctx.exception))

    def test_rejects_entity_declaration_without_doctype_and_after_comment(self) -> None:
        payload = '<!-- lead --><!ENTITY x "y"><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_rejects_doctype_hidden_after_bom_and_lowercase(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("\N{ZERO WIDTH NO-BREAK SPACE}<!doctype testsuites>" + _suite())

    def test_rejects_non_junit_root_and_malformed_xml(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<report/>")
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuites><testsuite>")

    def test_rejects_non_finite_or_negative_time(self) -> None:
        for bad in ("nan", "inf", "-1", "soon"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_run(_suite(_ok("a", bad)))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class EmptySuiteTests(unittest.TestCase):
    def test_empty_and_whitespace_input_yield_no_records(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_suite_without_testcases_yields_no_records(self) -> None:
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="x" tests="0"/></testsuites>'), ())

    def test_no_runs_produces_empty_report(self) -> None:
        report = build_report([])
        self.assertEqual(report["run_count"], 0)
        self.assertEqual(report["tests"], [])
        self.assertEqual(report["skipped_only"], [])

    def test_runs_with_only_empty_suites(self) -> None:
        report = classify_runs([(), ()])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class TransitionClassificationTests(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(_classification("ppp"), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(_classification("fff"), STABLE_FAIL)

    def test_single_run_is_stable(self) -> None:
        self.assertEqual(_classification("p"), STABLE_PASS)
        self.assertEqual(_classification("f"), STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(_classification("ppfff"), NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        self.assertEqual(_classification("ffp"), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(_classification("pfpf"), FLAKY)

    def test_fail_then_recover_then_fail_is_flaky(self) -> None:
        self.assertEqual(_classification("pfpff"), FLAKY)

    def test_skipped_runs_do_not_break_transitions(self) -> None:
        # pass, skip, fail: the skip is ignored, so this is a single pass->fail transition.
        self.assertEqual(_classification("psf"), NEWLY_REGRESSED)

    def test_skipped_run_between_identical_outcomes_stays_stable(self) -> None:
        self.assertEqual(_classification("psp"), STABLE_PASS)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        report = classify_runs(_runs_for("t", "pfpf"))
        test = report.tests[0]
        self.assertEqual((test.passed, test.failed, test.executed), (2, 2, 4))
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flakiness, 1.0)  # 3 transitions over 3 gaps

    def test_duration_p95_is_nearest_rank_over_executed_runs(self) -> None:
        durations = [0.1 * i for i in range(1, 21)]  # 0.1 .. 2.0
        runs = [[_rec("t", "passed", d)] for d in durations]
        test = classify_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, durations[18])  # ceil(0.95*20)=19th value

    def test_duration_p95_ignores_skipped_runs(self) -> None:
        runs = [[_rec("t", "passed", 9.0)], [_rec("t", "skipped", 100.0)]]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 9.0)

    def test_duplicate_identifier_in_one_run_fails_if_any_occurrence_failed(self) -> None:
        runs = [[_rec("t", "passed"), _rec("t", "failed")], [_rec("t", "passed")]]
        test = classify_runs(runs).tests[0]
        self.assertEqual((test.executed, test.failed), (2, 1))
        self.assertEqual(test.classification, FLAKY)


class SkippedTestTests(unittest.TestCase):
    def test_skipped_only_test_is_listed_separately_not_classified(self) -> None:
        report = classify_runs([[_rec("a", "skipped")], [_rec("a", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("a",))

    def test_skip_counted_but_excluded_from_pass_rate(self) -> None:
        report = classify_runs([[_rec("t", "passed")], [_rec("t", "skipped")], [_rec("t", "passed")]])
        test = report.tests[0]
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_in_xml_is_not_failure(self) -> None:
        runs = [parse_junit_run(_suite(_skip("x"), _ok("y")))]
        report = classify_runs(runs)
        self.assertEqual(report.skipped_only, ("pkg.t.x",))
        self.assertEqual([t.identifier for t in report.tests], ["pkg.t.y"])


class RankingAndRenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            [_rec("stable", "passed"), _rec("bad", "failed"), _rec("flip", "passed"), _rec("reg", "passed"), _rec("zz", "failed")],
            [_rec("stable", "passed"), _rec("bad", "failed"), _rec("flip", "failed"), _rec("reg", "failed"), _rec("zz", "failed")],
            [_rec("stable", "passed"), _rec("bad", "failed"), _rec("flip", "passed"), _rec("reg", "failed"), _rec("zz", "failed")],
        ]

    def test_ranked_by_flakiness_then_failures(self) -> None:
        order = [t.identifier for t in classify_runs(self.runs).tests]
        self.assertEqual(order, ["flip", "reg", "bad", "zz", "stable"])

    def test_counts_per_classification(self) -> None:
        report = build_report(self.runs)
        self.assertEqual(
            report["counts"],
            {STABLE_PASS: 1, STABLE_FAIL: 2, FLAKY: 1, NEWLY_REGRESSED: 1},
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = render_json(build_report(self.runs))
        second = render_json(build_report(list(self.runs)))
        self.assertEqual(first, second)
        parsed = json.loads(first)
        self.assertEqual(list(parsed), sorted(parsed))
        self.assertEqual(parsed["tests"][0]["identifier"], "flip")

    def test_markdown_table_ranked_and_escaped(self) -> None:
        runs = [[_rec("a|b", "passed")], [_rec("a|b", "failed")]]
        md = render_markdown(build_report(runs))
        self.assertIn("| 1 | a\\|b | newly_regressed | 0.5000 | 1/2 | 1 | 0 | 1.0000 | 0.100 |", md)
        self.assertIn("| Rank |", md)

    def test_markdown_rows_follow_rank_order(self) -> None:
        md = render_markdown(build_report(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual([row.split("|")[1].strip() for row in rows], ["1", "2", "3", "4", "5"])
        self.assertIn("| flip |", rows[0])


if __name__ == "__main__":
    unittest.main()
