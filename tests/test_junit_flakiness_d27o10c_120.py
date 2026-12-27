import json
import unittest

from repo_ready.junit_flakiness_d27o10c_120 import (
    CLASSIFICATIONS,
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitInputError,
    analyze_junit_runs,
    parse_junit_run,
    report_to_json,
    report_to_markdown,
)

SUITE_OPEN = '<?xml version="1.0"?>\n<testsuites><testsuite name="unit">'
SUITE_CLOSE = "</testsuite></testsuites>"
DOCTYPE_BODY = '<!DOCTYPE r [<!ENTITY e "boom">]>\n<r>&e;</r>'
ENTITY_BODY = '<!DOCTYPE r [<!ENTITY e "boom">]><r>&e;</r>'


def case(name: str, status: str = "p", time: str = "1.0") -> str:
    """Render one testcase; status p=passed, f=failed, s=skipped."""
    inner = {"f": "<failure message='x'/>", "s": "<skipped/>"}.get(status, "")
    return f'<testcase classname="pkg" name="{name}" time="{time}">{inner}</testcase>'


def run(*cases: str) -> str:
    return SUITE_OPEN + "".join(cases) + SUITE_CLOSE


def by_name(report, identifier):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        cases = parse_junit_run(
            run(case("a", "p", "0.5"), case("b", "f", "2"), case("c", "s", "0"))
        )
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in cases],
            [("pkg.a", "passed", 0.5), ("pkg.b", "failed", 2.0), ("pkg.c", "skipped", 0.0)],
        )

    def test_error_child_counts_as_failed(self) -> None:
        xml = run('<testcase classname="pkg" name="e" time="1"><error/></testcase>')
        self.assertEqual(parse_junit_run(xml)[0].status, "failed")

    def test_namespaced_elements_are_found(self) -> None:
        xml = (
            '<ts xmlns="urn:x"><suite><testcase name="n" time="1"/></suite></ts>'
        )
        self.assertEqual([c.identifier for c in parse_junit_run(xml)], ["n"])

    def test_bad_time_is_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(JUnitInputError):
                    parse_junit_run(run(case("a", "p", value)))

    def test_malformed_xml_is_rejected_without_echoing_content(self) -> None:
        with self.assertRaises(JUnitInputError) as ctx:
            parse_junit_run("<testsuites><testcase name='secret-token'")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(42)  # type: ignore[arg-type]


class TestEntityRejection(unittest.TestCase):
    """The parser's own doctype() callback must refuse every DOCTYPE."""

    def test_utf8_bytes_doctype_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_BODY.encode("utf-8"))

    def test_utf8_bytes_doctype_without_xml_declaration_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(ENTITY_BODY.encode("utf-8"))

    def test_utf16_with_bom_doctype_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(ENTITY_BODY.encode("utf-16"))

    def test_utf16_without_bom_little_endian_doctype_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(ENTITY_BODY.encode("utf-16-le"))

    def test_utf16_without_bom_big_endian_doctype_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(ENTITY_BODY.encode("utf-16-be"))

    def test_utf16_doctype_with_declaration_refused(self) -> None:
        xml = '<?xml version="1.0" encoding="UTF-16"?>\n' + DOCTYPE_BODY
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(xml.encode("utf-16-le"))

    def test_text_doctype_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(DOCTYPE_BODY)

    def test_text_utf16_declaration_doctype_refused(self) -> None:
        xml = '<?xml version="1.0" encoding="UTF-16"?>\n' + DOCTYPE_BODY
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_doctype_after_comment_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run("<!-- c -->" + ENTITY_BODY)

    def test_doctype_with_external_id_refused(self) -> None:
        xml = '<!DOCTYPE r SYSTEM "http://example.invalid/x.dtd"><r/>'
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run(xml.encode("utf-8"))

    def test_doctype_run_is_refused_in_analysis(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            analyze_junit_runs([run(case("a")), ENTITY_BODY])

    def test_doctype_without_entities_still_refused(self) -> None:
        with self.assertRaisesRegex(JUnitInputError, "DOCTYPE"):
            parse_junit_run("<!DOCTYPE r><r/>")


class TestTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = analyze_junit_runs([run(case("a")), run(case("a")), run(case("a"))])
        test = by_name(report, "pkg.a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed), (3, 0))

    def test_stable_fail(self) -> None:
        report = analyze_junit_runs([run(case("a", "f")), run(case("a", "f"))])
        self.assertEqual(by_name(report, "pkg.a").classification, STABLE_FAIL)

    def test_pass_then_persistent_failure_is_newly_regressed(self) -> None:
        report = analyze_junit_runs(
            [run(case("a")), run(case("a")), run(case("a", "f")), run(case("a", "f"))]
        )
        self.assertEqual(by_name(report, "pkg.a").classification, NEWLY_REGRESSED)

    def test_single_passing_then_failing_run_is_newly_regressed(self) -> None:
        report = analyze_junit_runs([run(case("a")), run(case("a", "f"))])
        self.assertEqual(by_name(report, "pkg.a").classification, NEWLY_REGRESSED)

    def test_alternating_outcomes_are_flaky(self) -> None:
        report = analyze_junit_runs(
            [run(case("a")), run(case("a", "f")), run(case("a")), run(case("a", "f"))]
        )
        test = by_name(report, "pkg.a")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_rate, 1.0)

    def test_failure_then_recovery_is_flaky(self) -> None:
        report = analyze_junit_runs([run(case("a", "f")), run(case("a", "f")), run(case("a"))])
        self.assertEqual(by_name(report, "pkg.a").classification, FLAKY)

    def test_failure_before_pass_history_is_not_newly_regressed(self) -> None:
        # pass, fail, pass, fail: earlier failure means not a clean regression.
        report = analyze_junit_runs(
            [run(case("a")), run(case("a", "f")), run(case("a")), run(case("a", "f"))]
        )
        self.assertNotEqual(by_name(report, "pkg.a").classification, NEWLY_REGRESSED)

    def test_order_of_runs_matters(self) -> None:
        regressed = analyze_junit_runs([run(case("a")), run(case("a", "f"))])
        recovered = analyze_junit_runs([run(case("a", "f")), run(case("a"))])
        self.assertEqual(by_name(regressed, "pkg.a").classification, NEWLY_REGRESSED)
        self.assertEqual(by_name(recovered, "pkg.a").classification, FLAKY)

    def test_missing_run_is_not_counted_as_outcome(self) -> None:
        report = analyze_junit_runs([run(case("a")), run(case("b")), run(case("a"))])
        test = by_name(report, "pkg.a")
        self.assertEqual(test.runs_seen, 2)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_run_count_and_counts_include_all_labels(self) -> None:
        report = analyze_junit_runs([run(case("a"), case("b", "f"))])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 0, NEWLY_REGRESSED: 0},
        )


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_change_pass_rate(self) -> None:
        report = analyze_junit_runs(
            [run(case("a")), run(case("a", "s")), run(case("a", "f")), run(case("a", "s"))]
        )
        test = by_name(report, "pkg.a")
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 2))
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skipped_between_runs_does_not_break_transition(self) -> None:
        report = analyze_junit_runs([run(case("a", "f")), run(case("a", "s")), run(case("a"))])
        self.assertEqual(by_name(report, "pkg.a").classification, FLAKY)
        self.assertEqual(by_name(report, "pkg.a").flip_rate, 1.0)

    def test_skipped_only_test_is_not_classified(self) -> None:
        report = analyze_junit_runs([run(case("a", "s")), run(case("a", "s"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.a",))
        self.assertEqual(report.counts(), {label: 0 for label in CLASSIFICATIONS})

    def test_skipped_only_test_listed_in_json_and_markdown(self) -> None:
        report = analyze_junit_runs([run(case("a", "s"))])
        self.assertEqual(json.loads(report_to_json(report))["skipped_only"], ["pkg.a"])
        self.assertIn("- pkg.a", report_to_markdown(report))


class TestEmptySuites(unittest.TestCase):
    def test_empty_string_and_bytes_have_no_cases(self) -> None:
        self.assertEqual(parse_junit_run(""), [])
        self.assertEqual(parse_junit_run(b"  \n"), [])

    def test_suite_without_testcases(self) -> None:
        self.assertEqual(parse_junit_run(SUITE_OPEN + SUITE_CLOSE), [])

    def test_no_runs_gives_empty_report(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_runs_still_count_as_runs(self) -> None:
        report = analyze_junit_runs(["", SUITE_OPEN + SUITE_CLOSE, run(case("a"))])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(by_name(report, "pkg.a").runs_seen, 1)

    def test_runs_must_be_a_sequence_of_reports(self) -> None:
        with self.assertRaises(TypeError):
            analyze_junit_runs(run(case("a")))  # type: ignore[arg-type]


class TestMetrics(unittest.TestCase):
    def test_pass_rate_is_exact_fraction_of_executed(self) -> None:
        runs = [run(case("a"))] * 2 + [run(case("a", "f"))]
        self.assertEqual(by_name(analyze_junit_runs(runs), "pkg.a").pass_rate, 2 / 3)

    def test_duration_p95_is_nearest_rank(self) -> None:
        durations = [str(i) for i in range(1, 21)]  # 20 runs: rank ceil(19) = 19
        runs = [run(case("a", time=d)) for d in durations]
        self.assertEqual(by_name(analyze_junit_runs(runs), "pkg.a").duration_p95_s, 19.0)

    def test_duration_p95_single_run(self) -> None:
        report = analyze_junit_runs([run(case("a", time="4.5"))])
        self.assertEqual(by_name(report, "pkg.a").duration_p95_s, 4.5)

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self) -> None:
        report = analyze_junit_runs([run(case("a"), case("a", "f"))])
        test = by_name(report, "pkg.a")
        self.assertEqual((test.passed, test.failed), (0, 1))
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_ranking_flakiness_then_failures_then_name(self) -> None:
        runs = [
            run(case("calm"), case("flip"), case("bad", "f"), case("zeta", "f")),
            run(case("calm"), case("flip", "f"), case("bad", "f"), case("zeta", "f")),
            run(case("calm"), case("flip"), case("bad", "f"), case("zeta", "f")),
        ]
        names = [t.identifier for t in analyze_junit_runs(runs).tests]
        self.assertEqual(names, ["pkg.flip", "pkg.bad", "pkg.zeta", "pkg.calm"])


class TestDeterministicOutput(unittest.TestCase):
    RUNS = [
        run(case("b", "f"), case("a"), case("c")),
        run(case("b"), case("a", "f"), case("c")),
        run(case("b", "f"), case("a"), case("c")),
    ]

    def test_json_is_sorted_and_stable(self) -> None:
        first = report_to_json(analyze_junit_runs(self.RUNS))
        second = report_to_json(analyze_junit_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["classification_counts"]["flaky"], 2)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]], ["pkg.b", "pkg.a", "pkg.c"]
        )

    def test_json_contains_pass_rate_and_p95(self) -> None:
        data = json.loads(report_to_json(analyze_junit_runs(self.RUNS)))
        b = next(t for t in data["tests"] if t["identifier"] == "pkg.b")
        self.assertEqual(b["pass_rate"], 1 / 3)
        self.assertEqual(b["duration_p95_s"], 1.0)
        self.assertEqual(b["failure_count"], 2)

    def test_markdown_table_is_ranked_and_escapes_pipes(self) -> None:
        runs = [run(case("x|y", "f")), run(case("x|y"))]
        md = report_to_markdown(analyze_junit_runs(runs))
        self.assertIn("pkg.x\\|y", md)
        self.assertIn("| Rank | Test |", md)

    def test_markdown_ranks_rows_in_order(self) -> None:
        md = report_to_markdown(analyze_junit_runs(self.RUNS))
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertTrue(rows[0].startswith("| 1 | pkg.b"))
        self.assertTrue(rows[1].startswith("| 2 | pkg.a"))
        self.assertTrue(rows[2].startswith("| 3 | pkg.c"))


if __name__ == "__main__":
    unittest.main()
