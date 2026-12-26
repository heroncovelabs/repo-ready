import json
import textwrap
import unittest

from repo_ready.junit_flakiness_d26o7a_119 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    FlakinessReport,
    JUnitRun,
    TestResult,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def xml(*cases: str, suite: str = "unit") -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="{suite}">\n{body}\n</testsuite></testsuites>'


def ok(name: str, time: str = "0.1", cls: str = "pkg.test_a") -> str:
    return f'<testcase classname="{cls}" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "0.1", cls: str = "pkg.test_a") -> str:
    return f'<testcase classname="{cls}" name="{name}" time="{time}"><failure message="x">trace</failure></testcase>'


def skip(name: str, cls: str = "pkg.test_a") -> str:
    return f'<testcase classname="{cls}" name="{name}"><skipped/></testcase>'


def run(run_id: str, *cases: str) -> JUnitRun:
    return parse_junit_run(run_id, xml(*cases))


def by_id(report: FlakinessReport) -> dict[str, object]:
    return {test.identifier: test for test in report.tests}


class TestParseJUnit(unittest.TestCase):
    def test_parses_testsuites_outcomes_and_durations(self) -> None:
        parsed = parse_junit_run(
            "r1",
            xml(ok("test_a", "0.5"), bad("test_b", "1.25"), skip("test_c")),
        )
        self.assertEqual(parsed.run_id, "r1")
        self.assertEqual(
            parsed.results,
            (
                TestResult("pkg.test_a.test_a", "passed", 0.5),
                TestResult("pkg.test_a.test_b", "failed", 1.25),
                TestResult("pkg.test_a.test_c", "skipped", 0.0),
            ),
        )

    def test_error_element_counts_as_failure(self) -> None:
        text = xml(
            '<testcase classname="c" name="t"><error type="E">boom</error></testcase>'
        )
        self.assertEqual(
            parse_junit_run("r", text).results,
            (TestResult("c.t", "failed", 0.0),),
        )

    def test_namespaced_root_is_accepted(self) -> None:
        text = '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite><ns:testcase name="t" classname="c"/></ns:testsuite></ns:testsuites>'
        self.assertEqual(
            parse_junit_run("r", text).results,
            (TestResult("c.t", "passed", 0.0),),
        )

    def test_bare_testsuite_root_is_accepted(self) -> None:
        text = '<testsuite name="s"><testcase classname="c" name="t"/></testsuite>'
        self.assertEqual(len(parse_junit_run("r", text).results), 1)

    def test_rejects_doctype(self) -> None:
        text = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run("r", text)

    def test_rejects_entity_declaration_inside_doctype(self) -> None:
        text = textwrap.dedent(
            """\
            <?xml version="1.0"?>
            <!DOCTYPE testsuites [
              <!ENTITY secret SYSTEM "file:///etc/passwd">
            ]>
            <testsuites><testsuite><testcase name="&secret;"/></testsuite></testsuites>
            """
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("r", text)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_rejects_billion_laughs_style_payload(self) -> None:
        text = (
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testsuite><testcase name=\"&lol2;\"/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_run("r", text)

    def test_rejects_entity_declaration_case_insensitively(self) -> None:
        text = '<!doctype testsuites [<!entity x "y">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_run("r", text)

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML"):
            parse_junit_run("r", "<testsuites><testcase token=hunter2></testsuites>")

    def test_rejects_unexpected_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("r", "<report/>")

    def test_rejects_negative_or_non_numeric_time(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("r", xml(ok("t", time="-1")))
        with self.assertRaises(ValueError):
            parse_junit_run("r", xml(ok("t", time="fast")))

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run("r", b"<testsuites/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_run(1, "<testsuites/>")  # type: ignore[arg-type]


class TestEmptySuites(unittest.TestCase):
    def test_empty_suite_yields_no_results(self) -> None:
        parsed = parse_junit_run("r", '<testsuites><testsuite name="empty"/></testsuites>')
        self.assertEqual(parsed.results, ())

    def test_blank_input_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_run("r", "  \n").results, ())

    def test_empty_run_does_not_create_classifications(self) -> None:
        report = classify_runs([JUnitRun("r1"), JUnitRun("r2")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ())
        self.assertEqual(report.runs, ("r1", "r2"))

    def test_no_runs_yields_empty_report(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_test_present_in_one_run_only(self) -> None:
        report = classify_runs([run("r1"), run("r2", ok("solo"))])
        test = by_id(report)["pkg.test_a.solo"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.executed, 1)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_only_test_is_unclassified(self) -> None:
        report = classify_runs([run("r1", skip("t")), run("r2", skip("t"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ("pkg.test_a.t",))

    def test_skips_do_not_dilute_pass_rate(self) -> None:
        report = classify_runs([run("r1", ok("t")), run("r2", skip("t")), run("r3", ok("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.skipped), (2, 2, 1))
        self.assertEqual(test.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_is_ignored_for_transitions(self) -> None:
        report = classify_runs([run("r1", ok("t")), run("r2", skip("t")), run("r3", bad("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.flakiness, 1.0)

    def test_skipped_latest_run_does_not_hide_regression(self) -> None:
        report = classify_runs([run("r1", ok("t")), run("r2", bad("t")), run("r3", skip("t"))])
        self.assertEqual(by_id(report)["pkg.test_a.t"].classification, NEWLY_REGRESSED)


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = classify_runs([run("r1", ok("t")), run("r2", ok("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flakiness, 0.0)

    def test_stable_fail(self) -> None:
        report = classify_runs([run("r1", bad("t")), run("r2", bad("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.failed, 2)

    def test_newly_regressed_after_passing_history(self) -> None:
        report = classify_runs([run("r1", ok("t")), run("r2", ok("t")), run("r3", bad("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 2 / 3)

    def test_flaky_when_failure_is_followed_by_pass(self) -> None:
        report = classify_runs([run("r1", bad("t")), run("r2", ok("t"))])
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)

    def test_flaky_when_pass_fail_pass_fail_alternates(self) -> None:
        report = classify_runs(
            [run("r1", ok("t")), run("r2", bad("t")), run("r3", ok("t")), run("r4", bad("t"))]
        )
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)

    def test_flaky_when_fail_then_pass_then_fail_is_not_newly_regressed(self) -> None:
        report = classify_runs([run("r1", bad("t")), run("r2", ok("t")), run("r3", bad("t"))])
        self.assertEqual(by_id(report)["pkg.test_a.t"].classification, FLAKY)

    def test_flakiness_is_fraction_of_transitions(self) -> None:
        report = classify_runs(
            [run("r1", ok("t")), run("r2", ok("t")), run("r3", bad("t")), run("r4", bad("t"))]
        )
        test = by_id(report)["pkg.test_a.t"]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertAlmostEqual(test.flakiness, 1 / 3)

    def test_run_order_matters_for_transitions(self) -> None:
        forward = classify_runs([run("r1", ok("t")), run("r2", bad("t"))])
        reverse = classify_runs([run("r2", bad("t")), run("r1", ok("t"))])
        self.assertEqual(by_id(forward)["pkg.test_a.t"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id(reverse)["pkg.test_a.t"].classification, FLAKY)

    def test_duplicate_identifier_in_one_run_fails_if_any_case_fails(self) -> None:
        parsed = parse_junit_run("r1", xml(ok("t", "1.0"), bad("t", "2.0")))
        self.assertEqual(parsed.results, (TestResult("pkg.test_a.t", "failed", 3.0),))

    def test_run_ids_are_kept_in_order(self) -> None:
        report = classify_runs([run("b"), run("a")])
        self.assertEqual(report.runs, ("b", "a"))


class TestExactMetrics(unittest.TestCase):
    def test_pass_rate_is_exact_fraction(self) -> None:
        runs = [run(f"r{i}", ok("t") if i % 3 else bad("t")) for i in range(7)]
        test = by_id(classify_runs(runs))["pkg.test_a.t"]
        self.assertEqual((test.passed, test.executed), (4, 7))
        self.assertEqual(test.pass_rate, 4 / 7)

    def test_p95_uses_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [run(f"r{d}", ok("t", time=str(d))) for d in durations]
        test = by_id(classify_runs(runs))["pkg.test_a.t"]
        self.assertEqual(test.duration_p95, 19.0)

    def test_p95_single_sample(self) -> None:
        test = by_id(classify_runs([run("r1", ok("t", time="0.25"))]))["pkg.test_a.t"]
        self.assertEqual(test.duration_p95, 0.25)

    def test_p95_excludes_skipped_runs(self) -> None:
        test = by_id(classify_runs([run("r1", ok("t", "5.0")), run("r2", skip("t"))]))["pkg.test_a.t"]
        self.assertEqual(test.duration_p95, 5.0)


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        report = classify_runs(
            [
                run("r1", ok("a"), bad("b"), bad("c"), ok("d"), ok("z")),
                run("r2", bad("a"), ok("b"), bad("c"), ok("d"), ok("z")),
            ]
        )
        names = [test.identifier for test in report.tests]
        # a and b flip (flakiness 1.0): ties broken by failed count (1 each), then name.
        # c fails both runs (stable_fail, 0 flakiness, 2 failures) ranks above d/z.
        self.assertEqual(
            names,
            ["pkg.test_a.a", "pkg.test_a.b", "pkg.test_a.c", "pkg.test_a.d", "pkg.test_a.z"],
        )

    def test_failure_count_breaks_flakiness_ties(self) -> None:
        # Both tests have flakiness 1.0; b_second has more failures and must
        # rank first even though a_first sorts before it by name.
        report = classify_runs(
            [
                run("r1", bad("a_first"), bad("b_second")),
                run("r2", ok("a_first"), ok("b_second")),
                run("r3", ok("a_first"), bad("b_second")),
                run("r4", bad("a_first"), ok("b_second")),
            ]
        )
        names = [test.identifier for test in report.tests]
        self.assertEqual(names, ["pkg.test_a.b_second", "pkg.test_a.a_first"])


class TestDeterministicOutput(unittest.TestCase):
    def sample_runs(self) -> list[JUnitRun]:
        return [
            run("r1", ok("stable"), bad("broken"), ok("flip"), skip("never")),
            run("r2", ok("stable"), bad("broken"), bad("flip"), skip("never")),
            run("r3", ok("stable"), bad("broken"), ok("flip")),
        ]

    def test_json_is_sorted_and_reproducible(self) -> None:
        first = to_json(classify_runs(self.sample_runs()))
        reordered = [JUnitRun(r.run_id, tuple(reversed(r.results))) for r in self.sample_runs()]
        second = to_json(classify_runs(reordered))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["unclassified"], ["pkg.test_a.never"])
        self.assertEqual(payload["counts"][FLAKY], 1)
        self.assertEqual(payload["counts"][STABLE_FAIL], 1)
        self.assertEqual(payload["counts"][STABLE_PASS], 1)
        self.assertEqual(payload["counts"][NEWLY_REGRESSED], 0)

    def test_json_entries_carry_exact_fields(self) -> None:
        payload = json.loads(to_json(classify_runs(self.sample_runs())))
        flip = next(t for t in payload["tests"] if t["identifier"] == "pkg.test_a.flip")
        self.assertEqual(flip["executed"], 3)
        self.assertEqual(flip["passed"], 2)
        self.assertAlmostEqual(flip["pass_rate"], 2 / 3)
        self.assertEqual(flip["classification"], FLAKY)

    def test_markdown_is_ranked_and_deterministic(self) -> None:
        report = classify_runs(self.sample_runs())
        first = to_markdown(report)
        self.assertEqual(first, to_markdown(classify_runs(self.sample_runs())))
        rows = [line for line in first.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | pkg.test_a.flip | flaky |", rows[0])
        self.assertIn("| 2 | pkg.test_a.broken | stable_fail |", rows[1])
        self.assertIn("| 3 | pkg.test_a.stable | stable_pass |", rows[2])
        self.assertIn("pkg.test_a.never", first)

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = classify_runs([run("r1", ok("a|b")), run("r2", ok("a|b"))])
        self.assertIn(r"pkg.test_a.a\|b", to_markdown(report))

    def test_markdown_empty_report_has_only_header(self) -> None:
        text = to_markdown(classify_runs([]))
        self.assertEqual(len(text.strip().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
