import json
import unittest

from repo_ready.junit_flakiness_d25o6b_019 import (
    CLASSIFICATIONS,
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def run(**outcomes: str) -> str:
    """Build a JUnit report: name=status where status is p, f, s or missing."""
    cases = []
    for name, status in outcomes.items():
        ident = name.replace("__", ".")
        body = {
            "p": "",
            "f": '<failure message="x"/>',
            "s": "<skipped/>",
        }[status]
        cases.append(f'<testcase name="{ident}" time="1.0">{body}</testcase>')
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def run_timed(name: str, status: str, seconds: str) -> str:
    body = {"p": "", "f": "<failure/>", "s": "<skipped/>"}[status]
    return (
        f'<testsuites><testsuite><testcase classname="c" name="{name}" '
        f'time="{seconds}">{body}</testcase></testsuite></testsuites>'
    )


class TestParseJUnit(unittest.TestCase):
    def test_parses_pass_fail_skip_statuses(self) -> None:
        cases = parse_junit_xml(
            '<testsuites><testsuite>'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><error/></testcase>'
            '<testcase name="fail_too"><failure/></testcase>'
            '<testcase classname="a" name="skip"><skipped/></testcase>'
            '</testsuite></testsuites>'
        )
        self.assertEqual(
            [(c.identifier, c.status) for c in cases],
            [("a.ok", "passed"), ("a.bad", "failed"), ("fail_too", "failed"), ("a.skip", "skipped")],
        )
        self.assertEqual(cases[0].duration, 0.5)
        self.assertIsNone(cases[1].duration)

    def test_rejects_doctype_declaration(self) -> None:
        payload = '<?xml version="1.0"?><!DOCTYPE testsuites SYSTEM "http://x/y.dtd"><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_doctype_after_leading_whitespace_and_bom(self) -> None:
        payload = "\ufeff   \n<!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_entity_declaration_billion_laughs(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_entity_declaration_inside_document(self) -> None:
        payload = '<testsuites><!ENTITY x "y"><testcase name="t"/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_xml(payload)

    def test_rejects_external_entity_reference_without_expansion(self) -> None:
        payload = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuites><testcase name="&xxe;"/></testsuites>'
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(payload)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML"):
            parse_junit_xml("<testsuites><testcase name='secret-token'")

    def test_invalid_time_attribute_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuites><testcase name="t" time="soon"/></testsuites>')
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuites><testcase name="t" time="-1"/></testsuites>')

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestEmptyInputs(unittest.TestCase):
    def test_empty_text_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("   \n"), ())

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e" tests="0"/></testsuites>'), ())

    def test_analyze_with_no_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ())

    def test_analyze_with_only_empty_suites(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.runs, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class TestClassificationTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = analyze_runs([run(t="p"), run(t="p"), run(t="p")])
        (t,) = report.tests
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flip_count, 0)
        self.assertEqual(t.flakiness, 0.0)

    def test_stable_fail(self) -> None:
        report = analyze_runs([run(t="f"), run(t="f")])
        (t,) = report.tests
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, 0.0)
        self.assertEqual(t.failed, 2)

    def test_newly_regressed_when_latest_run_fails_after_passing(self) -> None:
        report = analyze_runs([run(t="p"), run(t="p"), run(t="f")])
        (t,) = report.tests
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.flip_count, 1)
        self.assertEqual(t.pass_rate, 2 / 3)

    def test_flaky_when_pass_fail_alternates(self) -> None:
        report = analyze_runs([run(t="p"), run(t="f"), run(t="p"), run(t="f")])
        (t,) = report.tests
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flip_count, 3)
        self.assertEqual(t.flakiness, 1.0)
        self.assertEqual(t.pass_rate, 0.5)

    def test_flaky_when_latest_run_passes_after_failure(self) -> None:
        report = analyze_runs([run(t="f"), run(t="p")])
        (t,) = report.tests
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, 1.0)

    def test_failure_then_pass_then_fail_is_flaky_not_regressed(self) -> None:
        report = analyze_runs([run(t="p"), run(t="f"), run(t="p"), run(t="f")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_single_run_has_zero_flakiness(self) -> None:
        report = analyze_runs([run(t="f")])
        (t,) = report.tests
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.flakiness, 0.0)

    def test_classifications_are_known_values(self) -> None:
        report = analyze_runs([run(a="p", b="f", c="p", d="p"), run(a="p", b="f", c="f", d="p")])
        self.assertEqual({t.identifier: t.classification for t in report.tests},
                         {"a": STABLE_PASS, "b": STABLE_FAIL, "c": NEWLY_REGRESSED, "d": STABLE_PASS})
        self.assertTrue(set(CLASSIFICATIONS) >= {t.classification for t in report.tests})

    def test_tests_appearing_in_only_some_runs(self) -> None:
        report = analyze_runs([run(a="p"), run(b="f"), run(a="f")])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["a"].runs, 2)
        self.assertEqual(by_id["a"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["b"].runs, 1)
        self.assertEqual(by_id["b"].classification, STABLE_FAIL)


class TestSkippedHandling(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate(self) -> None:
        report = analyze_runs([run(t="p"), run(t="s"), run(t="p"), run(t="f")])
        (t,) = report.tests
        self.assertEqual(t.runs, 4)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.executed, 3)
        self.assertEqual(t.pass_rate, 2 / 3)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_skip_does_not_count_as_flip(self) -> None:
        report = analyze_runs([run(t="p"), run(t="s"), run(t="p")])
        (t,) = report.tests
        self.assertEqual(t.flip_count, 0)
        self.assertEqual(t.classification, STABLE_PASS)

    def test_only_skipped_tests_are_not_classified(self) -> None:
        report = analyze_runs([run(t="s", u="p"), run(t="s", u="p")])
        self.assertEqual([t.identifier for t in report.tests], ["u"])
        self.assertEqual(report.not_executed, ("t",))
        self.assertIn("t", json.loads(render_json(report))["not_executed"])
        self.assertIn("Not executed in any run", render_markdown(report))


class TestDurations(unittest.TestCase):
    def test_p95_nearest_rank(self) -> None:
        reports = [run_timed("t", "p", str(s)) for s in range(1, 21)]
        (t,) = analyze_runs(reports).tests
        # nearest rank: ceil(0.95 * 20) = 19th value of 1..20
        self.assertEqual(t.duration_p95, 19.0)

    def test_p95_ignores_skipped_runs(self) -> None:
        reports = [run_timed("t", "p", "2.0"), run_timed("t", "s", "100.0"), run_timed("t", "p", "4.0")]
        (t,) = analyze_runs(reports).tests
        self.assertEqual(t.duration_p95, 4.0)

    def test_p95_none_without_times(self) -> None:
        (t,) = analyze_runs(["<testsuites><testcase name='t'/></testsuites>"]).tests
        self.assertIsNone(t.duration_p95)


class TestRenderingAndRanking(unittest.TestCase):
    def setUp(self) -> None:
        self.report = analyze_runs([
            run(steady="p", broken="f", wobble="p", reg="p"),
            run(steady="p", broken="f", wobble="f", reg="f"),
            run(steady="p", broken="f", wobble="p", reg="f"),
            run(steady="p", broken="f", wobble="f", reg="f"),
        ])

    def test_ranked_by_flakiness_then_failures(self) -> None:
        order = [t.identifier for t in self.report.tests]
        self.assertEqual(order[0], "wobble")  # flakiness 1.0 (3 flips / 3)
        self.assertEqual(order[1], "reg")  # flakiness 1/3, then failures
        self.assertEqual(order[2], "broken")  # flakiness 0, 4 failures
        self.assertEqual(order[3], "steady")

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(self.report)
        self.assertEqual(first, render_json(analyze_runs([
            run(steady="p", broken="f", wobble="p", reg="p"),
            run(steady="p", broken="f", wobble="f", reg="f"),
            run(steady="p", broken="f", wobble="p", reg="f"),
            run(steady="p", broken="f", wobble="f", reg="f"),
        ])))
        data = json.loads(first)
        self.assertEqual(data["runs"], 4)
        self.assertEqual(data["tests"][0]["identifier"], "wobble")
        self.assertEqual(data["tests"][0]["pass_rate"], 0.5)
        self.assertEqual(first, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_rows_in_rank_order(self) -> None:
        md = render_markdown(self.report)
        rows = [line for line in md.splitlines() if line.startswith("| ") and "Rank" not in line and "---" not in line]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | wobble | flaky |", rows[0])
        self.assertIn("| 2 | reg | flaky |", rows[1])
        self.assertIn("| 3 | broken | stable_fail |", rows[2])
        self.assertIn("| 4 | steady | stable_pass |", rows[3])

    def test_markdown_escapes_pipes_in_names(self) -> None:
        report = analyze_runs([run(**{"a|b": "f"})])
        self.assertIn("a\\|b", render_markdown(report))

    def test_markdown_deterministic(self) -> None:
        self.assertEqual(render_markdown(self.report), render_markdown(self.report))


if __name__ == "__main__":
    unittest.main()
