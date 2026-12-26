import json
import unittest

from repo_ready.junit_flakiness_d26o7b_007 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_run,
    to_json,
    to_markdown,
)


def _run(**cases: str) -> str:
    """Build a JUnit run. Value: 'p' pass, 'f' fail, 's' skip, or 'p:<secs>'."""
    body = []
    for name, spec in cases.items():
        outcome, _, secs = spec.partition(":")
        time = f' time="{secs}"' if secs else ""
        if outcome == "f":
            inner = '<failure message="x"/>'
        elif outcome == "s":
            inner = "<skipped/>"
        else:
            inner = ""
        if inner:
            body.append(f'<testcase classname="suite" name="{name}"{time}>{inner}</testcase>')
        else:
            body.append(f'<testcase classname="suite" name="{name}"{time}/>')
    return '<testsuites><testsuite name="s">' + "".join(body) + "</testsuite></testsuites>"


def _outcomes(report):
    return {t.identifier: t.category for t in report.tests}


class TestParseRun(unittest.TestCase):
    def test_parses_failure_error_skip_and_pass_with_durations(self):
        xml = (
            '<testsuites><testsuite>'
            '<testcase classname="a" name="ok" time="0.5"/>'
            '<testcase classname="a" name="bad"><failure/></testcase>'
            '<testcase classname="a" name="err"><error/></testcase>'
            '<testcase classname="a" name="skip"><skipped/></testcase>'
            '</testsuite></testsuites>'
        )
        cases = {c.identifier: c for c in parse_run(xml)}
        self.assertEqual(cases["a.ok"].status, "passed")
        self.assertEqual(cases["a.ok"].duration, 0.5)
        self.assertEqual(cases["a.bad"].status, "failed")
        self.assertEqual(cases["a.err"].status, "failed")
        self.assertEqual(cases["a.skip"].status, "skipped")
        self.assertIsNone(cases["a.skip"].duration)

    def test_bare_testsuite_root_is_accepted(self):
        xml = '<testsuite><testcase name="t"/></testsuite>'
        self.assertEqual([c.identifier for c in parse_run(xml)], ["t"])

    def test_rejects_wrong_root_element(self):
        with self.assertRaises(ValueError):
            parse_run("<report><testcase name='t'/></report>")

    def test_rejects_invalid_time_attribute(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_run(f'<testsuite><testcase name="t" time="{bad}"/></testsuite>')

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_run(b"<testsuite/>")


class TestEntityRejection(unittest.TestCase):
    def test_rejects_doctype_declaration(self):
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_run(xml)

    def test_rejects_internal_entity_expansion_payload(self):
        xml = (
            '<?xml version="1.0"?>\n'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>\n'
            '<testsuite><testcase name="&lol2;"/></testsuite>'
        )
        with self.assertRaises(ValueError):
            analyze_runs([xml])

    def test_rejects_external_entity_reference(self):
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaises(ValueError):
            parse_run(xml)

    def test_rejects_entity_declaration_without_doctype_keyword(self):
        xml = '<testsuite><!ENTITY x "y"><testcase name="t"/></testsuite>'
        with self.assertRaises(ValueError):
            parse_run(xml)

    def test_rejection_is_fail_closed_for_whole_series(self):
        good = _run(t="p")
        bad = '<!DOCTYPE testsuite><testsuite/>'
        with self.assertRaises(ValueError):
            analyze_runs([good, bad, good])

    def test_error_message_does_not_echo_document(self):
        secret = "hunter2-secret"
        xml = f'<!DOCTYPE x [<!ENTITY e "{secret}">]><testsuite/>'
        with self.assertRaises(ValueError) as ctx:
            parse_run(xml)
        self.assertNotIn(secret, str(ctx.exception))

    def test_malformed_xml_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_run("<testsuite><testcase></testsuite>")


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([_run(t="p"), _run(t="p"), _run(t="p")])
        self.assertEqual(_outcomes(report), {"suite.t": STABLE_PASS})
        test = report.tests[0]
        self.assertEqual((test.passed, test.failed, test.executed), (3, 0, 3))
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flip_count, 0)

    def test_stable_fail(self):
        report = analyze_runs([_run(t="f"), _run(t="f")])
        self.assertEqual(_outcomes(report), {"suite.t": STABLE_FAIL})
        self.assertEqual(report.tests[0].pass_rate, 0.0)

    def test_newly_regressed_when_pass_streak_then_failing_to_latest(self):
        report = analyze_runs([_run(t="p"), _run(t="p"), _run(t="f"), _run(t="f")])
        test = report.tests[0]
        self.assertEqual(test.category, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, "PPFF")
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flip_count, 1)

    def test_single_pass_then_fail_is_newly_regressed(self):
        report = analyze_runs([_run(t="p"), _run(t="f")])
        self.assertEqual(_outcomes(report), {"suite.t": NEWLY_REGRESSED})

    def test_failure_that_recovers_is_flaky(self):
        report = analyze_runs([_run(t="f"), _run(t="p")])
        self.assertEqual(_outcomes(report), {"suite.t": FLAKY})

    def test_alternating_is_flaky_not_regressed(self):
        report = analyze_runs([_run(t="p"), _run(t="f"), _run(t="p"), _run(t="f")])
        test = report.tests[0]
        self.assertEqual(test.category, FLAKY)
        self.assertEqual(test.flip_count, 3)
        self.assertEqual(test.flip_rate, 1.0)

    def test_pass_fail_pass_is_flaky_not_regressed(self):
        report = analyze_runs([_run(t="p"), _run(t="f"), _run(t="p")])
        self.assertEqual(_outcomes(report), {"suite.t": FLAKY})

    def test_test_absent_from_some_runs_counts_only_observed_runs(self):
        report = analyze_runs([_run(a="p"), _run(b="f"), _run(a="p", b="f")])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["suite.a"].outcomes, "PP")
        self.assertEqual(by_id["suite.b"].outcomes, "FF")
        self.assertEqual(report.run_count, 3)

    def test_duplicate_case_in_one_run_fails_if_any_copy_fails(self):
        xml = (
            '<testsuite><testcase name="t"/>'
            '<testcase name="t"><failure/></testcase></testsuite>'
        )
        report = analyze_runs([xml])
        self.assertEqual(report.tests[0].outcomes, "F")


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate_and_classification(self):
        report = analyze_runs([_run(t="p"), _run(t="s"), _run(t="p")])
        test = report.tests[0]
        self.assertEqual(test.outcomes, "PSP")
        self.assertEqual((test.passed, test.failed, test.executed, test.skipped), (2, 0, 2, 1))
        self.assertEqual(test.category, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1.0)

    def test_skip_between_fail_and_pass_still_flaky(self):
        report = analyze_runs([_run(t="f"), _run(t="s"), _run(t="p")])
        self.assertEqual(_outcomes(report), {"suite.t": FLAKY})
        self.assertEqual(report.tests[0].flip_count, 1)

    def test_skip_only_test_is_unclassified(self):
        report = analyze_runs([_run(t="s", u="p"), _run(t="s", u="p")])
        self.assertEqual(report.unclassified, ("suite.t",))
        self.assertEqual(_outcomes(report), {"suite.u": STABLE_PASS})

    def test_skipped_duration_is_ignored_for_p95(self):
        report = analyze_runs([_run(t="p:1.0"), _run(t="s:99.0")])
        self.assertEqual(report.tests[0].duration_p95, 1.0)


class TestEmptySuites(unittest.TestCase):
    def test_no_runs_yields_empty_report(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ())

    def test_empty_string_run_counts_as_run_without_tests(self):
        report = analyze_runs(["", "   \n"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_testsuite_without_cases(self):
        report = analyze_runs(['<testsuites><testsuite name="empty"/></testsuites>', _run(t="p")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual([t.identifier for t in report.tests], ["suite.t"])
        self.assertEqual(report.tests[0].outcomes, "P")

    def test_empty_suite_renders(self):
        report = analyze_runs(['<testsuites/>'])
        self.assertIn("Runs analyzed: 1", to_markdown(report))
        self.assertEqual(json.loads(to_json(report))["tests"], [])

    def test_rejects_string_instead_of_sequence(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuite/>")


class TestPercentilesAndRanking(unittest.TestCase):
    def test_p95_nearest_rank(self):
        runs = [_run(t=f"p:{i}") for i in range(1, 21)]
        report = analyze_runs(runs)
        # ceil(0.95 * 20) = 19th smallest of 1..20
        self.assertEqual(report.tests[0].duration_p95, 19.0)

    def test_p95_single_sample(self):
        self.assertEqual(analyze_runs([_run(t="p:0.25")]).tests[0].duration_p95, 0.25)

    def test_p95_none_without_durations(self):
        self.assertIsNone(analyze_runs([_run(t="p")]).tests[0].duration_p95)

    def test_ranking_flakiness_then_failures_then_name(self):
        runs = [
            _run(a="p", b="p", c="f", d="p"),
            _run(a="f", b="p", c="f", d="p"),
            _run(a="p", b="p", c="f", d="p"),
            _run(a="f", b="p", c="f", d="p"),
        ]
        report = analyze_runs(runs)
        order = [t.identifier for t in report.tests]
        # a: flips 3/3 and 2 failures; c: stable fail; b, d: stable pass
        self.assertEqual(order, ["suite.a", "suite.c", "suite.b", "suite.d"])


class TestDeterministicOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run(z="p:0.5", a="f:2", m="p"),
            _run(z="f:0.7", a="p:3", m="p"),
            _run(z="p:0.6", a="f:1", m="s"),
        ]

    def test_json_is_identical_across_calls_and_keys_sorted(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["categories"]["flaky"], 2)

    def test_json_exact_pass_rate_and_p95(self):
        data = json.loads(to_json(analyze_runs(self.runs)))
        by_id = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_id["suite.z"]["pass_rate"], 2 / 3)
        self.assertEqual(by_id["suite.z"]["duration_p95"], 0.7)
        self.assertEqual(by_id["suite.a"]["pass_rate"], 1 / 3)
        self.assertEqual(by_id["suite.a"]["duration_p95"], 3.0)

    def test_markdown_is_identical_and_ranked(self):
        first = to_markdown(analyze_runs(self.runs))
        self.assertEqual(first, to_markdown(analyze_runs(self.runs)))
        rows = [line for line in first.splitlines() if line.startswith("| ") and "suite." in line]
        self.assertTrue(rows[0].startswith("| 1 | suite.a |"))
        self.assertTrue(rows[1].startswith("| 2 | suite.z |"))

    def test_markdown_escapes_pipes_and_lists_unclassified(self):
        report = analyze_runs([_run(**{"a|b": "p", "skipme": "s"})])
        md = to_markdown(report)
        self.assertIn("suite.a\\|b", md)
        self.assertIn("## Unclassified", md)
        self.assertIn("- suite.skipme", md)


if __name__ == "__main__":
    unittest.main()
