import json
import unittest

from repo_ready.junit_flakiness_d26o7a_182 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    classify_outcomes,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _run(*cases: str) -> str:
    """Build a testsuite document from (name, status[, time]) shorthand strings."""
    parts = []
    for case in cases:
        name, _, rest = case.partition(":")
        status, _, time = rest.partition(":")
        time = time or "1.0"
        body = {
            "pass": "",
            "fail": '<failure message="x">boom</failure>',
            "skip": "<skipped/>",
        }[status]
        parts.append(
            f'<testcase classname="suite" name="{name}" time="{time}">{body}</testcase>'
        )
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(parts)}</testsuite></testsuites>'


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_identifiers(self):
        doc = _run("a:pass:0.5", "b:fail:2", "c:skip:0")
        cases = parse_junit_xml(doc)
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in cases],
            [("suite.a", "passed", 0.5), ("suite.b", "failed", 2.0), ("suite.c", "skipped", 0.0)],
        )

    def test_error_element_counts_as_failure_and_bytes_accepted(self):
        doc = (
            b'<testsuite><testcase classname="k" name="e" time="1">'
            b'<error type="E"/></testcase></testsuite>'
        )
        [case] = parse_junit_xml(doc)
        self.assertEqual(case.status, "failed")

    def test_missing_time_gives_no_duration(self):
        [case] = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual((case.identifier, case.status, case.duration_s), ("t", "passed", None))

    def test_rejects_doctype_and_entity_declarations(self):
        payloads = [
            '<!DOCTYPE testsuite [<!ENTITY xxe "boom">]><testsuite/>',
            '<?xml version="1.0"?><!DOCTYPE testsuites SYSTEM "file:///etc/passwd">'
            "<testsuites/>",
            '<testsuite><!ENTITY e "x"><testcase name="&e;"/></testsuite>',
            b'<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload[:30]):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_xml(payload)
                self.assertNotIn("boom", str(ctx.exception))

    def test_entity_reference_without_declaration_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="&xxe;"/></testsuite>')

    def test_rejects_malformed_and_unexpected_root(self):
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuite>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<report/>")
        with self.assertRaises(ValueError):
            parse_junit_xml("<testsuite><testcase/></testsuite>")
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(ValueError):
            parse_junit_xml('<testsuite><testcase name="t" time="nan"/></testsuite>')
        with self.assertRaises(ValueError):
            parse_junit_xml(b"\xff\xfe<testsuite/>")


class ClassifyTests(unittest.TestCase):
    def test_all_pass_is_stable_pass(self):
        self.assertEqual(classify_outcomes(["passed", "passed"]), STABLE_PASS)

    def test_all_fail_is_stable_fail(self):
        self.assertEqual(classify_outcomes(["failed", "failed"]), STABLE_FAIL)

    def test_single_pass_then_fail_is_newly_regressed(self):
        self.assertEqual(classify_outcomes(["passed", "failed"]), NEWLY_REGRESSED)

    def test_long_green_history_then_fail_is_newly_regressed(self):
        self.assertEqual(
            classify_outcomes(["passed", "passed", "passed", "failed"]), NEWLY_REGRESSED
        )

    def test_regression_that_stays_broken_is_newly_regressed(self):
        self.assertEqual(
            classify_outcomes(["passed", "passed", "failed", "failed"]), NEWLY_REGRESSED
        )

    def test_fail_then_pass_is_flaky_not_regressed(self):
        self.assertEqual(classify_outcomes(["failed", "passed"]), FLAKY)

    def test_pass_fail_pass_is_flaky(self):
        self.assertEqual(classify_outcomes(["passed", "failed", "passed"]), FLAKY)

    def test_regression_then_recovery_then_failure_is_flaky(self):
        self.assertEqual(
            classify_outcomes(["passed", "failed", "passed", "failed"]), FLAKY
        )

    def test_empty_or_bad_input_rejected(self):
        with self.assertRaises(ValueError):
            classify_outcomes([])
        with self.assertRaises(ValueError):
            classify_outcomes(["passed", "skipped"])


class AnalyzeTests(unittest.TestCase):
    def test_multi_run_transitions_and_exact_rates(self):
        runs = [
            _run("stable:pass:1", "reg:pass:1", "flk:pass:1", "bad:fail:1"),
            _run("stable:pass:1", "reg:pass:1", "flk:fail:1", "bad:fail:1"),
            _run("stable:pass:1", "reg:fail:1", "flk:pass:1", "bad:fail:1"),
            _run("stable:pass:1", "reg:fail:1", "flk:pass:1", "bad:fail:1"),
        ]
        report = analyze_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(report.run_count, 4)
        self.assertEqual(by_id["suite.stable"].classification, STABLE_PASS)
        self.assertEqual(by_id["suite.bad"].classification, STABLE_FAIL)
        self.assertEqual(by_id["suite.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["suite.flk"].classification, FLAKY)
        self.assertEqual(by_id["suite.flk"].pass_rate, 0.75)
        self.assertEqual(by_id["suite.flk"].passed, 3)
        self.assertEqual(by_id["suite.flk"].failed, 1)
        # pass,fail,pass,pass -> 2 transitions over 3 gaps
        self.assertAlmostEqual(by_id["suite.flk"].flakiness, 2 / 3)
        self.assertEqual(by_id["suite.reg"].runs_seen, 4)

    def test_ranking_by_flakiness_then_failures(self):
        runs = [
            _run("a:pass:1", "b:fail:1", "c:pass:1"),
            _run("a:fail:1", "b:fail:1", "c:pass:1"),
            _run("a:pass:1", "b:fail:1", "c:pass:1"),
        ]
        report = analyze_runs(runs)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["suite.a", "suite.b", "suite.c"],
        )

    def test_skipped_outcomes_excluded_from_rate_and_classification(self):
        runs = [
            _run("t:pass:1", "only:skip:1"),
            _run("t:skip:1", "only:skip:2"),
            _run("t:fail:1"),
        ]
        report = analyze_runs(runs)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["suite.t"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["suite.t"].executed, 2)
        self.assertEqual(by_id["suite.t"].skipped, 1)
        self.assertEqual(by_id["suite.t"].runs_seen, 3)
        self.assertEqual(by_id["suite.t"].pass_rate, 0.5)
        self.assertNotIn("suite.only", by_id)
        self.assertEqual(report.skipped_only, ("suite.only",))

    def test_skipped_run_does_not_break_transition_count(self):
        runs = [_run("t:pass:1"), _run("t:skip:1"), _run("t:pass:1")]
        [t] = analyze_runs(runs).tests
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.flakiness, 0.0)

    def test_empty_suites_and_empty_runs(self):
        empty = '<testsuites><testsuite name="none"/></testsuites>'
        report = analyze_runs([empty, _run("t:pass:1"), empty])
        self.assertEqual(report.run_count, 3)
        [t] = report.tests
        self.assertEqual((t.classification, t.runs_seen, t.executed), (STABLE_PASS, 1, 1))
        self.assertEqual(report.skipped_only, ())

    def test_no_runs_gives_empty_report(self):
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_p95_duration_interpolated_over_all_runs(self):
        runs = [_run(f"t:pass:{s}") for s in (1, 2, 3, 4, 5)]
        [t] = analyze_runs(runs).tests
        # sorted [1..5], position 0.95*4 = 3.8 -> 4 + 0.8*(5-4) = 4.8
        self.assertAlmostEqual(t.p95_duration_s, 4.8)

    def test_duplicate_case_in_one_run_fails_if_any_occurrence_fails(self):
        doc = (
            '<testsuite><testcase classname="c" name="d" time="1"/>'
            '<testcase classname="c" name="d" time="1"><failure/></testcase></testsuite>'
        )
        [t] = analyze_runs([doc]).tests
        self.assertEqual((t.runs_seen, t.executed, t.failed), (1, 1, 1))

    def test_invalid_run_raises_value_error(self):
        with self.assertRaises(ValueError):
            analyze_runs([_run("t:pass:1"), '<!DOCTYPE testsuite [<!ENTITY a "b">]><testsuite/>'])


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.runs = [
            _run("flk:pass:2", "bad:fail:1", "ok:pass:1", "sk:skip:1"),
            _run("flk:fail:3", "bad:fail:1", "ok:pass:1"),
            _run("flk:pass:2", "bad:fail:1", "ok:pass:1"),
        ]

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(analyze_runs(self.runs))
        second = to_json(analyze_runs(list(self.runs)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["counts"][FLAKY], 1)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["suite.flk", "suite.bad", "suite.ok"])
        self.assertEqual(data["skipped_only"], ["suite.sk"])
        self.assertEqual(first, json.dumps(data, sort_keys=True, indent=2) + "\n")

    def test_markdown_table_ranked(self):
        md = to_markdown(analyze_runs(self.runs))
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | suite.flk | flaky | 0.6667 |", rows[0])
        self.assertIn("| 2 | suite.bad | stable_fail |", rows[1])
        self.assertIn("suite.sk", md)

    def test_markdown_escapes_pipes(self):
        md = to_markdown(analyze_runs([_run("a|b:pass:1")]))
        self.assertIn("suite.a\\|b", md)


if __name__ == "__main__":
    unittest.main()
