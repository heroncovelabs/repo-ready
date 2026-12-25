import json
import unittest

from repo_ready.junit_flakiness_d25o4_082 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def _case(name: str, outcome: str = "pass", time: str | None = None, classname: str = "mod") -> str:
    attrs = f' classname="{classname}" name="{name}"'
    if time is not None:
        attrs += f' time="{time}"'
    if outcome == "pass":
        return f"<testcase{attrs}/>"
    if outcome == "fail":
        return f"<testcase{attrs}><failure message=\"boom\">trace</failure></testcase>"
    if outcome == "error":
        return f"<testcase{attrs}><error>trace</error></testcase>"
    return f"<testcase{attrs}><skipped/></testcase>"


def _run(run_id: str, **outcomes: str) -> tuple[str, str]:
    cases = [_case(name, outcome) for name, outcome in sorted(outcomes.items())]
    return run_id, _suite(*cases)


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_pass_fail_error_skip_in_report_order(self) -> None:
        xml = _suite(
            _case("a", "pass", time="0.5"),
            _case("b", "fail", time="1.25"),
            _case("c", "error"),
            _case("d", "skip"),
        )
        cases = parse_junit_xml(xml)
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [
                ("mod.a", "passed", 0.5),
                ("mod.b", "failed", 1.25),
                ("mod.c", "failed", 0.0),
                ("mod.d", "skipped", 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_namespaces(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testcase classname="m" name="t" time="2"/></testsuite>'
        )
        cases = parse_junit_xml(xml)
        self.assertEqual([(c.identifier, c.status, c.duration) for c in cases], [("m.t", "passed", 2.0)])

    def test_empty_and_whitespace_input_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("   \n\t"), ())
        self.assertEqual(parse_junit_xml("\ufeff"), ())

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_rejects_doctype_fail_closed(self) -> None:
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declarations_billion_laughs_style(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_external_entity_and_case_variants(self) -> None:
        xml = (
            '<!doctype testsuites [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&x;</testsuites>"
        )
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='SECRET-123'></testsuites")
        self.assertIn("malformed", str(ctx.exception))
        self.assertNotIn("SECRET-123", str(ctx.exception))

    def test_rejects_invalid_time_attribute(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_xml(_suite(_case("t", time=bad)))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class AnalyzeRunsTests(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        report = analyze_runs(
            [_run("r1", ok="pass", bad="fail"), _run("r2", ok="pass", bad="fail")]
        )
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["mod.ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["mod.ok"].pass_rate, 1.0)
        self.assertEqual(by_id["mod.bad"].classification, STABLE_FAIL)
        self.assertEqual(by_id["mod.bad"].pass_rate, 0.0)

    def test_newly_regressed_pass_then_sustained_failure(self) -> None:
        report = analyze_runs(
            [
                _run("r1", t="pass"),
                _run("r2", t="pass"),
                _run("r3", t="fail"),
                _run("r4", t="fail"),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.passed, 2)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_recovery_after_failure_is_flaky(self) -> None:
        report = analyze_runs([_run("r1", t="fail"), _run("r2", t="pass")])
        (test,) = report.tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, 1.0)

    def test_alternating_outcomes_are_flaky_with_exact_flakiness(self) -> None:
        report = analyze_runs(
            [_run(f"r{i}", t=s) for i, s in enumerate(["pass", "fail", "pass", "fail", "pass"])]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 4)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 3 / 5)

    def test_pass_fail_pass_is_flaky_not_regression(self) -> None:
        report = analyze_runs(
            [_run("r1", t="pass"), _run("r2", t="fail"), _run("r3", t="pass")]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_fail_then_fail_pass_order_is_not_regression(self) -> None:
        report = analyze_runs(
            [_run("r1", t="fail"), _run("r2", t="fail"), _run("r3", t="pass")]
        )
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_single_run_has_zero_flakiness(self) -> None:
        report = analyze_runs([_run("r1", t="pass")])
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.tests[0].flakiness, 0.0)

    def test_skipped_outcomes_do_not_affect_classification_or_pass_rate(self) -> None:
        report = analyze_runs(
            [
                _run("r1", t="pass"),
                _run("r2", t="skip"),
                _run("r3", t="pass"),
                _run("r4", t="fail"),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.executed_runs, 3)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 2 / 3)
        self.assertEqual(test.transitions, 1)

    def test_skipped_only_tests_are_listed_not_classified(self) -> None:
        report = analyze_runs([_run("r1", a="skip", b="pass"), _run("r2", a="skip", b="pass")])
        self.assertEqual(report.skipped_only, ("mod.a",))
        self.assertEqual([t.identifier for t in report.tests], ["mod.b"])

    def test_absent_test_contributes_no_outcome(self) -> None:
        report = analyze_runs([_run("r1", a="fail"), _run("r2", b="pass"), _run("r3", a="fail")])
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["mod.a"].executed_runs, 2)
        self.assertEqual(by_id["mod.a"].classification, STABLE_FAIL)

    def test_p95_uses_nearest_rank_over_executed_durations(self) -> None:
        runs = []
        for i in range(1, 21):
            runs.append((f"r{i}", _suite(_case("t", "pass", time=str(i)))))
        (test,) = analyze_runs(runs).tests
        # ceil(0.95 * 20) = 19 -> 19th smallest of 1..20
        self.assertEqual(test.p95_duration, 19.0)

    def test_p95_single_sample(self) -> None:
        (test,) = analyze_runs([_run("r1", t="pass")]).tests
        self.assertEqual(test.p95_duration, 0.0)

    def test_duplicate_identifiers_in_one_run_fold_with_failure_precedence(self) -> None:
        xml = _suite(_case("t", "pass", time="1"), _case("t", "fail", time="2"))
        (test,) = analyze_runs([("r1", xml)]).tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.p95_duration, 3.0)

    def test_empty_runs_and_empty_suites(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ())
        report = analyze_runs([("r1", "<testsuites/>"), ("r2", "")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_ids, ("r1", "r2"))

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        report = analyze_runs(
            [
                _run("r1", a="pass", b="fail", c="pass", d="fail"),
                _run("r2", a="fail", b="fail", c="pass", d="fail"),
            ]
        )
        # a: flaky (flakiness 1.0); b and d: stable_fail with 2 failures, tie
        # broken by identifier; c: stable_pass with no failures.
        self.assertEqual([t.identifier for t in report.tests], ["mod.a", "mod.b", "mod.d", "mod.c"])

    def test_parse_errors_propagate(self) -> None:
        with self.assertRaises(ValueError):
            analyze_runs([("r1", _suite()), ("r2", "<!DOCTYPE x>")])


class RenderingTests(unittest.TestCase):
    def _report(self):
        return analyze_runs(
            [
                _run("r1", a="pass", b="fail"),
                _run("r2", a="fail", b="fail", c="skip"),
                _run("r3", a="pass", b="fail", c="skip"),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = self._report()
        first = to_json(report)
        self.assertEqual(first, to_json(report))
        data = json.loads(first)
        self.assertEqual(data["runs"], ["r1", "r2", "r3"])
        self.assertEqual(data["summary"]["counts"][FLAKY], 1)
        self.assertEqual(data["summary"]["counts"][STABLE_FAIL], 1)
        self.assertEqual(data["skipped_only"], ["mod.c"])
        self.assertEqual([t["identifier"] for t in data["tests"]], ["mod.a", "mod.b"])
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))
        self.assertTrue(first.endswith("\n"))

    def test_markdown_table_is_ranked_and_escapes_pipes(self) -> None:
        report = analyze_runs([_run("r1", **{"a|b": "fail"}), _run("r2", **{"a|b": "pass"})])
        md = to_markdown(report)
        self.assertIn("# Flaky test triage", md)
        self.assertIn("| 1 | mod.a\\|b | flaky |", md)
        self.assertIn("50.00%", md)

    def test_markdown_ranks_rows_by_flakiness(self) -> None:
        md = to_markdown(self._report())
        self.assertLess(md.index("mod.a"), md.index("mod.b"))
        self.assertIn("## Skipped only", md)
        self.assertIn("- mod.c", md)

    def test_markdown_empty_report(self) -> None:
        md = to_markdown(analyze_runs([]))
        self.assertIn("_No executed tests._", md)


if __name__ == "__main__":
    unittest.main()
