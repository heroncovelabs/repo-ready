import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_067 import (
    CaseResult,
    FlakinessReport,
    JUnitReportError,
    JUnitRun,
    TestStability,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

STATUSES = {"P": "passed", "F": "failed", "S": "skipped"}


def analyze(**histories: str) -> FlakinessReport:
    """Analyze tests given one space-separated group of P/F/S per run.

    "-" marks a run that does not contain the test; "FP" is a retry.
    """
    split = {name: history.split() for name, history in histories.items()}
    run_count = max(len(groups) for groups in split.values())
    return analyze_runs(
        JUnitRun(
            f"run-{index}",
            tuple(
                CaseResult(name, STATUSES[letter])
                for name, groups in split.items()
                if index < len(groups)
                for letter in groups[index].replace("-", "")
            ),
        )
        for index in range(run_count)
    )


def only(report: FlakinessReport) -> TestStability:
    (test,) = report.tests
    return test


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_durations_and_nesting(self) -> None:
        run = parse_junit_run(
            "r1",
            """<?xml version="1.0" encoding="UTF-8"?>
            <testsuites><testsuite name="outer"><testsuite name="inner">
              <testcase classname="C" name="ok" time="0.25"/>
              <testcase classname="C" name="bad" time="1,234.5">
                <failure>token=hunter2</failure></testcase>
              <testcase classname="C" name="err"><error/></testcase>
            </testsuite><testcase name="skip" time="0"><skipped/></testcase>
            </testsuite></testsuites>""",
        )
        self.assertEqual(
            run,
            JUnitRun(
                "r1",
                (
                    CaseResult("C.ok", "passed", 0.25),
                    CaseResult("C.bad", "failed", 1234.5),
                    CaseResult("C.err", "failed", None),
                    CaseResult("skip", "skipped", 0.0),
                ),
            ),
        )
        self.assertNotIn("hunter2", repr(run))

    def test_namespaces_and_single_suite_root(self) -> None:
        run = parse_junit_run(
            "r", '<t:testsuite xmlns:t="urn:x"><t:testcase name="n"><t:error/></t:testcase></t:testsuite>'
        )
        self.assertEqual(run.cases, (CaseResult("n", "failed"),))

    def test_doctype_and_entities_are_rejected(self) -> None:
        body = '<testsuite><testcase name="&x;"/></testsuite>'
        payloads = {
            "plain doctype": "<!DOCTYPE testsuite><testsuite/>",
            "external doctype": '<!DOCTYPE t SYSTEM "file:///t.dtd"><testsuite/>',
            "internal entity": f'<!DOCTYPE t [<!ENTITY x "y">]>{body}',
            "external entity": f'<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>{body}',
            "parameter entity": '<!DOCTYPE t [<!ENTITY % x "y">]><testsuite/>',
            "after comment": f'<?xml version="1.0"?><!-- c --><!DOCTYPE t [<!ENTITY x "y">]>{body}',
            "nested entities": f'<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY x "&a;&a;">]>{body}',
        }
        for label, payload in payloads.items():
            for data in (payload, payload.encode("utf-8"), payload.encode("utf-16")):
                with self.subTest(label=label, kind=type(data).__name__):
                    with self.assertRaisesRegex(JUnitReportError, "DOCTYPE or ENTITY"):
                        parse_junit_run("r", data)

    def test_entity_without_doctype_and_undefined_entity_are_rejected(self) -> None:
        for payload in (
            '<!ENTITY x "y"><testsuite/>',
            '<testsuite><testcase name="&x;"/></testsuite>',
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitReportError):
                parse_junit_run("r", payload)

    def test_doctype_text_in_cdata_and_builtin_entities_are_allowed(self) -> None:
        run = parse_junit_run(
            "r",
            '<testsuite><testcase name="a&lt;b"><system-out>'
            "<![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>",
        )
        self.assertEqual(run.cases, (CaseResult("a<b", "passed"),))

    def test_invalid_documents_are_rejected_without_content(self) -> None:
        for payload in (
            "",
            "secret=hunter2",
            "<testsuite>",
            "<html>hunter2</html>",
            "<testsuite><testcase/></testsuite>",
            b'<?xml version="1.0" encoding="hunter2"?><testsuite/>',
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitReportError) as ctx:
                    parse_junit_run("r", payload)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_durations_are_rejected(self) -> None:
        for value in ("nan", "inf", "-1", "1e999", "0,123", "fast"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "time"):
                parse_junit_run(
                    "r", f'<testsuite><testcase name="a" time="{value}"/></testsuite>'
                )

    def test_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run("r", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_run(1, "<testsuite/>")  # type: ignore[arg-type]


class TestAnalyzeRuns(unittest.TestCase):
    def test_xml_reports_end_to_end(self) -> None:
        reports = [
            '<testsuites><testsuite><testcase name="reg" time="1"/>'
            '<testcase name="flip" time="2"/><testcase name="skip"><skipped/></testcase>'
            "</testsuite></testsuites>",
            '<testsuites><testsuite><testcase name="reg" time="3"/>'
            '<testcase name="flip" time="4"><error/></testcase></testsuite></testsuites>',
            '<testsuites><testsuite><testcase name="reg" time="2"><failure/></testcase>'
            '<testcase name="flip" time="1"/></testsuite></testsuites>',
        ]
        report = analyze_runs(
            parse_junit_run(str(index), xml) for index, xml in enumerate(reports)
        )
        self.assertEqual(
            [
                (test.identifier, test.classification, test.pass_rate, test.p95_duration_s)
                for test in report.tests
            ],
            [
                ("flip", "flaky", Fraction(2, 3), 4.0),
                ("reg", "newly_regressed", Fraction(2, 3), 3.0),
            ],
        )
        self.assertEqual(report.never_executed, ("skip",))

    def test_surefire_retries_count_as_failed_executions(self) -> None:
        run = parse_junit_run(
            "r",
            '<testsuite><testcase name="recovered" time="1"><flakyFailure/><flakyError/>'
            '</testcase><testcase name="broken"><failure/><rerunFailure/></testcase></testsuite>',
        )
        self.assertEqual(
            [
                (test.identifier, test.classification, test.outcomes)
                for test in analyze_runs([run]).tests
            ],
            [
                ("recovered", "flaky", ("failed", "failed", "passed")),
                ("broken", "stable_fail", ("failed", "failed")),
            ],
        )

    def test_multi_run_transitions(self) -> None:
        cases = {
            "P": "stable_pass",
            "P P P": "stable_pass",
            "F": "stable_fail",
            "F F F": "stable_fail",
            "P F": "newly_regressed",
            "P P F F": "newly_regressed",
            "F P": "flaky",
            "P F P": "flaky",
            "F P F": "flaky",
            "P FP": "flaky",
            "P PF": "flaky",
            "P S F": "newly_regressed",
            "P - F S": "newly_regressed",
            "S P S": "stable_pass",
            "S F -": "stable_fail",
        }
        for history, expected in cases.items():
            with self.subTest(history=history):
                self.assertEqual(only(analyze(t=history)).classification, expected)

    def test_run_order_matters(self) -> None:
        runs = [
            JUnitRun("a", (CaseResult("t", "passed"),)),
            JUnitRun("b", (CaseResult("t", "failed"),)),
        ]
        self.assertEqual(only(analyze_runs(runs)).classification, "newly_regressed")
        self.assertEqual(only(analyze_runs(runs[::-1])).classification, "flaky")

    def test_exact_rates_exclude_skips(self) -> None:
        test = only(analyze(t="P S F P"))
        self.assertEqual((test.passed, test.failed, test.skipped, test.executed), (2, 1, 1, 3))
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1))
        self.assertEqual(only(analyze(t="P P F P")).flakiness, Fraction(2, 3))
        self.assertEqual(only(analyze(t="P F")).flakiness, 0)

    def test_p95_is_nearest_rank_over_executions(self) -> None:
        def p95(*durations: float | None) -> float | None:
            runs = [
                JUnitRun(str(i), (CaseResult("t", "passed", value),))
                for i, value in enumerate(durations)
            ]
            runs.append(JUnitRun("skip", (CaseResult("t", "skipped", 999.0),)))
            return only(analyze_runs(runs)).p95_duration_s

        self.assertEqual(p95(*map(float, range(20, 0, -1))), 19.0)
        self.assertEqual(p95(*map(float, range(1, 22))), 20.0)
        self.assertEqual(p95(*map(float, range(1, 101))), 95.0)
        self.assertEqual(p95(0.1, None, 0.3), 0.3)
        self.assertIsNone(p95(None))

    def test_always_skipped_tests_are_listed_separately(self) -> None:
        report = analyze(z="S S", a="S -", t="P P")
        self.assertEqual(report.never_executed, ("a", "z"))
        self.assertEqual([test.identifier for test in report.tests], ["t"])

    def test_empty_suites_do_not_affect_history(self) -> None:
        empty = [
            parse_junit_run("e1", "<testsuites/>"),
            parse_junit_run("e2", '<testsuites><testsuite name="s" tests="0"/></testsuites>'),
        ]
        self.assertEqual(analyze_runs(empty), FlakinessReport(("e1", "e2"), (), ()))
        self.assertEqual(analyze_runs([]), FlakinessReport((), (), ()))
        passing = parse_junit_run("p", '<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(only(analyze_runs([passing, *empty])).classification, "stable_pass")

    def test_duplicate_run_ids_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unique"):
            analyze_runs([JUnitRun("r", ()), JUnitRun("r", ())])


class TestRendering(unittest.TestCase):
    HISTORIES = {
        "ok": "P P P P",
        "regressed": "P P F F",
        "broken_b": "F F F F",
        "broken_a": "F F F F",
        "less_flaky": "P P F P",
        "flaky_one_failure": "S P F P",
        "flaky_two_failures": "P F P F",
        "ignored": "S S S S",
    }
    RANKED = [
        "flaky_two_failures",
        "flaky_one_failure",
        "less_flaky",
        "broken_a",
        "broken_b",
        "regressed",
        "ok",
    ]

    def test_json_is_ranked_and_exact(self) -> None:
        text = render_json(analyze(**self.HISTORIES))
        payload = json.loads(text)
        self.assertEqual([test["id"] for test in payload["tests"]], self.RANKED)
        self.assertEqual([test["rank"] for test in payload["tests"]], list(range(1, 8)))
        self.assertEqual(
            payload["counts"],
            {"flaky": 3, "newly_regressed": 1, "stable_fail": 2, "stable_pass": 1},
        )
        self.assertEqual(payload["never_executed"], ["ignored"])
        self.assertEqual(payload["runs"], ["run-0", "run-1", "run-2", "run-3"])
        self.assertEqual(
            payload["tests"][1],
            {
                "classification": "flaky",
                "executed": 3,
                "failed": 1,
                "flakiness": 1.0,
                "flakiness_exact": "1",
                "id": "flaky_one_failure",
                "outcomes": ["skipped", "passed", "failed", "passed"],
                "p95_duration_s": None,
                "pass_rate": 2 / 3,
                "pass_rate_exact": "2/3",
                "passed": 2,
                "rank": 2,
                "skipped": 1,
            },
        )
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_output_does_not_depend_on_case_order(self) -> None:
        forward = analyze(**self.HISTORIES)
        backward = analyze(**dict(reversed(self.HISTORIES.items())))
        self.assertEqual(render_json(forward), render_json(backward))
        self.assertEqual(render_markdown(forward), render_markdown(backward))

    def test_markdown_table(self) -> None:
        report = analyze_runs(
            [
                JUnitRun("1", (CaseResult("a", "passed", 0.5), CaseResult("s", "skipped"))),
                JUnitRun("2", (CaseResult("a", "failed", 1.25), CaseResult("b", "passed"))),
                JUnitRun("3", (CaseResult("a", "passed", 0.75),)),
            ]
        )
        self.assertEqual(
            render_markdown(report),
            "# Test flakiness triage\n"
            "\n"
            "Runs: 3; flaky: 1, newly_regressed: 0, stable_fail: 0, stable_pass: 1\n"
            "\n"
            "| Rank | Test | Classification | Flakiness | Failures | Skipped | Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| 1 | `a` | flaky | 100.00% | 1 | 0 | 2/3 (66.67%) | 1.250 |\n"
            "| 2 | `b` | stable_pass | 0.00% | 0 | 0 | 1/1 (100.00%) | - |\n"
            "\n"
            "## Never executed\n"
            "\n"
            "- `s`\n",
        )

    def test_markdown_ranking(self) -> None:
        text = render_markdown(analyze(**self.HISTORIES))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "`" in line]
        self.assertEqual([row.split("`")[1] for row in rows], self.RANKED)

    def test_markdown_escapes_test_names(self) -> None:
        report = analyze_runs([JUnitRun("r", (CaseResult("a|b\n`c`", "failed"),))])
        self.assertIn("| 1 | `` a\\|b `c` `` | stable_fail |", render_markdown(report))

    def test_empty_report(self) -> None:
        report = analyze_runs([])
        self.assertIn("No executed tests.\n", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


if __name__ == "__main__":
    unittest.main()
