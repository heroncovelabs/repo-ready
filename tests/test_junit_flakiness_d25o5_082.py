import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_082 import (
    CaseResult,
    FlakinessReport,
    TestFlakiness,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

BODIES = {"P": "", "F": "<failure>token=hunter2</failure>", "E": "<error/>", "S": "<skipped/>"}


def case(name: str, outcome: str, time: str = "1") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}">{BODIES[outcome]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def analyze(outcomes: str) -> TestFlakiness:
    """Analyze one test with one outcome per run; ``-`` means absent."""
    report = analyze_runs(
        suite() if outcome == "-" else suite(case("t", outcome)) for outcome in outcomes
    )
    (test,) = report.tests
    return test


class TestParse(unittest.TestCase):
    def test_statuses_durations_and_nesting(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?><testsuites><testsuite><testsuite>'
            + case("a", "P", "0.25")
            + case("b", "F", "1,234.5")
            + case("c", "E", "")
            + case("d", "S", "0")
            + '</testsuite><testcase name="bare"/></testsuite></testsuites>'
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("C.a", "passed", 0.25),
                CaseResult("C.b", "failed", 1234.5),
                CaseResult("C.c", "failed", None),
                CaseResult("C.d", "skipped", 0.0),
                CaseResult("bare", "passed", None),
            ),
        )

    def test_single_suite_root_namespace_and_bom(self) -> None:
        xml = '\ufeff<testsuite xmlns="urn:x"><testcase name="n"><failure/></testcase></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (CaseResult("n", "failed", None),))

    def test_empty_suites(self) -> None:
        for xml in ("<testsuites/>", "<testsuite/>", suite()):
            self.assertEqual(parse_junit_xml(xml), ())

    def test_doctype_and_entities_are_rejected(self) -> None:
        body = '<testsuite><testcase name="&x;"/></testsuite>'
        payloads = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>' + body,
            '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY x "&a;&a;">]>' + body,
            '<?xml version="1.0"?>\n<!-- c --><?pi?>\n<!DOCTYPE testsuite><testsuite/>',
            '\ufeff<!DOCTYPE t SYSTEM "http://example.invalid/t.dtd"><testsuite/>',
            '\ufeff\ufeff<!DOCTYPE t [<!ENTITY x "y">]>' + body,
            "<!-- c -->" * 5000 + "<!DOCTYPE t><testsuite/>",
            '<!ENTITY x "y">' + body,
        )
        for payload in payloads:
            with self.subTest(payload=payload[:60]):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_undefined_entity_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml('<testsuite><testcase name="&x;"/></testsuite>')

    def test_declaration_text_in_cdata_or_comment_is_allowed(self) -> None:
        xml = (
            "<!-- <!DOCTYPE t> --><testsuite><testcase name='n'><system-out>"
            "<![CDATA[<!DOCTYPE html><!ENTITY x 'y'>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), (CaseResult("n", "passed", None),))

    def test_invalid_reports_are_rejected_without_content(self) -> None:
        for xml in (
            "",
            "hunter2",
            "<testsuite>",
            "<hunter2/>",
            "<testsuite><testcase classname='hunter2'/></testsuite>",
            "<testsuite name='hunter2\ud800'/>",
            *(suite(case("a", "P", time)) for time in ("hunter2", "-1", "nan", "inf", "1,2")),
        ):
            with self.subTest(xml=ascii(xml)):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_xml(xml)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuite/>")  # type: ignore[arg-type]


class TestAnalyze(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        for outcomes, expected in {
            "P": "stable_pass",
            "PPP": "stable_pass",
            "F": "stable_fail",
            "FEF": "stable_fail",
            "PF": "newly_regressed",
            "PPFE": "newly_regressed",
            "FP": "flaky",
            "PFP": "flaky",
            "FPF": "flaky",
            "PFPF": "flaky",
            "SP-": "stable_pass",
            "-FS": "stable_fail",
            "PS-FS": "newly_regressed",
            "FSP": "flaky",
        }.items():
            with self.subTest(outcomes=outcomes):
                self.assertEqual(analyze(outcomes).classification, expected)

    def test_order_of_runs_matters(self) -> None:
        self.assertNotEqual(analyze("PF").classification, analyze("FP").classification)

    def test_counts_exact_rates_and_history(self) -> None:
        test = analyze("PSF-PP")
        self.assertEqual((test.passed, test.failed, test.skipped), (3, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(3, 4))
        self.assertEqual(test.flakiness, Fraction(2, 3))
        self.assertEqual(
            test.history, ("passed", "skipped", "failed", "absent", "passed", "passed")
        )
        self.assertEqual(analyze("PFF").pass_rate, Fraction(1, 3))
        self.assertEqual(analyze("PFF").flakiness, 0)

    def test_mixed_results_within_one_run_are_flaky(self) -> None:
        for outcomes in ("PF", "FP"):
            report = analyze_runs([suite(*(case("t", outcome) for outcome in outcomes))])
            self.assertEqual(report.tests[0].classification, "flaky")
            self.assertEqual(report.tests[0].history, ("mixed",))
            self.assertEqual(report.tests[0].flakiness, 1)

    def test_duration_p95_is_nearest_rank(self) -> None:
        def p95(count: int) -> float | None:
            runs = [suite(case("t", "P", str(n))) for n in range(count, 0, -1)]
            return analyze_runs(runs).tests[0].duration_p95_s

        self.assertEqual([p95(n) for n in (1, 2, 19, 20, 21, 100)], [1, 2, 19, 19, 20, 95])

    def test_duration_p95_ignores_skipped_and_missing(self) -> None:
        runs = [suite(case("t", "P", "2")), suite(case("t", "S", "99")), suite(case("t", "F", ""))]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95_s, 2.0)
        self.assertIsNone(analyze_runs(runs[2:]).tests[0].duration_p95_s)

    def test_only_skipped_tests_are_not_classified(self) -> None:
        report = analyze_runs([suite(case("b", "S"), case("a", "S")), suite(case("b", "S"))])
        self.assertEqual(report, FlakinessReport(2, (), ("C.a", "C.b")))

    def test_empty_inputs(self) -> None:
        self.assertEqual(analyze_runs([]), FlakinessReport(0, (), ()))
        self.assertEqual(analyze_runs([suite(), "<testsuites/>"]), FlakinessReport(2, (), ()))

    def test_bad_run_fails_the_analysis(self) -> None:
        with self.assertRaisesRegex(ValueError, "^run 2: .*DOCTYPE"):
            analyze_runs([suite(), "<!DOCTYPE t><testsuite/>"])
        with self.assertRaises(TypeError):
            analyze_runs(suite())


class TestRender(unittest.TestCase):
    # Test name to outcome per run, in expected rank order.
    OUTCOMES = {
        "alternating": "PFPF",  # flakiness 1, 2 failures
        "blip": "PPFP",  # flakiness 2/3, 1 failure
        "recovered_a": "FFFP",  # flakiness 1/3, 3 failures
        "recovered_b": "FFPP",  # flakiness 1/3, 2 failures
        "broken": "FFFF",
        "regressed": "PPPF",
        "ok_a": "PPPP",
        "ok_b": "PPPP",
        "never": "SSSS",
    }

    def report(self, reverse: bool = False) -> FlakinessReport:
        items = sorted(self.OUTCOMES.items(), reverse=reverse)
        return analyze_runs(
            suite(*(case(name, outcomes[run]) for name, outcomes in items)) for run in range(4)
        )

    def test_json_is_ranked_and_sorted(self) -> None:
        text = render_json(self.report())
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            [test["identifier"] for test in data["tests"]],
            [f"C.{name}" for name in self.OUTCOMES if name != "never"],
        )
        self.assertEqual(data["never_executed"], ["C.never"])
        self.assertEqual(data["run_count"], 4)
        self.assertEqual(
            data["summary"],
            {"flaky": 4, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 2},
        )
        self.assertEqual(
            data["tests"][1],
            {
                "identifier": "C.blip",
                "classification": "flaky",
                "passed": 3,
                "failed": 1,
                "skipped": 0,
                "pass_rate": 0.75,
                "pass_rate_exact": "3/4",
                "flakiness": 2 / 3,
                "flakiness_exact": "2/3",
                "duration_p95_s": 1.0,
                "history": ["passed", "passed", "failed", "passed"],
            },
        )

    def test_output_does_not_depend_on_document_order(self) -> None:
        for render in (render_json, render_markdown):
            self.assertEqual(render(self.report()), render(self.report(reverse=True)))
            self.assertNotIn("hunter2", render(self.report()))

    def test_markdown_tables(self) -> None:
        report = analyze_runs(
            [
                suite(case("good", "P"), case("bad", "P", "0.5"), case("off", "S")),
                suite(case("good", "P"), case("bad", "F", "0.25")),
                suite(case("good", "P"), case("bad", "P", "")),
            ]
        )
        self.assertEqual(
            render_markdown(report),
            """\
# Test flakiness report

Runs analyzed: 3

| Classification | Tests |
| --- | ---: |
| flaky | 1 |
| newly_regressed | 0 |
| stable_fail | 0 |
| stable_pass | 1 |

## Triage

| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | C.bad | flaky | 1/1 (100.00%) | 1 | 2/3 (66.67%) | 0.500 |
| 2 | C.good | stable_pass | 0/1 (0.00%) | 0 | 1/1 (100.00%) | 1.000 |

## Never executed

- C.off
""",
        )

    def test_markdown_escapes_identifiers(self) -> None:
        xml = '<testsuite><testcase name="a|b&#10;&lt;i&gt; `c`"/></testsuite>'
        self.assertIn(
            "| 1 | a\\|b &lt;i&gt; \\`c\\` | stable_pass |", render_markdown(analyze_runs([xml]))
        )

    def test_empty_report(self) -> None:
        report = analyze_runs([])
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


if __name__ == "__main__":
    unittest.main()
