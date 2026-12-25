import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_063 import (
    CaseResult,
    FlakinessRecord,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

CHILDREN = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def case(name: str, outcome: str, time: str = "1") -> str:
    return f"<testcase classname='C' name='{name}' time='{time}'>{CHILDREN[outcome]}</testcase>"


def record_for(history: str) -> FlakinessRecord:
    """Analyze a single test with one outcome letter per run ("-" is absent)."""
    runs = [suite() if letter == "-" else suite(case("t", letter)) for letter in history]
    (record,) = analyze_junit_runs(runs).tests
    return record


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_durations_and_document_order(self) -> None:
        xml = suite(
            case("z", "P", "0.25"),
            case("f", "F", "1,234.5"),
            case("e", "E", "bad"),
            case("s", "S", "0"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("C::z", "passed", 0.25),
                CaseResult("C::f", "failed", 1234.5),
                CaseResult("C::e", "failed", None),
                CaseResult("C::s", "skipped", 0.0),
            ),
        )

    def test_unusable_durations_are_none(self) -> None:
        for time in ("", "nan", "inf", "-1", "1e999", "1_0", "1,5"):
            with self.subTest(time=time):
                self.assertIsNone(parse_junit_run(suite(case("t", "P", time)))[0].duration_s)

    def test_nested_namespaced_suites_name_classless_tests(self) -> None:
        xml = (
            "<testsuite xmlns='urn:x' name='outer'>"
            "<testsuite name='inner'><testcase name='a'/></testsuite>"
            "<testsuite><testcase name='b'><skipped/><failure/></testcase></testsuite>"
            "</testsuite>"
        )
        self.assertEqual(
            parse_junit_run(xml),
            (CaseResult("inner::a", "passed"), CaseResult("outer::b", "failed")),
        )

    def test_empty_suites(self) -> None:
        for xml in ("<testsuites/>", "<testsuite tests='0'/>", suite()):
            self.assertEqual(parse_junit_run(xml), ())

    def test_doctype_and_entity_payloads_are_rejected(self) -> None:
        body = "<testsuite><testcase name='&x;'/></testsuite>"
        payloads = (
            f"<!DOCTYPE t [<!ENTITY x SYSTEM 'file:///etc/passwd'>]>{body}",
            f"<!DOCTYPE t [<!ENTITY a 'aa'><!ENTITY x '&a;&a;'>]>{body}",
            "<!DOCTYPE testsuite><testsuite/>",
            f"\ufeff<?xml version='1.0'?>\n<!-- > --><?pi?>\n<!DOCTYPE t>{body}",
            f"<!ENTITY x 'y'>{body}",
            f"<!doctype t>{body}",
        )
        for xml in payloads:
            with self.subTest(xml=xml):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(xml)

    def test_undeclared_entity_and_misplaced_doctype_are_rejected(self) -> None:
        for xml in (
            "<testsuite><testcase name='&x;'/></testsuite>",
            "<testsuite><!DOCTYPE t></testsuite>",
        ):
            with self.assertRaisesRegex(ValueError, "malformed"):
                parse_junit_run(xml)

    def test_many_prolog_comments_are_scanned_quickly(self) -> None:
        xml = "<!-- c -->" * 5000
        self.assertEqual(parse_junit_run(xml + "<testsuite/>"), ())
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml + "<!DOCTYPE t><testsuite/>")

    def test_doctype_text_in_cdata_is_allowed(self) -> None:
        xml = (
            "<testsuite><testcase name='a'><system-out>"
            "<![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("a", "passed"),))

    def test_invalid_documents_raise_without_content(self) -> None:
        for xml in (
            "",
            "hunter2",
            "<testsuite>hunter2",
            "<hunter2/>",
            "<testsuite><testcase classname='hunter2'/></testsuite>",
            "<testsuite name='hunter2\ud800'/>",
            "<!-- hunter2",
        ):
            with self.subTest(xml=ascii(xml)):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(xml)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        expected = {
            "P": "stable_pass",
            "PPP": "stable_pass",
            "F": "stable_fail",
            "FEF": "stable_fail",
            "PF": "newly_regressed",
            "PPFF": "newly_regressed",
            "FP": "flaky",
            "PFP": "flaky",
            "FPF": "flaky",
            "PFPFF": "flaky",
            # Skips and absences are not executions.
            "PSP": "stable_pass",
            "SF-F": "stable_fail",
            "PS-F": "newly_regressed",
            "PSFSP": "flaky",
        }
        for history, classification in expected.items():
            with self.subTest(history=history):
                self.assertEqual(record_for(history).classification, classification)

    def test_run_order_matters(self) -> None:
        runs = [suite(case("t", "P")), suite(case("t", "F"))]
        self.assertEqual(
            analyze_junit_runs(runs).tests[0].classification, "newly_regressed"
        )
        self.assertEqual(
            analyze_junit_runs(runs[::-1]).tests[0].classification, "flaky"
        )

    def test_exact_counts_and_rates(self) -> None:
        record = record_for("PFSP-")
        self.assertEqual(
            (record.executions, record.passes, record.failures, record.skips),
            (3, 2, 1, 1),
        )
        self.assertEqual(record.pass_rate, Fraction(2, 3))
        self.assertEqual(record.flakiness, Fraction(1))
        self.assertEqual(
            record.history, ("passed", "failed", "skipped", "passed", "absent")
        )
        self.assertEqual(record_for("PPF").flakiness, 0)

    def test_mixed_outcomes_within_one_run_are_flaky(self) -> None:
        report = analyze_junit_runs([suite(case("t", "P"), case("t", "F"))])
        self.assertEqual(report.tests[0].classification, "flaky")
        self.assertEqual(report.tests[0].history, ("mixed",))
        self.assertEqual(report.tests[0].pass_rate, Fraction(1, 2))

    def test_duration_p95(self) -> None:
        def p95(*durations: float | None) -> float | None:
            runs = [[CaseResult("t", "passed", value)] for value in durations]
            return classify_runs(runs).tests[0].duration_p95_s

        self.assertEqual(p95(*map(float, range(21, 0, -1))), 20.0)
        self.assertEqual(p95(3.0, 1.0), 2.9)
        self.assertEqual(p95(4.0, None), 4.0)
        self.assertIsNone(p95(None))

    def test_skipped_durations_are_ignored(self) -> None:
        runs = [suite(case("t", "P", "2")), suite(case("t", "S", "99"))]
        self.assertEqual(analyze_junit_runs(runs).tests[0].duration_p95_s, 2.0)

    def test_always_skipped_tests_are_not_classified(self) -> None:
        report = analyze_junit_runs([suite(case("b", "S"), case("a", "S"))] * 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_executed, ("C::a", "C::b"))

    def test_empty_runs(self) -> None:
        for runs in ([], [suite(), "<testsuites/>"]):
            report = analyze_junit_runs(runs)
            self.assertEqual(
                (report.run_count, report.tests, report.not_executed), (len(runs), (), ())
            )

    def test_one_bad_run_fails_the_analysis(self) -> None:
        with self.assertRaisesRegex(ValueError, "^run 2: .*DOCTYPE"):
            analyze_junit_runs([suite(), "<!DOCTYPE t><testsuite/>"])

    def test_invalid_runs_type(self) -> None:
        for runs in ("<testsuite/>", None):
            with self.assertRaises(TypeError):
                analyze_junit_runs(runs)  # type: ignore[arg-type]


class TestRendering(unittest.TestCase):
    HISTORIES = {
        "pass": "PPPPP",
        "broken": "FFFFF",
        "regressed": "PPPFF",
        "flaky_low": "PFPPP",
        "flaky_many": "PFFFP",
        "flaky_high": "PFPFP",
        "b_flaky_low": "PFPPP",
        "skipped": "SSSSS",
    }
    RANKED = [
        "C::flaky_high",
        "C::flaky_many",
        "C::b_flaky_low",
        "C::flaky_low",
        "C::broken",
        "C::regressed",
        "C::pass",
    ]

    def runs(self, names: list[str]) -> list[str]:
        return [
            suite(*(case(name, self.HISTORIES[name][index]) for name in names))
            for index in range(5)
        ]

    def test_json_is_ranked_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.runs(list(self.HISTORIES))))
        payload = json.loads(text)
        self.assertEqual([test["identifier"] for test in payload["tests"]], self.RANKED)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["not_executed"], ["C::skipped"])
        self.assertEqual(payload["run_count"], 5)
        self.assertEqual(
            payload["summary"],
            {"flaky": 4, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 1},
        )
        self.assertEqual(
            payload["tests"][0],
            {
                "identifier": "C::flaky_high",
                "classification": "flaky",
                "executions": 5,
                "passes": 3,
                "failures": 2,
                "skips": 0,
                "pass_rate": 0.6,
                "pass_rate_exact": "3/5",
                "flakiness": 1.0,
                "flakiness_exact": "1",
                "duration_p95_s": 1.0,
                "history": ["passed", "failed", "passed", "failed", "passed"],
            },
        )

    def test_output_is_independent_of_order_within_runs(self) -> None:
        names = list(self.HISTORIES)
        first = analyze_junit_runs(self.runs(names))
        second = analyze_junit_runs(self.runs(names[::-1]))
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_markdown_table(self) -> None:
        runs = [
            suite(case("a", "P"), case("b", "P"), case("skip", "S")),
            suite(case("a", "P"), case("b", "F")),
            suite(case("a", "P", ""), case("b", "P")),
        ]
        self.assertEqual(
            render_markdown(analyze_junit_runs(runs)),
            "# Flaky test triage\n"
            "\n"
            "Runs analyzed: 3\n"
            "\n"
            "flaky: 1, newly_regressed: 0, stable_fail: 0, stable_pass: 1\n"
            "\n"
            "| Rank | Test | Classification | Flakiness | Failures | Skips "
            "| Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
            "| 1 | `C::b` | flaky | 100.00% | 1 | 0 | 2/3 (66.67%) | 1.000 |\n"
            "| 2 | `C::a` | stable_pass | 0.00% | 0 | 0 | 3/3 (100.00%) | 1.000 |\n"
            "\n"
            "## Not executed\n"
            "\n"
            "- `C::skip`\n",
        )

    def test_markdown_rank_order(self) -> None:
        text = render_markdown(analyze_junit_runs(self.runs(list(self.HISTORIES))))
        positions = [text.index(f"`{name}`") for name in self.RANKED]
        self.assertEqual(positions, sorted(positions))

    def test_markdown_escapes_identifiers_and_missing_duration(self) -> None:
        text = render_markdown(classify_runs([[CaseResult("a|b\n`c`", "passed")]]))
        self.assertIn("| 1 | `` a\\|b `c` `` | stable_pass |", text)
        self.assertIn("| n/a |", text)

    def test_empty_report(self) -> None:
        report = analyze_junit_runs([suite()])
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


if __name__ == "__main__":
    unittest.main()
