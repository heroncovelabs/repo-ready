import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_019 import (
    CaseAttempt,
    JUnitParseError,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

STATUSES = {"P": "passed", "F": "failed", "S": "skipped"}


def runs_for(**histories: str) -> list[list[CaseAttempt]]:
    """Build runs from histories such as ``"P F PF -"`` (one word per run)."""
    split = {name: history.split() for name, history in histories.items()}
    count = max(len(words) for words in split.values())
    return [
        [
            CaseAttempt(name, STATUSES[symbol], None)
            for name, words in split.items()
            for symbol in words[index]
            if symbol != "-"
        ]
        for index in range(count)
    ]


def classify(history: str):
    return classify_runs(runs_for(t=history)).tests[0]


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


class TestParsing(unittest.TestCase):
    def test_outcomes_durations_and_order(self) -> None:
        attempts = parse_junit_run(
            suite(
                "<testcase classname='C' name='z' time='0.5'/>",
                "<testcase classname='C' name='f' time='1,234.5'><failure>x</failure></testcase>",
                "<testcase classname='C' name='e'><error/></testcase>",
                "<testcase classname='C' name='s' time=''><skipped/></testcase>",
            )
        )
        self.assertEqual(
            attempts,
            (
                CaseAttempt("C.z", "passed", 0.5),
                CaseAttempt("C.f", "failed", 1234.5),
                CaseAttempt("C.e", "failed", None),
                CaseAttempt("C.s", "skipped", None),
            ),
        )

    def test_nested_namespaced_suites_and_suite_name_fallback(self) -> None:
        attempts = parse_junit_run(
            "<testsuite xmlns='urn:x' name='outer'><testsuite name='inner'>"
            "<testcase name='a'/></testsuite><testcase name='a'><failure/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(
            [(a.identifier, a.status) for a in attempts],
            [("inner.a", "passed"), ("outer.a", "failed")],
        )

    def test_empty_suites(self) -> None:
        for text in (
            "<testsuites/>",
            "<testsuite/>",
            "<testsuites><testsuite name='s' tests='0'/></testsuites>",
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_junit_run(text), ())

    def test_doctype_and_entities_are_rejected(self) -> None:
        payloads = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name='&x;'/></testsuite>",
            '<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY b "&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>",
            '<!DOCTYPE t [<!ENTITY % p SYSTEM "http://localhost/x"> %p;]><testsuite/>',
            "<?xml version='1.0'?><!-- c --><!DOCTYPE testsuite><testsuite/>",
            "<!DOCTYPE testsuite SYSTEM 'x.dtd'><testsuite/>",
        )
        for text in payloads:
            for document in (text, text.encode("utf-8"), text.encode("utf-16")):
                with self.subTest(document=document):
                    with self.assertRaises(UnsafeXMLError):
                        parse_junit_run(document)

    def test_entity_without_doctype_is_rejected(self) -> None:
        for text in (
            '<!ENTITY x "y"><testsuite/>',
            '<testsuite><!ENTITY x "y"></testsuite>',
            "<testsuite><testcase name='&x;'/></testsuite>",
        ):
            with self.subTest(text=text), self.assertRaises(JUnitParseError):
                parse_junit_run(text)

    def test_one_unsafe_run_fails_the_whole_analysis(self) -> None:
        with self.assertRaises(UnsafeXMLError):
            analyze_junit_runs(["<testsuite/>", "<!DOCTYPE testsuite><testsuite/>"])

    def test_doctype_text_in_cdata_is_allowed(self) -> None:
        text = suite(
            "<testcase name='a'><system-out><![CDATA[<!DOCTYPE html>]]></system-out></testcase>"
        )
        self.assertEqual(len(parse_junit_run(text)), 1)

    def test_invalid_documents(self) -> None:
        for document in (
            "",
            "<testsuite>",
            "<html/>",
            "<testsuite name='\ud800'/>",
            b"<?xml version='1.0' encoding='no-such'?><testsuite/>",
            suite("<testcase/>"),
            suite("<testcase name='a' time='1,5'/>"),
            suite("<testcase name='a' time='nan'/>"),
            suite("<testcase name='a' time='-1'/>"),
        ):
            with self.subTest(document=document), self.assertRaises(JUnitParseError):
                parse_junit_run(document)

    def test_errors_do_not_leak_content(self) -> None:
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_run("token=hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_wrong_types(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuite/>")


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        expected = {
            "P": "stable_pass",
            "P P P": "stable_pass",
            "F": "stable_fail",
            "F F": "stable_fail",
            "P F": "newly_regressed",
            "P P F F": "newly_regressed",
            "F P": "flaky",
            "P F P": "flaky",
            "F P F": "flaky",
            "P F P F": "flaky",
            "P PF": "flaky",
            "FP": "flaky",
            "S P - P": "stable_pass",
            "F S F": "stable_fail",
            "P S F -": "newly_regressed",
            "P S F P": "flaky",
            "S S": "skipped",
        }
        for history, classification in expected.items():
            with self.subTest(history=history):
                self.assertEqual(classify(history).classification, classification)

    def test_run_order_matters(self) -> None:
        good = suite("<testcase name='a'/>")
        bad = suite("<testcase name='a'><failure/></testcase>")
        self.assertEqual(
            analyze_junit_runs([good, bad]).tests[0].classification, "newly_regressed"
        )
        self.assertEqual(analyze_junit_runs([bad, good]).tests[0].classification, "flaky")

    def test_exact_rates_counts_and_history(self) -> None:
        test = classify("P F S P -")
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1))
        self.assertEqual(test.history, ("passed", "failed", "skipped", "passed", "missing"))
        self.assertEqual(classify("P PF").history, ("passed", "mixed"))
        self.assertEqual(classify("F F P").flakiness, Fraction(1, 2))
        self.assertEqual(classify("P F").flakiness, 0)

    def test_skipped_only_has_no_rate_or_duration(self) -> None:
        test = classify_runs([[CaseAttempt("t", "skipped", 9.0)]]).tests[0]
        self.assertIsNone(test.pass_rate)
        self.assertIsNone(test.duration_p95_s)

    def test_p95_is_nearest_rank_over_executed_attempts(self) -> None:
        def p95(count: int) -> float | None:
            runs = [[CaseAttempt("t", "passed", float(n))] for n in range(count, 0, -1)]
            runs.append([CaseAttempt("t", "skipped", 999.0)])
            return classify_runs(runs).tests[0].duration_p95_s

        self.assertEqual([p95(n) for n in (1, 19, 20, 21, 100)], [1.0, 19.0, 19.0, 20.0, 95.0])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = runs_for(
            ok="P P P P",
            broken="F F F F",
            regressed="P P F F",
            half_flaky="P F F P",
            very_flaky="P F P F",
            also_flaky="P F P F",
            ignored="S S S S",
        )
        self.report = classify_runs(self.runs)

    def test_ranking(self) -> None:
        ranked = [
            "also_flaky",
            "very_flaky",
            "half_flaky",
            "broken",
            "regressed",
            "ignored",
            "ok",
        ]
        self.assertEqual([test.identifier for test in self.report.tests], ranked)
        payload = json.loads(render_json(self.report))
        self.assertEqual([test["id"] for test in payload["tests"]], ranked)
        rows = [
            line.split("|")[2].strip(" `")
            for line in render_markdown(self.report).splitlines()
            if line.startswith("| ") and line[2].isdigit()
        ]
        self.assertEqual(rows, ranked)

    def test_failure_count_breaks_flakiness_ties(self) -> None:
        report = classify_runs(runs_for(a="P F P", b="F P F"))
        self.assertEqual([test.identifier for test in report.tests], ["b", "a"])

    def test_output_is_independent_of_case_order(self) -> None:
        shuffled = classify_runs([list(reversed(run)) for run in self.runs])
        self.assertEqual(render_json(shuffled), render_json(self.report))
        self.assertEqual(render_markdown(shuffled), render_markdown(self.report))

    def test_json_content(self) -> None:
        text = render_json(
            analyze_junit_runs(
                [
                    suite("<testcase classname='C' name='a' time='0.25'/>"),
                    suite("<testcase classname='C' name='a' time='1.5'><error/></testcase>"),
                    suite("<testcase classname='C' name='a' time='0.5'/>"),
                ]
            )
        )
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            payload,
            {
                "run_count": 3,
                "test_count": 1,
                "totals": {
                    "flaky": 1,
                    "newly_regressed": 0,
                    "stable_fail": 0,
                    "stable_pass": 0,
                    "skipped": 0,
                },
                "tests": [
                    {
                        "id": "C.a",
                        "classification": "flaky",
                        "passed": 2,
                        "failed": 1,
                        "skipped": 0,
                        "pass_rate": 2 / 3,
                        "pass_rate_exact": "2/3",
                        "flakiness": 1.0,
                        "flakiness_exact": "1",
                        "duration_p95_s": 1.5,
                        "history": ["passed", "failed", "passed"],
                    }
                ],
            },
        )

    def test_markdown_rows(self) -> None:
        lines = render_markdown(self.report).splitlines()
        self.assertIn(
            "| 3 | `half_flaky` | flaky | 66.67% | 2 | 50.00% (2/4) | n/a | `P F F P` |",
            lines,
        )
        self.assertIn("| 6 | `ignored` | skipped | 0.00% | 0 | n/a | n/a | `S S S S` |", lines)

    def test_markdown_escapes_untrusted_names(self) -> None:
        report = classify_runs([[CaseAttempt("t[a|b]\n`x`", "passed", None)]])
        self.assertIn("| 1 | `` t[a\\|b] `x` `` | stable_pass |", render_markdown(report))

    def test_empty_reports(self) -> None:
        for documents in ([], ["<testsuites/>", "<testsuite/>"]):
            with self.subTest(documents=documents):
                report = analyze_junit_runs(documents)
                payload = json.loads(render_json(report))
                self.assertEqual(payload["run_count"], len(documents))
                self.assertEqual(payload["tests"], [])
                self.assertIn("No test cases found.", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
