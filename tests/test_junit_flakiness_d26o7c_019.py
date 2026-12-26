import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_019 import (
    FlakinessRecord,
    FlakinessReport,
    classify_runs,
    parse_junit_run,
    parse_junit_runs,
    render_json,
    render_markdown,
)

CHILDREN = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def suite(body: str) -> str:
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str, time: str = "1") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}">{CHILDREN[outcome]}</testcase>'


def report_for(**histories: str) -> FlakinessReport:
    """Build a report from one letter per run: P, F, E, S, or - for missing."""
    length = max(map(len, histories.values()))
    reports = []
    for index in range(length):
        body = "".join(
            case(name, history[index])
            for name, history in histories.items()
            if history[index] != "-"
        )
        reports.append((f"run-{index}", suite(body)))
    return classify_runs(parse_junit_runs(reports))


def record_for(history: str) -> FlakinessRecord:
    (record,) = report_for(t=history).tests
    return record


def record_from(*bodies: str) -> FlakinessRecord:
    runs = parse_junit_runs((str(i), suite(body)) for i, body in enumerate(bodies))
    (record,) = classify_runs(runs).tests
    return record


class TestParsing(unittest.TestCase):
    def test_nested_suites_namespaces_and_identifiers(self) -> None:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<j:testsuites xmlns:j="urn:j"><j:testsuite name="outer">'
            '<j:testcase classname="C" name="a" time="0.5"/>'
            '<j:testsuite name="inner"><j:testcase name="b"><j:error/></j:testcase></j:testsuite>'
            '<j:testcase name="c"><j:skipped/></j:testcase>'
            "</j:testsuite></j:testsuites>"
        )
        cases = parse_junit_run("r", xml).cases
        self.assertEqual(
            [(c.identifier, c.outcomes, c.duration_s) for c in cases],
            [
                ("C.a", ("passed",), 0.5),
                ("inner.b", ("failed",), None),
                ("outer.c", ("skipped",), None),
            ],
        )

    def test_single_testsuite_root_and_byte_order_mark(self) -> None:
        run = parse_junit_run("r", "\ufeff<testsuite><testcase/></testsuite>")
        self.assertEqual(run.cases[0].identifier, "<unnamed>")

    def test_durations(self) -> None:
        for text, expected in (
            ("1,234.5", 1234.5),
            ("1e-05", 0.00001),
            ("0", 0.0),
            ("1,5", None),
            ("-1", None),
            ("nan", None),
            ("inf", None),
            ("fast", None),
            ("", None),
        ):
            with self.subTest(text=text):
                run = parse_junit_run("r", suite(case("t", "P", text)))
                self.assertEqual(run.cases[0].duration_s, expected)

    def test_doctype_and_entity_payloads_are_rejected(self) -> None:
        body = "<testsuite><testcase name='&x;'/></testsuite>"
        for prolog in (
            "<!DOCTYPE testsuite>",
            '<!DOCTYPE t [<!ENTITY x "boom">]>',
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>',
            '<!DOCTYPE t [<!ENTITY % p SYSTEM "http://localhost/x.dtd"> %p;]>',
            '<?xml version="1.0"?>\n<!-- a --><?pi b?>\n<!-- > --><!DOCTYPE t>',
            '\ufeff<!DOCTYPE t [<!ENTITY a "aa"><!ENTITY x "&a;&a;">]>',
            '\ufeff\ufeff<!DOCTYPE t [<!ENTITY x "boom">]>',
            '<!ENTITY x "boom">',
            "<!doctype t>",
        ):
            with self.subTest(prolog=prolog):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run("r", prolog + body)

    def test_one_rejected_report_fails_the_whole_set(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_runs([("1", suite("")), ("2", "<!DOCTYPE t><testsuite/>")])

    def test_undeclared_entity_and_malformed_xml_are_rejected(self) -> None:
        for text in ("", "<testsuite>", "hunter2", "<!-- hunter2", "<testsuite>&x;</testsuite>"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, "malformed JUnit XML") as ctx:
                    parse_junit_run("r", text)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_doctype_text_in_captured_output_is_allowed(self) -> None:
        body = "<testcase name='t'><system-out><![CDATA[<!DOCTYPE html>]]></system-out></testcase>"
        run = parse_junit_run("r", "<!-- <!DOCTYPE x> -->" + suite(body))
        self.assertEqual(run.cases[0].outcomes, ("passed",))

    def test_many_prolog_comments_are_handled(self) -> None:
        run = parse_junit_run("r", "<!--a-->" * 5000 + "<testsuite/>")
        self.assertEqual(run.cases, ())

    def test_invalid_arguments(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("r", "<html/>")
        with self.assertRaises(ValueError):
            parse_junit_run(" ", "<testsuite/>")
        with self.assertRaises(TypeError):
            parse_junit_run("r", b"<testsuite/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_junit_run(1, "<testsuite/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        for history, expected in (
            ("P", "stable_pass"),
            ("PPP", "stable_pass"),
            ("F", "stable_fail"),
            ("FEF", "stable_fail"),
            ("PF", "newly_regressed"),
            ("PPFF", "newly_regressed"),
            ("FP", "flaky"),
            ("PFP", "flaky"),
            ("FPF", "flaky"),
            ("PFPF", "flaky"),
            ("SPS", "stable_pass"),
            ("PSF-", "newly_regressed"),
            ("PF-SP", "flaky"),
        ):
            with self.subTest(history=history):
                self.assertEqual(record_for(history).classification, expected)

    def test_run_order_matters(self) -> None:
        runs = parse_junit_runs([("old", suite(case("t", "P"))), ("new", suite(case("t", "F")))])
        self.assertEqual(classify_runs(runs).tests[0].classification, "newly_regressed")
        self.assertEqual(classify_runs(reversed(runs)).tests[0].classification, "flaky")

    def test_exact_pass_rate_flakiness_and_history(self) -> None:
        record = record_for("PFS-P")
        self.assertEqual(record.pass_rate, Fraction(2, 3))
        self.assertEqual(record.flakiness, Fraction(1))
        self.assertEqual((record.passed, record.failed, record.skipped), (2, 1, 1))
        self.assertEqual(record.history, ("passed", "failed", "skipped", "missing", "passed"))
        self.assertEqual(record_for("PPFP").flakiness, Fraction(2, 3))
        self.assertEqual(record_for("PF").flakiness, 0)

    def test_mixed_outcomes_within_one_run_are_flaky(self) -> None:
        record = record_from(case("t", "P"), case("t", "P") + case("t", "F"))
        self.assertEqual(record.classification, "flaky")
        self.assertEqual(record.history, ("passed", "mixed"))
        self.assertEqual(record.pass_rate, Fraction(2, 3))

    def test_surefire_reruns(self) -> None:
        flaky = record_from('<testcase name="t"><flakyFailure/><flakyError/></testcase>')
        self.assertEqual((flaky.classification, flaky.passed, flaky.failed), ("flaky", 1, 2))
        failed = record_from('<testcase name="t"><failure/><rerunFailure/></testcase>')
        self.assertEqual((failed.classification, failed.passed, failed.failed), ("stable_fail", 0, 2))

    def test_duration_p95(self) -> None:
        def p95(*times: str) -> float | None:
            return record_from(*(case("t", "P", time) for time in times)).duration_p95_s

        self.assertEqual(p95("0.3"), 0.3)
        self.assertEqual(p95("0.2", "0.1"), 0.195)
        self.assertEqual(p95(*(str(n) for n in range(21, 0, -1))), 20.0)
        self.assertEqual(p95("2", ""), 2.0)
        self.assertIsNone(p95(""))

    def test_skipped_durations_are_ignored(self) -> None:
        record = record_from(case("t", "P", "1"), case("t", "S", "99"))
        self.assertEqual(record.duration_p95_s, 1.0)

    def test_always_skipped_tests_are_not_classified(self) -> None:
        report = report_for(b="SS", a="S-", ok="PP")
        self.assertEqual([test.identifier for test in report.tests], ["C.ok"])
        self.assertEqual(report.never_executed, ("C.a", "C.b"))

    def test_empty_suites_and_no_runs(self) -> None:
        runs = parse_junit_runs([("1", "<testsuites/>"), ("2", "<testsuite/>"), ("3", suite(""))])
        report = classify_runs(runs)
        self.assertEqual(report, FlakinessReport(("1", "2", "3"), (), ()))
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(classify_runs([]), FlakinessReport((), (), ()))

    def test_empty_run_between_executed_runs(self) -> None:
        record = record_from(case("t", "P"), "", case("t", "F"))
        self.assertEqual(record.history, ("passed", "missing", "failed"))
        self.assertEqual(record.classification, "newly_regressed")

    def test_duplicate_run_ids_are_rejected(self) -> None:
        run = parse_junit_run("r", suite(""))
        with self.assertRaisesRegex(ValueError, "unique"):
            classify_runs([run, run])


class TestRendering(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_identifier(self) -> None:
        report = report_for(
            ok="PPPP", regressed="PPPF", broken="FFFF", b="PFPF", a="PFPF", mild="PPFP", worse="FFPF"
        )
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["C.a", "C.b", "C.worse", "C.mild", "C.broken", "C.regressed", "C.ok"],
        )

    def test_output_is_independent_of_document_order(self) -> None:
        first = report_for(a="PF", b="FP", c="SS", d="SS")
        second = report_for(d="SS", c="SS", b="FP", a="PF")
        self.assertEqual(render_json(first), render_json(second))
        self.assertEqual(render_markdown(first), render_markdown(second))

    def test_json(self) -> None:
        text = render_json(report_for(t="PFP", skip="SSS"))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(
            data,
            {
                "runs": ["run-0", "run-1", "run-2"],
                "totals": {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 0},
                "tests": [
                    {
                        "identifier": "C.t",
                        "classification": "flaky",
                        "executed": 3,
                        "passed": 2,
                        "failed": 1,
                        "skipped": 0,
                        "pass_rate": 2 / 3,
                        "pass_rate_exact": "2/3",
                        "flakiness": 1.0,
                        "flakiness_exact": "1/1",
                        "duration_p95_s": 1.0,
                        "history": ["passed", "failed", "passed"],
                    }
                ],
                "never_executed": ["C.skip"],
            },
        )

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(report_for(ok="PPP", t="PFP", skip="SSS")),
            "# Flaky test triage\n"
            "\n"
            "Runs analyzed: 3\n"
            "\n"
            "| Classification | Tests |\n"
            "| --- | ---: |\n"
            "| flaky | 1 |\n"
            "| newly_regressed | 0 |\n"
            "| stable_fail | 0 |\n"
            "| stable_pass | 1 |\n"
            "\n"
            "## Ranked tests\n"
            "\n"
            "| Rank | Test | Classification | Flakiness | Failures | Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `C.t` | flaky | 100.00% | 1 | 2/3 (66.67%) | 1.000 |\n"
            "| 2 | `C.ok` | stable_pass | 0.00% | 0 | 3/3 (100.00%) | 1.000 |\n"
            "\n"
            "## Never executed\n"
            "\n"
            "| Test |\n"
            "| --- |\n"
            "| `C.skip` |\n",
        )

    def test_markdown_escapes_identifiers(self) -> None:
        report = classify_runs([parse_junit_run("r", suite(case("a|b&#10;`c`", "P", "")))])
        self.assertIn("| 1 | `` C.a\\|b `c` `` | stable_pass |", render_markdown(report))
        self.assertIn("| n/a |", render_markdown(report))

    def test_failure_text_is_not_emitted(self) -> None:
        body = '<testcase name="t"><failure message="token=hunter2">hunter2</failure></testcase>'
        report = classify_runs([parse_junit_run("r", suite(body))])
        self.assertNotIn("hunter2", render_json(report) + render_markdown(report))


if __name__ == "__main__":
    unittest.main()
