import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_131 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    """Build a JUnit report from ``"id:outcome:time"`` specs."""
    body = []
    for spec in cases:
        name, outcome, time = spec.split(":")
        child = {"pass": "", "fail": "<failure/>", "error": "<error/>", "skip": "<skipped/>"}[
            outcome
        ]
        body.append(f'<testcase classname="pkg" name="{name}" time="{time}">{child}</testcase>')
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="unit">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


class ParseJunitRunTest(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        run = parse_junit_run(junit("a:pass:0.5", "b:fail:1", "c:error:2", "d:skip:0"))
        self.assertEqual(
            run,
            {
                "pkg.a": CaseResult("passed", 0.5),
                "pkg.b": CaseResult("failed", 1.0),
                "pkg.c": CaseResult("failed", 2.0),
                "pkg.d": CaseResult("skipped", 0.0),
            },
        )

    def test_bare_testsuite_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), {"t": CaseResult("passed", 0.0)})

    def test_repeated_id_keeps_worst_outcome(self) -> None:
        run = parse_junit_run(junit("a:pass:1", "a:fail:2"))
        self.assertEqual(run, {"pkg.a": CaseResult("failed", 3.0)})

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run("  \n"), {})
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), {})

    def test_rejects_doctype_and_entity(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_bad_input(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run('<testsuite><testcase name="t" time="-1"/></testsuite>')
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            junit("stable:pass:1", "broken:fail:1", "flip:pass:1", "regress:pass:1", "skip:skip:0"),
            junit("stable:pass:2", "broken:fail:1", "flip:fail:1", "regress:pass:1", "skip:skip:0"),
            junit("stable:pass:3", "broken:fail:1", "flip:pass:1", "regress:fail:4"),
            junit("stable:pass:4", "broken:fail:1", "flip:fail:9", "regress:fail:1"),
        ]
        self.report = classify_runs(self.runs)
        self.by_id = {test.identifier: test for test in self.report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.by_id["pkg.stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["pkg.flip"].classification, FLAKY)
        self.assertEqual(self.by_id["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["pkg.flip"].transitions, 3)
        self.assertEqual(self.by_id["pkg.flip"].flakiness, Fraction(1))
        self.assertEqual(self.by_id["pkg.regress"].transitions, 1)
        self.assertEqual(self.by_id["pkg.regress"].flakiness, Fraction(1, 3))

    def test_exact_pass_rates_and_p95(self) -> None:
        self.assertEqual(self.by_id["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.by_id["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 4.0)
        self.assertEqual(self.by_id["pkg.flip"].duration_p95, 9.0)

    def test_recovered_after_failure_is_flaky(self) -> None:
        report = classify_runs([junit("t:fail:1"), junit("t:pass:1")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_runs_are_not_counted(self) -> None:
        self.assertEqual(self.report.never_executed, ("pkg.skip",))
        self.assertNotIn("pkg.skip", self.by_id)
        report = classify_runs([junit("t:pass:1"), junit("t:skip:0"), junit("t:fail:2")])
        test = report.tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passes, test.failures, test.skips), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.outcomes, ("passed", "skipped", "failed"))

    def test_missing_from_run(self) -> None:
        report = classify_runs([junit("a:pass:1"), junit("b:pass:1"), junit("a:pass:1")])
        by_id = {test.identifier: test for test in report.tests}
        self.assertEqual(by_id["pkg.a"].outcomes, ("passed", "-", "passed"))
        self.assertEqual(by_id["pkg.b"].passes, 1)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            ["pkg.flip", "pkg.regress", "pkg.broken", "pkg.stable"],
        )

    def test_empty_suites(self) -> None:
        report = classify_runs(["<testsuites/>", '<testsuite name="empty"/>'])
        self.assertEqual((report.tests, report.never_executed, report.run_count), ((), (), 2))
        self.assertEqual(classify_runs([]).run_count, 0)
        self.assertIn("_no executed tests_", render_markdown(report))


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [junit("a:pass:0.1", "b:pass:1", "c:skip:0"), junit("a:fail:0.2", "b:pass:1")]

    def test_json_is_deterministic_and_sorted(self) -> None:
        output = render_json(classify_runs(self.runs))
        self.assertEqual(output, render_json(classify_runs(list(self.runs))))
        payload = json.loads(output)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["never_executed"], ["pkg.c"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.2,
                "failures": 1,
                "flakiness": "1/1",
                "id": "pkg.a",
                "outcomes": ["passed", "failed"],
                "pass_rate": "1/2",
                "passes": 1,
                "skips": 0,
                "transitions": 1,
            },
        )
        self.assertEqual(payload["tests"][1]["id"], "pkg.b")

    def test_markdown_table(self) -> None:
        output = render_markdown(classify_runs(self.runs))
        self.assertEqual(
            output,
            "# Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Flakiness | Failures | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.a | newly_regressed | 1/2 | 1/1 | 1 | 0.200 |\n"
            "| 2 | pkg.b | stable_pass | 1/1 | 0/1 | 0 | 1.000 |\n"
            "\n"
            "Never executed (skipped in every run):\n"
            "\n"
            "- pkg.c\n",
        )

    def test_markdown_escapes_pipes(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        self.assertIn("| a\\|b |", render_markdown(classify_runs([xml])))


if __name__ == "__main__":
    unittest.main()
