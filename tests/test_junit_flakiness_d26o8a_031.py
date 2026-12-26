import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_031 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JUnitFlakinessError,
    analyze_documents,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome="pass", time="0.1"):
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases):
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        doc = _run(
            _case("a"),
            _case("b", "fail", "1.5"),
            _case("c", "error"),
            _case("d", "skip"),
        )
        self.assertEqual(
            parse_junit_xml(doc),
            [
                CaseResult("pkg.T.a", PASSED, 0.1),
                CaseResult("pkg.T.b", FAILED, 1.5),
                CaseResult("pkg.T.c", FAILED, 0.1),
                CaseResult("pkg.T.d", SKIPPED, 0.1),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self):
        doc = b'<?xml version="1.0"?><testsuite><testcase name="x"/></testsuite>'
        self.assertEqual(parse_junit_xml(doc), [CaseResult("x", PASSED, 0.0)])

    def test_retries_within_a_run_keep_worst_outcome(self):
        doc = _run(_case("a", "fail", "1"), _case("a", "pass", "2"))
        self.assertEqual(parse_junit_xml(doc), [CaseResult("pkg.T.a", FAILED, 3.0)])

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(_run()), [])

    def test_rejects_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE r [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><r>&b;</r>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self):
        for doc in [
            "<testsuites>",
            "<report/>",
            _run('<testcase classname="c"/>'),
            _run(_case("a", time="-1")),
            _run(_case("a", time="nan")),
            _run(_case("a", time="soon")),
            b"\xff\xfe",
        ]:
            with self.subTest(doc=doc):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(doc)


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self):
        self.report = analyze_documents(
            [
                _run(
                    _case("steady", time="1"),
                    _case("broken", "fail"),
                    _case("flip", "pass"),
                    _case("regress", "pass"),
                    _case("recovered", "fail"),
                    _case("ignored", "skip"),
                    _case("gappy", "pass"),
                ),
                _run(
                    _case("steady", time="2"),
                    _case("broken", "fail"),
                    _case("flip", "fail"),
                    _case("regress", "pass"),
                    _case("recovered", "pass"),
                    _case("ignored", "skip"),
                    _case("gappy", "skip"),
                ),
                _run(
                    _case("steady", time="3"),
                    _case("broken", "error"),
                    _case("flip", "pass"),
                    _case("regress", "fail"),
                    _case("recovered", "pass"),
                    _case("gappy", "fail"),
                ),
            ]
        )
        self.by_id = {t.test_id.removeprefix("pkg.T."): t for t in self.report.tests}

    def test_multi_run_transitions(self):
        classes = {name: t.classification for name, t in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "steady": "stable_pass",
                "broken": "stable_fail",
                "flip": "flaky",
                "regress": "newly_regressed",
                "recovered": "flaky",
                "gappy": "newly_regressed",
            },
        )
        self.assertEqual(self.by_id["flip"].flips, 2)
        self.assertEqual(self.by_id["recovered"].flips, 1)

    def test_exact_pass_rates(self):
        self.assertEqual(self.by_id["flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(self.by_id["broken"].pass_rate, 0)
        self.assertEqual(self.by_id["gappy"].pass_rate, Fraction(1, 2))

    def test_skipped_runs_are_not_executions(self):
        gappy = self.by_id["gappy"]
        self.assertEqual((gappy.passes, gappy.failures, gappy.skips), (1, 1, 1))
        self.assertEqual(gappy.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(self.report.skipped_only, ("pkg.T.ignored",))
        self.assertNotIn("ignored", self.by_id)

    def test_absent_runs_are_recorded_in_history(self):
        report = analyze_documents([_run(), _run(_case("new", "fail"))])
        (test,) = report.tests
        self.assertEqual(test.history, ("absent", FAILED))
        self.assertEqual(test.classification, "stable_fail")

    def test_duration_p95_uses_nearest_rank(self):
        self.assertEqual(self.by_id["steady"].duration_p95, 3.0)
        runs = [_run(_case("t", time=str(n))) for n in range(1, 21)]
        (test,) = analyze_documents(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_ranked_by_flips_then_failures_then_id(self):
        order = [t.test_id.removeprefix("pkg.T.") for t in self.report.tests]
        self.assertEqual(
            order, ["flip", "gappy", "recovered", "regress", "broken", "steady"]
        )

    def test_no_runs(self):
        report = analyze_documents([])
        self.assertEqual((report.run_count, report.tests), (0, ()))


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.docs = [
            _run(_case("a|b", "pass"), _case("ok"), _case("dead", "fail")),
            _run(_case("a|b", "fail"), _case("ok"), _case("dead", "fail")),
        ]

    def test_json_is_deterministic_and_sorted(self):
        rendered = render_json(analyze_documents(self.docs))
        self.assertEqual(rendered, render_json(analyze_documents(self.docs)))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["counts"],
            {"flaky": 0, "newly_regressed": 1, "stable_fail": 1, "stable_pass": 1},
        )
        self.assertEqual(
            [t["test_id"] for t in payload["tests"]],
            ["pkg.T.a|b", "pkg.T.dead", "pkg.T.ok"],
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["history"], ["passed", "failed"])
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_triage_table(self):
        markdown = render_markdown(analyze_documents(self.docs))
        self.assertEqual(
            markdown,
            "# Flaky test triage\n"
            "\n"
            "Runs analyzed: 2. flaky: 0, newly_regressed: 1, stable_fail: 1, "
            "stable_pass: 1, skipped_only: 0.\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flips "
            "| p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | pkg.T.a\\|b | newly_regressed | 1/2 (50.00%) | 1 | 1 "
            "| 0.100 | P F |\n"
            "| 2 | pkg.T.dead | stable_fail | 0/2 (0.00%) | 2 | 0 "
            "| 0.100 | F F |\n",
        )

    def test_markdown_without_failures(self):
        markdown = render_markdown(analyze_documents([_run(_case("ok"))]))
        self.assertTrue(markdown.endswith("No failing or flaky tests.\n"))


if __name__ == "__main__":
    unittest.main()
