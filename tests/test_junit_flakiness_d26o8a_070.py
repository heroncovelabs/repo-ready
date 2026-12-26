import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_070 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome, time="0.1"):
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases):
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def _runs(*documents):
    return [
        parse_junit_xml(document, f"run-{index}")
        for index, document in enumerate(documents, start=1)
    ]


def _by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self):
        run = parse_junit_xml(
            _report(_case("a", PASSED, "1.5"), _case("b", FAILED), _case("c", SKIPPED)),
            "r1",
        )
        self.assertEqual(run.run_id, "r1")
        self.assertEqual(
            [(c.test_id, c.outcome, c.duration) for c in run.cases],
            [("pkg.a", PASSED, 1.5), ("pkg.b", FAILED, 0.1), ("pkg.c", SKIPPED, 0.1)],
        )

    def test_error_element_counts_as_failure(self):
        run = parse_junit_xml(
            '<testsuite><testcase name="x"><error/></testcase></testsuite>', "r1"
        )
        self.assertEqual(run.cases[0].test_id, "x")
        self.assertEqual(run.cases[0].outcome, FAILED)

    def test_empty_suites(self):
        self.assertEqual(parse_junit_xml("<testsuites/>", "r1").cases, ())
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>', "r1").cases,
            (),
        )

    def test_rejects_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "y">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<?xml version="1.0"?>\n<!doctype r><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload, "r1")

    def test_rejects_malformed_input(self):
        payloads = [
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name="a" time="-1"/></testsuite>',
            b"\xff\xfe<testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload, "r1")


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self):
        report = classify_runs(
            _runs(
                _report(_case("ok", PASSED), _case("bad", FAILED), _case("flip", PASSED),
                        _case("regress", PASSED), _case("fixed", FAILED)),
                _report(_case("ok", PASSED), _case("bad", FAILED), _case("flip", FAILED),
                        _case("regress", PASSED), _case("fixed", PASSED)),
                _report(_case("ok", PASSED), _case("bad", FAILED), _case("flip", PASSED),
                        _case("regress", FAILED), _case("fixed", PASSED)),
            )
        )
        tests = _by_id(report)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.flip"].flips, 2)
        self.assertEqual(tests["pkg.flip"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.regress"].history, (PASSED, PASSED, FAILED))
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.flip", "pkg.fixed", "pkg.regress", "pkg.bad", "pkg.ok"],
        )

    def test_skipped_and_absent_runs_are_ignored(self):
        report = classify_runs(
            _runs(
                _report(_case("a", PASSED), _case("never", SKIPPED)),
                _report(_case("a", SKIPPED), _case("never", SKIPPED)),
                _report(_case("never", SKIPPED)),
                _report(_case("a", PASSED)),
            )
        )
        test = _by_id(report)["pkg.a"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.history, (PASSED, SKIPPED, ABSENT, PASSED))
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_only, ("pkg.never",))

    def test_duration_p95_nearest_rank(self):
        documents = [_report(_case("t", PASSED, str(i))) for i in range(1, 21)]
        documents.append(_report(_case("t", SKIPPED, "999")))
        test = classify_runs(_runs(*documents)).tests[0]
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self):
        report = classify_runs(_runs("<testsuites/>", "<testsuites/>"))
        self.assertEqual(report.tests, ())
        self.assertIn("_No executed tests._", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(classify_runs([]).run_ids, ())

    def test_duplicate_run_ids_rejected(self):
        run = parse_junit_xml("<testsuites/>", "same")
        with self.assertRaises(ValueError):
            classify_runs([run, run])


class RenderTests(unittest.TestCase):
    def setUp(self):
        self.runs = _runs(
            _report(_case("a|b", PASSED, "0.5"), _case("z", FAILED)),
            _report(_case("a|b", FAILED, "1.25"), _case("z", FAILED)),
        )

    def test_json_is_deterministic_and_sorted(self):
        first = render_json(classify_runs(self.runs))
        self.assertEqual(first, render_json(classify_runs(list(self.runs))))
        payload = json.loads(first)
        self.assertEqual(first, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["runs"], ["run-1", "run-2"])
        self.assertEqual(
            payload["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        self.assertEqual(payload["tests"][0]["test_id"], "pkg.a|b")
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["duration_p95"], 1.25)
        self.assertEqual(payload["tests"][1]["rank"], 2)

    def test_markdown_table(self):
        markdown = render_markdown(classify_runs(self.runs))
        self.assertIn(
            "| 1 | pkg.a\\|b | newly_regressed | 1/2 | 1 | 1 | 1.250 |", markdown
        )
        self.assertIn("| 2 | pkg.z | stable_fail | 0/1 | 2 | 0 | 0.100 |", markdown)


if __name__ == "__main__":
    unittest.main()
