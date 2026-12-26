import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_094 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name, outcome, time="1.0"):
    body = {PASSED: "", FAILED: "<failure/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases):
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


class ParseJunitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self):
        xml = _run(
            _case("a", PASSED, "0.5"),
            _case("b", FAILED, "2"),
            '<testcase classname="pkg" name="c"><error/></testcase>',
            _case("d", SKIPPED, "0"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.a", PASSED, 0.5),
                CaseResult("pkg.b", FAILED, 2.0),
                CaseResult("pkg.c", FAILED, 0.0),
                CaseResult("pkg.d", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root_is_accepted(self):
        xml = "<testsuite>" + _case("a", PASSED) + "</testsuite>"
        self.assertEqual(parse_junit_xml(xml), (CaseResult("pkg.a", PASSED, 1.0),))

    def test_empty_suites_and_input_yield_no_results(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(_run()), ())

    def test_rejects_entity_payloads(self):
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_xml_and_bad_time(self):
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_xml("<testsuites><testsuite>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml(_run(_case("a", PASSED, "fast")))
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml(_run(_case("a", PASSED, "-1")))

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")


class ClassifyRunsTest(unittest.TestCase):
    def _classify(self, histories):
        runs = [
            _run(*(_case(name, outcomes[i]) for name, outcomes in histories.items()))
            for i in range(len(next(iter(histories.values()))))
        ]
        return {item.test_id: item for item in classify_junit_runs(runs)}

    def test_multi_run_transitions(self):
        report = self._classify(
            {
                "stable_ok": [PASSED, PASSED, PASSED],
                "stable_bad": [FAILED, FAILED, FAILED],
                "regressed": [PASSED, FAILED, FAILED],
                "recovered": [FAILED, PASSED, PASSED],
                "flapping": [PASSED, FAILED, PASSED],
            }
        )
        self.assertEqual(report["pkg.stable_ok"].classification, STABLE_PASS)
        self.assertEqual(report["pkg.stable_bad"].classification, STABLE_FAIL)
        self.assertEqual(report["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(report["pkg.recovered"].classification, FLAKY)
        self.assertEqual(report["pkg.flapping"].classification, FLAKY)
        self.assertEqual(report["pkg.flapping"].transitions, 2)
        self.assertEqual(report["pkg.flapping"].pass_rate, Fraction(2, 3))
        self.assertEqual(report["pkg.regressed"].pass_rate, Fraction(1, 3))

    def test_skipped_attempts_are_ignored(self):
        report = self._classify(
            {
                "skip_then_pass": [SKIPPED, PASSED, SKIPPED],
                "pass_skip_fail": [PASSED, SKIPPED, FAILED],
                "always_skipped": [SKIPPED, SKIPPED, SKIPPED],
            }
        )
        self.assertNotIn("pkg.always_skipped", report)
        item = report["pkg.skip_then_pass"]
        self.assertEqual(item.classification, STABLE_PASS)
        self.assertEqual((item.passed, item.failed, item.skipped), (1, 0, 2))
        self.assertEqual(item.pass_rate, Fraction(1))
        regressed = report["pkg.pass_skip_fail"]
        self.assertEqual(regressed.classification, NEWLY_REGRESSED)
        self.assertEqual(regressed.history, (PASSED, SKIPPED, FAILED))

    def test_empty_runs_produce_empty_report(self):
        self.assertEqual(classify_junit_runs([]), ())
        self.assertEqual(classify_junit_runs(["<testsuites/>", _run()]), ())

    def test_duration_p95_nearest_rank(self):
        runs = [_run(_case("t", PASSED, str(seconds))) for seconds in range(20, 0, -1)]
        runs.append(_run(_case("t", SKIPPED, "100")))
        (item,) = classify_junit_runs(runs)
        self.assertEqual(item.duration_p95, 19.0)

    def test_ranked_by_transitions_then_failures_then_id(self):
        report = classify_junit_runs(
            [
                _run(_case("b", FAILED), _case("a", FAILED), _case("c", PASSED), _case("f", PASSED)),
                _run(_case("b", FAILED), _case("a", FAILED), _case("c", FAILED), _case("f", FAILED)),
                _run(_case("b", FAILED), _case("a", FAILED), _case("c", FAILED), _case("f", PASSED)),
            ]
        )
        self.assertEqual(
            [item.test_id for item in report], ["pkg.f", "pkg.c", "pkg.a", "pkg.b"]
        )


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.report = classify_junit_runs(
            [
                _run(_case("x|y", PASSED, "0.25"), _case("ok", PASSED)),
                _run(_case("x|y", FAILED, "0.5"), _case("ok", PASSED)),
            ]
        )

    def test_json_is_sorted_and_deterministic(self):
        text = render_json(self.report)
        self.assertEqual(text, render_json(self.report))
        payload = json.loads(text)
        self.assertEqual([entry["test_id"] for entry in payload], ["pkg.x|y", "pkg.ok"])
        self.assertEqual(list(payload[0]), sorted(payload[0]))
        self.assertEqual(payload[0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(payload[0]["pass_rate"], "1/2")
        self.assertEqual(payload[0]["duration_p95"], 0.5)

    def test_markdown_table(self):
        self.assertEqual(
            render_markdown(self.report),
            "| Rank | Test | Classification | Transitions | Failed | Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.x\\|y | newly_regressed | 1 | 1 | 1/2 | 0.500 |\n"
            "| 2 | pkg.ok | stable_pass | 0 | 0 | 1/1 | 1.000 |\n",
        )


if __name__ == "__main__":
    unittest.main()
