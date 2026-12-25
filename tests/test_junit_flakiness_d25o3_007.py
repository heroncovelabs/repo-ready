import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_007 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], durations: dict[str, str] | None = None) -> str:
    """Build a JUnit report where each case name maps to an outcome."""
    durations = durations or {}
    body = []
    for name, outcome in cases.items():
        child = {
            PASSED: "",
            FAILED: '<failure message="boom">trace</failure>',
            SKIPPED: "<skipped/>",
            "error": '<error message="crash"/>',
        }[outcome]
        time = durations.get(name, "0.5")
        body.append(f'<testcase classname="pkg.mod" name="{name}" time="{time}">{child}</testcase>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="suite">{"".join(body)}</testsuite></testsuites>'
    )


def _classify(*runs: dict[str, str]):
    return classify_runs([parse_junit_xml(_report(run)) for run in runs])


def _by_id(report):
    return {test.test_id: test for test in report.tests}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            {"a": PASSED, "b": FAILED, "c": SKIPPED, "d": "error"},
            {"a": "1.25"},
        )
        results = parse_junit_xml(xml.encode("utf-8"))
        self.assertEqual(
            results,
            [
                TestCaseResult("pkg.mod::a", PASSED, 1.25),
                TestCaseResult("pkg.mod::b", FAILED, 0.5),
                TestCaseResult("pkg.mod::c", SKIPPED, 0.5),
                TestCaseResult("pkg.mod::d", FAILED, 0.5),
            ],
        )

    def test_single_testsuite_root_and_missing_classname(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(results, [TestCaseResult("t", PASSED, 0.0)])

    def test_rerun_within_a_run_keeps_worst_outcome(self) -> None:
        xml = (
            '<testsuite><testcase name="t" time="1"><failure/></testcase>'
            '<testcase name="t" time="2"/></testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("t", FAILED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            b'<!DOCTYPE x [<!ENTITY e SYSTEM "http://example.invalid/">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_non_utf8_bytes(self) -> None:
        payload = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE x><testsuites/>'
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload.encode("utf-16"))

    def test_rejects_malformed_xml_and_bad_input(self) -> None:
        payloads = (
            "<testsuites>",
            "<html/>",
            '<testsuite><testcase name="t" time="x"/></testsuite>',
            '<testsuite><testcase name="t" time="-1"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
        )
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)
        with self.assertRaises(TypeError):
            parse_junit_xml(42)  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _classify(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED, "fixed": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": FAILED, "fixed": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED, "fixed": PASSED},
        )
        tests = _by_id(report)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(tests["pkg.mod::steady"].status, STABLE_PASS)
        self.assertEqual(tests["pkg.mod::broken"].status, STABLE_FAIL)
        self.assertEqual(tests["pkg.mod::regress"].status, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.mod::flip"].status, FLAKY)
        self.assertEqual(tests["pkg.mod::fixed"].status, FLAKY)

        flip = tests["pkg.mod::flip"]
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.flips, 2)
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(tests["pkg.mod::regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.mod::broken"].pass_rate, Fraction(0))

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = _classify(
            {"steady": PASSED, "broken": FAILED, "regress": PASSED, "flip": PASSED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": FAILED},
            {"steady": PASSED, "broken": FAILED, "regress": FAILED, "flip": PASSED},
        )
        self.assertEqual(
            [test.test_id for test in report.tests],
            ["pkg.mod::flip", "pkg.mod::regress", "pkg.mod::broken", "pkg.mod::steady"],
        )

    def test_skipped_runs_are_ignored_and_all_skipped_listed(self) -> None:
        report = _classify(
            {"t": PASSED, "never": SKIPPED},
            {"t": SKIPPED, "never": SKIPPED},
            {"t": FAILED, "never": SKIPPED},
        )
        tests = _by_id(report)
        self.assertEqual(report.skipped_only, ("pkg.mod::never",))
        self.assertNotIn("pkg.mod::never", tests)
        t = tests["pkg.mod::t"]
        self.assertEqual(t.status, NEWLY_REGRESSED)
        self.assertEqual(t.skips, 1)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.history, (PASSED, SKIPPED, FAILED))

    def test_absent_runs_are_recorded(self) -> None:
        report = _classify({"a": PASSED}, {"a": PASSED, "b": PASSED}, {"a": PASSED})
        self.assertEqual(_by_id(report)["pkg.mod::b"].history, ("absent", PASSED, "absent"))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [TestCaseResult("t", PASSED, float(value))] for value in range(1, 21)
        ] + [[TestCaseResult("t", SKIPPED, 999.0)]]
        self.assertEqual(classify_runs(runs).tests[0].duration_p95, 19.0)
        single = classify_runs([[TestCaseResult("t", PASSED, 0.25)]])
        self.assertEqual(single.tests[0].duration_p95, 0.25)

    def test_duplicate_ids_in_raw_run_are_rejected(self) -> None:
        run = [TestCaseResult("t", PASSED, 0.0), TestCaseResult("t", FAILED, 0.0)]
        with self.assertRaises(ValueError):
            classify_runs([run])

    def test_empty_inputs(self) -> None:
        for runs in ([], [[]], [parse_junit_xml("<testsuites/>")]):
            with self.subTest(runs=runs):
                report = classify_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped_only, ())


class RenderTests(unittest.TestCase):
    def _report(self):
        return _classify(
            {"flip": PASSED, "ok": PASSED, "skip": SKIPPED},
            {"flip": FAILED, "ok": PASSED, "skip": SKIPPED},
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self._report())
        self.assertEqual(text, render_json(self._report()))
        document = json.loads(text)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(document["run_count"], 2)
        self.assertEqual(document["skipped_only"], ["pkg.mod::skip"])
        first = document["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::flip")
        self.assertEqual(first["status"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness"], "1/1")
        self.assertEqual(first["duration_p95"], 0.5)

    def test_markdown_table(self) -> None:
        text = render_markdown(self._report())
        self.assertEqual(
            text,
            "## Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Status | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.mod::flip` | newly_regressed | 50.00% | 1 | 1 | 0.500 |\n"
            "| 2 | `pkg.mod::ok` | stable_pass | 100.00% | 0 | 0 | 0.500 |\n"
            "\n"
            "Skipped in every run:\n"
            "\n"
            "- `pkg.mod::skip`\n",
        )

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        report = classify_runs([[TestCaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))
        empty = render_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", empty)


if __name__ == "__main__":
    unittest.main()
