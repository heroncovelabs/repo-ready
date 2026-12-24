import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_225 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestObservation,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'>token=hunter2</failure>",
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases: str) -> str:
    return f'<testsuites><testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml_text = _report(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED, "1.25"),
            _case("skip", SKIPPED, "0"),
            '<testcase classname="pkg" name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml_text),
            (
                TestObservation("pkg.ok", PASSED, 0.5),
                TestObservation("pkg.bad", FAILED, 1.25),
                TestObservation("pkg.skip", SKIPPED, 0.0),
                TestObservation("pkg.err", FAILED, 0.0),
            ),
        )

    def test_accepts_bare_testsuite_root_and_namespaces(self) -> None:
        xml_text = (
            '<testsuite xmlns="urn:x"><testcase name="t" time="2"/></testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml_text), (TestObservation("t", PASSED, 2.0),))

    def test_empty_suites_yield_no_observations(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite tests="0"></testsuite>'), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites><testcase name='&x;'/></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- c --><!ENTITY x 'y'></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for bad in ["", "<testsuites>", "<html/>", _report(_case("t", PASSED, "-1"))]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(bad)
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites>hunter2")
        self.assertNotIn("hunter2", str(ctx.exception))


class ClassifyRunsTests(unittest.TestCase):
    def _by_id(self, runs: list[list[str]]) -> dict:
        report = analyze_junit_runs([_report(*run) for run in runs])
        return {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        tests = self._by_id(
            [
                [_case("a", PASSED), _case("b", FAILED), _case("c", PASSED), _case("d", FAILED)],
                [_case("a", PASSED), _case("b", FAILED), _case("c", FAILED), _case("d", PASSED)],
                [_case("a", PASSED), _case("b", FAILED), _case("c", FAILED), _case("d", PASSED)],
            ]
        )
        self.assertEqual(tests["pkg.a"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.c"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.d"].classification, FLAKY)
        self.assertEqual(tests["pkg.c"].pass_rate, Fraction(1, 3))
        self.assertEqual(tests["pkg.d"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.c"].flakiness, Fraction(1, 2))

    def test_fail_then_pass_then_fail_is_flaky(self) -> None:
        tests = self._by_id(
            [[_case("t", PASSED)], [_case("t", FAILED)], [_case("t", PASSED)], [_case("t", FAILED)]]
        )
        self.assertEqual(tests["pkg.t"].classification, FLAKY)
        self.assertEqual(tests["pkg.t"].flakiness, Fraction(1))

    def test_skipped_runs_are_excluded(self) -> None:
        report = analyze_junit_runs(
            [
                _report(_case("t", PASSED), _case("s", SKIPPED)),
                _report(_case("t", SKIPPED), _case("s", SKIPPED)),
                _report(_case("t", FAILED)),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.identifier, "pkg.t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.always_skipped, ("pkg.s",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestObservation("t", PASSED, float(i))] for i in range(1, 21)]
        runs.append([TestObservation("t", SKIPPED, 999.0)])
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertEqual(len(render_markdown(report).splitlines()), 2)


class RenderTests(unittest.TestCase):
    RUNS = [
        _report(_case("stable", PASSED), _case("broken", FAILED), _case("flip", PASSED)),
        _report(_case("stable", PASSED), _case("broken", FAILED), _case("flip", FAILED)),
        _report(_case("stable", PASSED), _case("broken", FAILED), _case("flip", PASSED)),
    ]

    def test_ranked_by_flakiness_then_failures(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.broken", "pkg.stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(first, render_json(analyze_junit_runs(self.RUNS)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 0.1,
                "failed": 1,
                "flakiness": "1/1",
                "identifier": "pkg.flip",
                "pass_rate": "2/3",
                "passed": 2,
                "rank": 1,
                "skipped": 0,
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.RUNS)).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | pkg.flip | flaky | 66.67% (2/3) | 2 | 1 | 0 | 1/1 | 0.100 |"
        )
        self.assertEqual(len(lines), 5)
        self.assertNotIn("hunter2", "\n".join(lines))

    def test_markdown_escapes_pipes_and_lists_skipped(self) -> None:
        report = classify_runs(
            [[TestObservation("a|b", PASSED, 0.0), TestObservation("s", SKIPPED, 0.0)]]
        )
        text = render_markdown(report)
        self.assertIn("| a\\|b |", text)
        self.assertTrue(text.endswith("Always skipped: s\n"))


if __name__ == "__main__":
    unittest.main()
