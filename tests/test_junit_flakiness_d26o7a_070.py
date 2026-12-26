import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_070 import (
    FAILED,
    PASSED,
    SKIPPED,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    child = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{child}</testcase>'


def _classify(*runs: str):
    return classify_runs([parse_junit_xml(run) for run in runs])


class TestParse(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            _report(
                _case("b", FAILED, "1.5"),
                _case("a"),
                '<testcase name="c"><error/></testcase>',
                _case("d", SKIPPED),
            )
        )
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration) for r in results],
            [
                ("c", FAILED, 0.0),
                ("pkg.T::a", PASSED, 0.1),
                ("pkg.T::b", FAILED, 1.5),
                ("pkg.T::d", SKIPPED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b'<testsuite><testcase name="x" time="2"/></testsuite>')
        self.assertEqual([(r.test_id, r.outcome) for r in results], [("x", PASSED)])

    def test_duplicate_case_in_run_keeps_worst_outcome(self) -> None:
        results = parse_junit_xml(_report(_case("a"), _case("a", FAILED), _case("a", SKIPPED)))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!-- c --><!doctype testsuites><testsuites/>',
            b'<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuites>&b;</testsuites>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_invalid_documents(self) -> None:
        payloads = [
            "<testsuites>",
            "<html/>",
            "<testsuites><testcase/></testsuites>",
            '<testsuites><testcase name="a" time="-1"/></testsuites>',
            '<testsuites><testcase name="a" time="nan"/></testsuites>',
            "<testsuites/>".encode("utf-16"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _classify(
            _report(_case("steady"), _case("broken", FAILED), _case("regress"), _case("flip")),
            _report(_case("steady"), _case("broken", FAILED), _case("regress"), _case("flip", FAILED)),
            _report(_case("steady"), _case("broken", FAILED), _case("regress", FAILED), _case("flip")),
            _report(_case("steady"), _case("broken", FAILED), _case("regress", FAILED), _case("flip")),
        )
        by_id = {t.test_id: t for t in report.tests}
        self.assertEqual(report.run_count, 4)
        self.assertEqual(by_id["pkg.T::steady"].category, "stable_pass")
        self.assertEqual(by_id["pkg.T::broken"].category, "stable_fail")
        self.assertEqual(by_id["pkg.T::regress"].category, "newly_regressed")
        self.assertEqual(by_id["pkg.T::flip"].category, "flaky")
        self.assertEqual(by_id["pkg.T::flip"].pass_rate, Fraction(3, 4))
        self.assertEqual(by_id["pkg.T::flip"].flakiness, Fraction(2, 3))
        self.assertEqual(by_id["pkg.T::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(
            [t.test_id for t in report.tests],
            ["pkg.T::flip", "pkg.T::regress", "pkg.T::broken", "pkg.T::steady"],
        )

    def test_fixed_after_failing_is_flaky(self) -> None:
        report = _classify(_report(_case("a", FAILED)), _report(_case("a")))
        self.assertEqual(report.tests[0].category, "flaky")

    def test_skipped_runs_are_ignored(self) -> None:
        report = _classify(
            _report(_case("a"), _case("only_skipped", SKIPPED)),
            _report(_case("a", SKIPPED, "9"), _case("only_skipped", SKIPPED)),
            _report(_case("a", FAILED)),
        )
        self.assertEqual([t.test_id for t in report.tests], ["pkg.T::a"])
        test = report.tests[0]
        self.assertEqual(test.category, "newly_regressed")
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.duration_p95, 0.1)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report(_case("a", time=str(t))) for t in range(1, 21)]
        self.assertEqual(_classify(*runs).tests[0].duration_p95, 19.0)
        runs = [_report(_case("a", time=str(t))) for t in (3, 1, 2)]
        self.assertEqual(_classify(*runs).tests[0].duration_p95, 3.0)

    def test_ties_rank_by_failure_count_then_id(self) -> None:
        report = _classify(
            _report(_case("z", FAILED), _case("y"), _case("x")),
            _report(_case("z", FAILED), _case("y"), _case("x")),
        )
        self.assertEqual([t.test_id for t in report.tests], ["pkg.T::z", "pkg.T::x", "pkg.T::y"])

    def test_empty_inputs(self) -> None:
        self.assertEqual(classify_runs([]).tests, ())
        report = _classify("<testsuites/>", '<testsuite name="e"/>')
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.report = _classify(
            _report(_case("ok"), _case("fl|p", time="0.25")),
            _report(_case("ok"), _case("fl|p", FAILED, "0.5")),
            _report(_case("ok"), _case("fl|p")),
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.report)
        self.assertEqual(rendered, render_json(self.report))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {"flaky": 1, "newly_regressed": 0, "stable_fail": 0, "stable_pass": 1},
        )
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            payload["tests"][0],
            {
                "category": "flaky",
                "duration_p95": 0.5,
                "failed": 1,
                "flakiness": 1.0,
                "outcomes": ["passed", "failed", "passed"],
                "pass_rate": 0.6667,
                "passed": 2,
                "skipped": 0,
                "test_id": "pkg.T::fl|p",
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.report),
            "| Rank | Test | Category | Flakiness | Failures | Pass rate | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | pkg.T::fl\\|p | flaky | 1.0000 | 1 | 66.67% | 0.500 |\n"
            "| 2 | pkg.T::ok | stable_pass | 0.0000 | 0 | 100.00% | 0.100 |\n",
        )


if __name__ == "__main__":
    unittest.main()
