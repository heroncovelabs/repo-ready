import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_a01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _case(name: str, outcome: str = PASSED, time: str = "1.0") -> str:
    inner = {PASSED: "", FAILED: '<failure message="boom"/>', SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{inner}</testcase>'


def _runs(*per_run: dict[str, str]) -> list[list[TestResult]]:
    return [
        [TestResult(test_id, outcome, 1.0) for test_id, outcome in run.items()]
        for run in per_run
    ]


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = _report(
            _case("ok", PASSED, "0.5"),
            _case("bad", FAILED, "2"),
            _case("skip", SKIPPED),
            '<testcase classname="pkg.mod" name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.mod::ok", PASSED, 0.5),
                TestResult("pkg.mod::bad", FAILED, 2.0),
                TestResult("pkg.mod::skip", SKIPPED, 1.0),
                TestResult("pkg.mod::err", FAILED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="0.1"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", PASSED, 0.1)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"/>'), [])

    def test_rejects_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]>'
            "<testsuites><testsuite><testcase name='&a;'/></testsuite></testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<! ENTITY a "x"><testsuites/>',
            '<!DOCTYPE x [<!ENTITY a "aaaa">]><testsuites/>'.encode(),
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_malformed_input_fails_closed(self) -> None:
        for payload in (
            "<testsuites><testcase",
            "<report/>",
            '<testsuite><testcase name="t" time="soon"/></testsuite>',
            "<testsuite><testcase/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class ClassifyRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = _runs(
            {"pass": PASSED, "fail": FAILED, "regress": PASSED, "flap": PASSED, "fixed": FAILED},
            {"pass": PASSED, "fail": FAILED, "regress": PASSED, "flap": FAILED, "fixed": PASSED},
            {"pass": PASSED, "fail": FAILED, "regress": FAILED, "flap": PASSED, "fixed": PASSED},
            {"pass": PASSED, "fail": FAILED, "regress": FAILED, "flap": FAILED, "fixed": PASSED},
        )
        by_id = {record.test_id: record for record in classify_runs(runs)}
        self.assertEqual(by_id["pass"].classification, STABLE_PASS)
        self.assertEqual(by_id["fail"].classification, STABLE_FAIL)
        self.assertEqual(by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(by_id["flap"].classification, FLAKY)
        self.assertEqual(by_id["fixed"].classification, FLAKY)
        self.assertEqual(by_id["flap"].flips, 3)
        self.assertEqual(by_id["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["fail"].pass_rate, Fraction(0))

    def test_flaky_after_regression_recovers(self) -> None:
        runs = _runs({"t": PASSED}, {"t": FAILED}, {"t": PASSED})
        [record] = classify_runs(runs)
        self.assertEqual(record.classification, FLAKY)
        self.assertEqual(record.pass_rate, Fraction(2, 3))

    def test_skipped_runs_excluded_from_rates(self) -> None:
        runs = _runs(
            {"t": PASSED, "never": SKIPPED},
            {"t": SKIPPED, "never": SKIPPED},
            {"t": FAILED},
        )
        [record] = classify_runs(runs)
        self.assertEqual(record.test_id, "t")
        self.assertEqual(record.history, (PASSED, SKIPPED, FAILED))
        self.assertEqual(record.skips, 1)
        self.assertEqual(record.pass_rate, Fraction(1, 2))
        self.assertEqual(record.classification, NEWLY_REGRESSED)

    def test_missing_from_run_is_ignored_and_duplicates_take_worst(self) -> None:
        runs = [
            [TestResult("t", PASSED, 1.0), TestResult("t", FAILED, 2.0)],
            [],
            [TestResult("t", PASSED, 3.0)],
        ]
        [record] = classify_runs(runs)
        self.assertEqual(record.history, (FAILED, PASSED))
        self.assertEqual(record.classification, FLAKY)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(20, 0, -1)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        [record] = classify_runs(runs)
        self.assertEqual(record.duration_p95_s, 19.0)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), [])
        self.assertEqual(classify_runs([parse_junit_xml("<testsuites/>")]), [])

    def test_ranked_by_flips_then_failures_then_id(self) -> None:
        runs = _runs(
            {"b": FAILED, "a": FAILED, "c": PASSED, "z": PASSED},
            {"b": FAILED, "a": FAILED, "c": FAILED, "z": FAILED},
            {"b": FAILED, "a": PASSED, "c": PASSED, "z": PASSED},
        )
        order = [record.test_id for record in classify_runs(runs)]
        self.assertEqual(order, ["c", "z", "a", "b"])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        reports = [
            _report(_case("ok"), _case("flap", PASSED, "0.25")),
            _report(_case("ok"), _case("flap", FAILED, "0.5")),
            _report(_case("ok"), _case("flap", PASSED, "0.75")),
        ]
        self.records = classify_runs([parse_junit_xml(report) for report in reports])

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.records)
        reordered = [
            _report(_case("flap", PASSED, "0.25"), _case("ok")),
            _report(_case("flap", FAILED, "0.5"), _case("ok")),
            _report(_case("flap", PASSED, "0.75"), _case("ok")),
        ]
        self.assertEqual(
            rendered, render_json(classify_runs([parse_junit_xml(r) for r in reordered]))
        )
        payload = json.loads(rendered)
        self.assertEqual([t["test_id"] for t in payload["tests"]], ["pkg.mod::flap", "pkg.mod::ok"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95_s": 0.75,
                "failures": 1,
                "flips": 2,
                "history": [PASSED, FAILED, PASSED],
                "passes": 2,
                "pass_rate": "2/3",
                "skips": 0,
                "test_id": "pkg.mod::flap",
            },
        )
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(self.records),
            "| Rank | Test | Classification | Pass rate | Failures | Flips | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.mod::flap` | flaky | 2/3 (66.7%) | 1 | 2 | 0.750 |\n"
            "| 2 | `pkg.mod::ok` | stable_pass | 1/1 (100.0%) | 0 | 0 | 1.000 |\n",
        )

    def test_markdown_escapes_pipes_and_handles_empty(self) -> None:
        [record] = classify_runs([[TestResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown([record]))
        self.assertIn("_no executed tests_", render_markdown([]))


if __name__ == "__main__":
    unittest.main()
