import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_195 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitParseError,
    analyze_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name: str, outcome: str = "pass", time: float = 0.1) -> str:
    body = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def _report(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="suite">{"".join(cases)}</testsuite></testsuites>'
    )


def _by_id(analysis):
    return {record.test_id: record for record in analysis.records}


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            _report(
                _case("b", "fail", 1.5),
                _case("a", "pass", 0.25),
                _case("c", "error"),
                _case("d", "skip"),
            ).encode("utf-8")
        )
        self.assertEqual(
            [(r.test_id, r.status, r.duration) for r in results],
            [
                ("pkg.mod::a", PASSED, 0.25),
                ("pkg.mod::b", FAILED, 1.5),
                ("pkg.mod::c", FAILED, 0.1),
                ("pkg.mod::d", SKIPPED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_duplicate_cases(self) -> None:
        document = (
            "<testsuite>"
            + _case("x", "pass")
            + _case("x", "fail")
            + _case("y", "skip")
            + _case("y", "pass")
            + "</testsuite>"
        )
        statuses = {r.test_id: r.status for r in parse_junit_run(document)}
        self.assertEqual(statuses, {"pkg.mod::x": FAILED, "pkg.mod::y": PASSED})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), [])
        self.assertEqual(parse_junit_run(_report()), [])
        analysis = analyze_runs([_report(), "<testsuite/>"])
        self.assertEqual(analysis.run_count, 2)
        self.assertEqual(analysis.records, ())
        self.assertIn("_no executed tests_", render_markdown(analysis))

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY a "aaaa">]>'
            "<testsuites><testsuite name='&a;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
            b"<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JunitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_run(payload)
        with self.assertRaises(JunitParseError):
            analyze_runs([_report(_case("a")), payloads[0]])

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            "<testsuite><testcase classname='c'/></testsuite>",
            "<testsuite><testcase name='a' time='soon'/></testsuite>",
            "<testsuite><testcase name='a' time='-1'/></testsuite>",
            "<testsuite><testcase name='a' time='nan'/></testsuite>",
            "<testsuites/>".encode("utf-16"),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitParseError):
                    parse_junit_run(payload)


class AnalyzeTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _report(
                _case("steady", "pass", 1.0),
                _case("broken", "fail"),
                _case("regressed", "pass"),
                _case("flip", "pass"),
                _case("recovered", "fail"),
            ),
            _report(
                _case("steady", "pass", 2.0),
                _case("broken", "error"),
                _case("regressed", "pass"),
                _case("flip", "fail"),
                _case("recovered", "pass"),
            ),
            _report(
                _case("steady", "pass", 3.0),
                _case("broken", "fail"),
                _case("regressed", "fail"),
                _case("flip", "pass"),
                _case("recovered", "pass"),
            ),
        ]
        records = _by_id(analyze_runs(runs))
        self.assertEqual(
            {test_id: r.classification for test_id, r in records.items()},
            {
                "pkg.mod::steady": STABLE_PASS,
                "pkg.mod::broken": STABLE_FAIL,
                "pkg.mod::regressed": NEWLY_REGRESSED,
                "pkg.mod::flip": FLAKY,
                "pkg.mod::recovered": FLAKY,
            },
        )
        flip = records["pkg.mod::flip"]
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.flip_rate, Fraction(1))
        self.assertEqual(flip.history, "PFP")
        self.assertEqual(records["pkg.mod::regressed"].pass_rate, Fraction(2, 3))
        self.assertEqual(records["pkg.mod::steady"].duration_p95, 3.0)

    def test_regression_with_absent_and_skipped_runs(self) -> None:
        runs = [
            _report(_case("t", "pass")),
            _report(),
            _report(_case("t", "skip")),
            _report(_case("t", "fail")),
            _report(_case("t", "fail")),
        ]
        record = _by_id(analyze_runs(runs))["pkg.mod::t"]
        self.assertEqual(record.classification, NEWLY_REGRESSED)
        self.assertEqual(record.history, "P-SFF")
        self.assertEqual((record.passes, record.failures, record.skips), (1, 2, 1))
        self.assertEqual(record.pass_rate, Fraction(1, 3))

    def test_skipped_tests_are_not_executions(self) -> None:
        runs = [
            _report(_case("always_skip", "skip"), _case("mostly_skip", "skip")),
            _report(_case("always_skip", "skip"), _case("mostly_skip", "pass")),
        ]
        analysis = analyze_runs(runs)
        self.assertEqual(analysis.never_executed, ("pkg.mod::always_skip",))
        record = _by_id(analysis)["pkg.mod::mostly_skip"]
        self.assertEqual(record.classification, STABLE_PASS)
        self.assertEqual(record.pass_rate, Fraction(1))
        self.assertEqual(record.skips, 1)
        self.assertIn("pkg.mod::always_skip", render_markdown(analysis))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [_report(_case("t", "pass", float(n))) for n in range(1, 21)]
        runs.append(_report(_case("t", "skip", 999.0)))
        record = _by_id(analyze_runs(runs))["pkg.mod::t"]
        self.assertEqual(record.duration_p95, 19.0)

    def test_ranking_by_flip_rate_then_failures(self) -> None:
        runs = [
            _report(
                _case("a_stable"), _case("b_fail", "fail"),
                _case("c_flaky", "fail"), _case("d_flaky", "pass"),
            ),
            _report(
                _case("a_stable"), _case("b_fail", "fail"),
                _case("c_flaky", "pass"), _case("d_flaky", "fail"),
            ),
            _report(
                _case("a_stable"), _case("b_fail", "fail"),
                _case("c_flaky", "fail"), _case("d_flaky", "pass"),
            ),
        ]
        analysis = analyze_runs(runs)
        self.assertEqual(
            [r.test_id for r in analysis.records],
            ["pkg.mod::c_flaky", "pkg.mod::d_flaky", "pkg.mod::b_fail", "pkg.mod::a_stable"],
        )


class RenderTests(unittest.TestCase):
    RUNS = [
        _report(_case("ok", "pass", 0.5), _case("flaky|pipe", "fail", 2.0)),
        _report(_case("flaky|pipe", "pass", 1.0), _case("ok", "pass", 0.5)),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_runs(self.RUNS))
        self.assertEqual(first, render_json(analyze_runs(self.RUNS)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["run_count"], 2)
        top = payload["tests"][0]
        self.assertEqual(list(top), sorted(top))
        self.assertEqual(top["test_id"], "pkg.mod::flaky|pipe")
        self.assertEqual(top["classification"], FLAKY)
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["duration_p95"], 2.0)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_runs(self.RUNS))
        self.assertEqual(
            markdown.splitlines()[4:],
            [
                "| 1 | `pkg.mod::flaky\\|pipe` | flaky | 1/2 | 1 | 1 | 2.000 | `FP` |",
                "| 2 | `pkg.mod::ok` | stable_pass | 2/2 | 0 | 0 | 0.500 | `PP` |",
            ],
        )


if __name__ == "__main__":
    unittest.main()
