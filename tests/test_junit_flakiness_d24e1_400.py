import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_400 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    classify_runs,
    parse_junit_xml,
    report_to_json,
    report_to_markdown,
)


def _case(name: str, status: str, time: str = "0.1") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="pkg" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases: str) -> str:
    suite = f'<testsuite name="unit">{"".join(cases)}</testsuite>'
    return f"<testsuites>{suite}</testsuites>"


def _report(*runs: str):
    return classify_runs([parse_junit_xml(run) for run in runs])


def _by_id(report):
    return {test.identifier: test for test in report.tests}


class ParseJunitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _run(
            _case("ok", PASSED, "0.25"),
            _case("bad", FAILED),
            '<testcase classname="pkg" name="err"><error/></testcase>',
            _case("skip", SKIPPED),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                TestOutcome("pkg.ok", PASSED, 0.25),
                TestOutcome("pkg.bad", FAILED, 0.1),
                TestOutcome("pkg.err", FAILED, None),
                TestOutcome("pkg.skip", SKIPPED, 0.1),
            ),
        )

    def test_single_testsuite_root_and_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"/>'), ())
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
            '<!doctype testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_and_unexpected_input(self) -> None:
        for payload in ["", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_xml(_run(_case("t", PASSED, "-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = _report(
            _run(_case("steady", PASSED), _case("broken", FAILED),
                 _case("regressed", PASSED), _case("flip", PASSED),
                 _case("fixed", FAILED)),
            _run(_case("steady", PASSED), _case("broken", FAILED),
                 _case("regressed", PASSED), _case("flip", FAILED),
                 _case("fixed", PASSED)),
            _run(_case("steady", PASSED), _case("broken", FAILED),
                 _case("regressed", FAILED), _case("flip", PASSED),
                 _case("fixed", PASSED)),
        )
        tests = _by_id(report)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(tests["pkg.steady"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)
        self.assertEqual(tests["pkg.fixed"].classification, FLAKY)
        self.assertEqual(tests["pkg.regressed"].pass_rate, Fraction(2, 3))
        self.assertEqual(tests["pkg.flip"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(
            [test.identifier for test in report.tests],
            ["pkg.flip", "pkg.fixed", "pkg.regressed", "pkg.broken", "pkg.steady"],
        )

    def test_skipped_runs_are_ignored_and_never_executed_listed(self) -> None:
        report = _report(
            _run(_case("sometimes", PASSED), _case("always", SKIPPED)),
            _run(_case("sometimes", SKIPPED), _case("always", SKIPPED)),
            _run(_case("sometimes", PASSED), _case("always", SKIPPED)),
        )
        test = _by_id(report)["pkg.sometimes"]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.history, (PASSED, SKIPPED, PASSED))
        self.assertEqual((test.passed, test.failed, test.skipped), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(report.never_executed, ("pkg.always",))

    def test_empty_suites_and_no_runs(self) -> None:
        for runs in ([], [()], [parse_junit_xml("<testsuites/>")]):
            with self.subTest(runs=runs):
                report = classify_runs(runs)
                self.assertEqual((report.tests, report.never_executed), ((), ()))

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [_run(_case("t", PASSED, str(n))) for n in range(1, 21)]
        self.assertEqual(_by_id(_report(*runs))["pkg.t"].duration_p95, 19.0)
        single = _report(_run(_case("t", PASSED, "0.5")))
        self.assertEqual(_by_id(single)["pkg.t"].duration_p95, 0.5)

    def test_in_run_retries_keep_worst_status(self) -> None:
        report = _report(
            _run(_case("retry", FAILED, "1"), _case("retry", PASSED, "2")),
            _run(_case("retry", PASSED)),
        )
        test = _by_id(report)["pkg.retry"]
        self.assertEqual(test.history, (FAILED, PASSED))
        self.assertEqual(test.duration_p95, 2.0)


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _run(_case("a|b", PASSED), _case("flip", FAILED), _case("s", SKIPPED)),
            _run(_case("a|b", PASSED), _case("flip", PASSED), _case("s", SKIPPED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = report_to_json(_report(*self.runs))
        self.assertEqual(first, report_to_json(_report(*self.runs)))
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["never_executed"], ["pkg.s"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": FLAKY,
                "duration_p95": 0.1,
                "failed": 1,
                "flip_rate": "1/1",
                "history": [FAILED, PASSED],
                "identifier": "pkg.flip",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )

    def test_markdown_table_is_ranked_and_escaped(self) -> None:
        markdown = report_to_markdown(_report(*self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertTrue(rows[2].startswith("| 1 | pkg.flip | flaky | 1/2 (50.00%) |"))
        self.assertIn("| 2 | pkg.a\\|b | stable_pass |", rows[3])
        self.assertIn("- pkg.s", markdown)

    def test_markdown_for_empty_report(self) -> None:
        markdown = report_to_markdown(classify_runs([]))
        self.assertIn("_no executed tests_", markdown)


if __name__ == "__main__":
    unittest.main()
