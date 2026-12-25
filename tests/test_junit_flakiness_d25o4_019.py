import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o4_019 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _case(name, outcome=PASSED, time="0.1"):
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
        "error": "<error message='crash'/>",
    }[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def _run(*cases):
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


class TestParseJUnitRun(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = _run(
            _case("b", FAILED, "1.5"),
            _case("a"),
            _case("c", SKIPPED),
            _case("d", "error"),
        )
        results = parse_junit_run(xml)
        self.assertEqual(
            [(r.test_id, r.outcome, r.duration) for r in results],
            [
                ("pkg.mod::a", PASSED, 0.1),
                ("pkg.mod::b", FAILED, 1.5),
                ("pkg.mod::c", SKIPPED, 0.1),
                ("pkg.mod::d", FAILED, 0.1),
            ],
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t"/></testsuite>'
        (result,) = parse_junit_run(xml)
        self.assertEqual((result.test_id, result.outcome, result.duration), ("t", PASSED, 0.0))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="empty" tests="0"></testsuite>'), ())

    def test_duplicate_case_keeps_most_severe_outcome(self) -> None:
        (result,) = parse_junit_run(_run(_case("t"), _case("t", FAILED), _case("t", SKIPPED)))
        self.assertEqual(result.outcome, FAILED)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!entity x 'y'></testsuites>",
            b"<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<report/>", _run(_case("t", time="abc")), b"\xff\xfe"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(payload)
        with self.assertRaises(TypeError):
            parse_junit_run(42)


class TestAggregation(unittest.TestCase):
    def _report(self, *runs):
        return analyze_junit_runs([_run(*cases) for cases in runs])

    def _by_id(self, report):
        return {test.test_id.split("::")[1]: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        history = {
            "ok": [PASSED, PASSED, PASSED, PASSED],
            "broken": [FAILED, FAILED, FAILED, FAILED],
            "flip": [PASSED, FAILED, PASSED, FAILED],
            "regress": [PASSED, PASSED, FAILED, FAILED],
            "fixed": [FAILED, PASSED, PASSED, PASSED],
        }
        report = self._report(
            *([_case(name, outcomes[i]) for name, outcomes in history.items()] for i in range(4))
        )
        tests = self._by_id(report)
        self.assertEqual(
            {name: test.status for name, test in tests.items()},
            {
                "ok": STABLE_PASS,
                "broken": STABLE_FAIL,
                "flip": FLAKY,
                "regress": NEWLY_REGRESSED,
                "fixed": FLAKY,
            },
        )
        self.assertEqual(tests["flip"].flips, 3)
        self.assertEqual(tests["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["broken"].pass_rate, Fraction(0))
        self.assertEqual(tests["ok"].pass_rate, Fraction(1))
        self.assertEqual(
            [test.test_id.split("::")[1] for test in report.tests],
            ["flip", "regress", "fixed", "broken", "ok"],
        )

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report = self._report(
            [_case("t"), _case("never", SKIPPED)],
            [_case("t", SKIPPED), _case("never", SKIPPED)],
            [],
            [_case("t", FAILED)],
        )
        (test,) = report.tests
        self.assertEqual(test.status, NEWLY_REGRESSED)
        self.assertEqual(test.outcomes, (PASSED, SKIPPED, SKIPPED, FAILED))
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 2))
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(report.always_skipped, ("pkg.mod::never",))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [[_case("t", PASSED if i % 3 else FAILED, str(i + 1))] for i in range(20)]
        (test,) = self._report(*runs).tests
        self.assertEqual(test.pass_rate, Fraction(13, 20))
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = self._report([_case("t", time="0.25")]).tests
        self.assertEqual(single.duration_p95, 0.25)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.always_skipped), (2, (), ()))
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.docs = [
            _run(_case("a"), _case("b", FAILED, "2"), _case("c|pipe", SKIPPED)),
            _run(_case("b", time="3"), _case("a", FAILED), _case("c|pipe", SKIPPED)),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(analyze_junit_runs(self.docs))
        self.assertEqual(first, render_json(analyze_junit_runs(self.docs)))
        data = json.loads(first)
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["run_count"], 2)
        self.assertEqual(
            data["status_counts"],
            {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 1, NEWLY_REGRESSED: 1},
        )
        # Equal flips and failures fall back to test id order.
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.mod::a", "pkg.mod::b"])
        self.assertEqual(data["tests"][1]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][1]["duration_p95"], 3.0)
        self.assertEqual(data["always_skipped"], ["pkg.mod::c|pipe"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.docs))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (2 runs)")
        self.assertEqual(
            lines[4], "| 1 | `pkg.mod::a` | newly_regressed | 1 | 1 | 1 | 0 | 50.00% | 0.100 |"
        )
        self.assertEqual(lines[5], "| 2 | `pkg.mod::b` | flaky | 1 | 1 | 1 | 0 | 50.00% | 3.000 |")
        self.assertIn("- `pkg.mod::c\\|pipe`", lines)
        self.assertTrue(markdown.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
