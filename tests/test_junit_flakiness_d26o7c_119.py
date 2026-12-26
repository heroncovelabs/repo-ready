import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_119 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    RunOutcome,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)


def _report(cases: dict[str, str], times: dict[str, str] | None = None) -> str:
    """Build a JUnit XML report from ``{name: status}``."""
    times = times or {}
    body = []
    for name, status in cases.items():
        child = {"F": "<failure message='boom'/>", "E": "<error/>", "S": "<skipped/>"}
        body.append(
            f'<testcase classname="pkg.Suite" name="{name}" '
            f'time="{times.get(name, "1.0")}">{child.get(status, "")}</testcase>'
        )
    return f'<testsuites><testsuite name="s">{"".join(body)}</testsuite></testsuites>'


def _runs(*histories: tuple[str, str]) -> list[str]:
    """Turn ``(name, "PFS-")`` histories into one report per run."""
    length = len(histories[0][1])
    return [
        _report({name: h[i] for name, h in histories if h[i] != "-"})
        for i in range(length)
    ]


class ParseJunitRunTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _report({"a": "P", "b": "F", "c": "E", "d": "S"}, {"a": "0.5"})
        self.assertEqual(
            parse_junit_run(xml),
            {
                "pkg.Suite.a": RunOutcome(PASSED, 0.5),
                "pkg.Suite.b": RunOutcome(FAILED, 1.0),
                "pkg.Suite.c": RunOutcome(FAILED, 1.0),
                "pkg.Suite.d": RunOutcome(SKIPPED, 1.0),
            },
        )

    def test_single_testsuite_root_namespaces_and_bad_times(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testcase name="t" time="nan"/>'
            '<testcase name="u" time="-3"/><testcase name="v" time="oops"/></testsuite>'
        )
        result = parse_junit_run(xml)
        self.assertEqual(
            result, {n: RunOutcome(PASSED, 0.0) for n in ("t", "u", "v")}
        )

    def test_duplicate_identifier_takes_worst_status_and_sums_time(self) -> None:
        xml = (
            "<testsuites><testsuite>"
            '<testcase name="t" time="1.5"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuite></testsuites>"
        )
        self.assertEqual(parse_junit_run(xml), {"t": RunOutcome(FAILED, 3.5)})

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run(""), {})
        self.assertEqual(parse_junit_run("  \n"), {})
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuite name="empty" tests="0"/>'), {})

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "b">]>'
            "<testsuites>&a;</testsuites>",
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
            "<testsuites><![CDATA[<!ENTITY x 'y'>]]></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_xml_without_echoing_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_unexpected_root_and_non_string(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def _by_name(self, *histories: tuple[str, str]):
        report = analyze_junit_runs(_runs(*histories))
        return report, {t.identifier.rsplit(".", 1)[-1]: t for t in report.tests}

    def test_multi_run_transitions(self) -> None:
        _, tests = self._by_name(
            ("ok", "PPPP"),
            ("broken", "FFFF"),
            ("regressed", "PPFF"),
            ("flaky", "PFPF"),
            ("recovered", "FFPP"),
            ("late_flip", "PPPF"),
        )
        self.assertEqual(tests["ok"].classification, STABLE_PASS)
        self.assertEqual(tests["broken"].classification, STABLE_FAIL)
        self.assertEqual(tests["regressed"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["late_flip"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["flaky"].classification, FLAKY)
        self.assertEqual(tests["recovered"].classification, FLAKY)
        self.assertEqual(tests["flaky"].flips, 3)
        self.assertEqual(tests["regressed"].flips, 1)
        self.assertEqual(tests["ok"].flips, 0)
        self.assertEqual(tests["flaky"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["late_flip"].pass_rate, Fraction(3, 4))

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        report, tests = self._by_name(
            ("gappy", "PS-F"),
            ("always_skipped", "SSSS"),
            ("skip_then_fail", "SSFF"),
        )
        gappy = tests["gappy"]
        self.assertEqual(gappy.classification, NEWLY_REGRESSED)
        self.assertEqual((gappy.passes, gappy.failures, gappy.skips), (1, 1, 1))
        self.assertEqual(gappy.history, "PS-F")
        self.assertEqual(tests["skip_then_fail"].classification, STABLE_FAIL)
        self.assertNotIn("always_skipped", tests)
        self.assertEqual(report.skipped, ("pkg.Suite.always_skipped",))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            _report({"t": "P"}, {"t": str(seconds)})
            for seconds in (3, 1, 2, 20, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19)
        ]
        runs.append(_report({"t": "S"}, {"t": "999"}))
        (test,) = analyze_junit_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = analyze_junit_runs([_report({"t": "P"}, {"t": "2.5"})]).tests
        self.assertEqual(single.duration_p95, 2.5)

    def test_empty_suites(self) -> None:
        for runs in ([], ["<testsuites/>", ""]):
            with self.subTest(runs=runs):
                report = analyze_junit_runs(runs)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.skipped, ())
                self.assertEqual(json.loads(render_json(report)), {"skipped": [], "tests": []})
                self.assertIn("_No executed tests._", render_markdown(report))

    def test_entity_payload_fails_whole_analysis(self) -> None:
        bad = '<!DOCTYPE t [<!ENTITY e SYSTEM "file:///etc/passwd">]><testsuites>&e;</testsuites>'
        with self.assertRaises(ValueError):
            analyze_junit_runs([_report({"t": "P"}), bad])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = _runs(
            ("b_stable", "PPPP"),
            ("a_stable", "PPPP"),
            ("fail", "FFFF"),
            ("regress", "PPPF"),
            ("flaky", "PFPF"),
            ("flaky_more_fail", "FPFF"),
            ("never", "SSSS"),
        )

    def test_triage_order_by_flips_then_failures_then_name(self) -> None:
        names = [t.identifier.rsplit(".", 1)[-1] for t in analyze_junit_runs(self.runs).tests]
        self.assertEqual(
            names,
            ["flaky", "flaky_more_fail", "regress", "fail", "a_stable", "b_stable"],
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(analyze_junit_runs(self.runs))
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.runs))))
        payload = json.loads(text)
        self.assertEqual(list(payload), ["skipped", "tests"])
        self.assertEqual(payload["skipped"], ["pkg.Suite.never"])
        first = payload["tests"][0]
        self.assertEqual(list(first), sorted(first))
        self.assertEqual(
            first,
            {
                "classification": FLAKY,
                "duration_p95": 1.0,
                "executed": 4,
                "failures": 2,
                "flips": 3,
                "history": "PFPF",
                "identifier": "pkg.Suite.flaky",
                "pass_rate": "2/4",
                "passes": 2,
                "skips": 0,
            },
        )

    def test_markdown_table(self) -> None:
        text = render_markdown(analyze_junit_runs(self.runs))
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage")
        self.assertEqual(
            lines[2],
            "| Test | Classification | Flips | Failures | Pass rate | p95 (s) | History |",
        )
        self.assertEqual(
            lines[4],
            "| pkg.Suite.flaky | flaky | 3 | 2 | 50.00% (2/4) | 1.000 | `PFPF` |",
        )
        self.assertIn("| pkg.Suite.regress | newly_regressed | 1 | 1 | 75.00% (3/4) |", text)
        self.assertTrue(text.endswith("Never executed: pkg.Suite.never\n"))

    def test_markdown_escapes_pipes(self) -> None:
        xml = '<testsuite><testcase name="a|b"/></testsuite>'
        text = render_markdown(analyze_junit_runs([xml]))
        self.assertIn("| a\\|b | stable_pass |", text)


if __name__ == "__main__":
    unittest.main()
