import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o5_167 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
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


def report(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def passed(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="{time}"/>'


def failed(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.t" name="{name}" time="{time}">'
        '<failure message="boom"/></testcase>'
    )


def skipped(name: str) -> str:
    return f'<testcase classname="pkg.t" name="{name}" time="0"><skipped/></testcase>'


class ParseJUnitRunTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = report(
            passed("ok", "0.25"),
            failed("bad"),
            '<testcase classname="pkg.t" name="err"><error message="x"/></testcase>',
            skipped("skip"),
        )
        results = parse_junit_run(xml)
        self.assertEqual(
            {test_id: r.outcome for test_id, r in results.items()},
            {
                "pkg.t::ok": PASSED,
                "pkg.t::bad": FAILED,
                "pkg.t::err": FAILED,
                "pkg.t::skip": SKIPPED,
            },
        )
        self.assertEqual(results["pkg.t::ok"].duration, 0.25)
        self.assertIsNone(results["pkg.t::err"].duration)

    def test_single_testsuite_root(self) -> None:
        results = parse_junit_run('<testsuite name="s"><testcase name="solo"/></testsuite>')
        self.assertEqual(list(results), ["solo"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>'), {})
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite name='&lol;'/></testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(payload)

    def test_rejects_malformed_xml(self) -> None:
        for payload in ["<testsuites>", "<html/>", report('<testcase time="1"/>')]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_run(payload)
        with self.assertRaises(JUnitParseError):
            parse_junit_run(report(passed("t", "-1")))


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            report(passed("steady", "1"), failed("broken"), passed("regress"),
                   passed("flip"), skipped("sometimes"), skipped("never")),
            report(passed("steady", "2"), failed("broken"), passed("regress"),
                   failed("flip"), passed("sometimes"), skipped("never")),
            report(passed("steady", "3"), failed("broken"), failed("regress"),
                   passed("flip"), skipped("sometimes"), skipped("never")),
            report(passed("steady", "4"), failed("broken"), failed("regress"),
                   failed("flip"), passed("sometimes"), skipped("never"),
                   passed("added")),
        ]
        self.summaries = analyze_junit_runs(runs)
        self.by_id = {s.test_id.split("::")[1]: s for s in self.summaries}

    def test_statuses_from_multi_run_transitions(self) -> None:
        self.assertEqual(
            {name: s.status for name, s in self.by_id.items()},
            {
                "steady": STABLE_PASS,
                "broken": STABLE_FAIL,
                "regress": NEWLY_REGRESSED,
                "flip": FLAKY,
                "sometimes": STABLE_PASS,
                "never": NEVER_RUN,
                "added": STABLE_PASS,
            },
        )

    def test_fixed_then_failing_again_is_flaky(self) -> None:
        runs = [report(failed("t")), report(passed("t")), report(failed("t"))]
        self.assertEqual(analyze_junit_runs(runs)[0].status, FLAKY)

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        runs = [report(failed("t")), report(passed("t"))]
        self.assertEqual(analyze_junit_runs(runs)[0].status, FLAKY)

    def test_exact_rates_history_and_p95(self) -> None:
        flip = self.by_id["flip"]
        self.assertEqual(flip.history, "PFPF")
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.flip_rate, Fraction(1))
        regress = self.by_id["regress"]
        self.assertEqual(regress.flip_rate, Fraction(1, 3))
        self.assertEqual(self.by_id["steady"].duration_p95, 4.0)
        self.assertEqual(self.by_id["added"].history, "---P")

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        sometimes = self.by_id["sometimes"]
        self.assertEqual(sometimes.history, "SPSP")
        self.assertEqual((sometimes.passes, sometimes.skips), (2, 2))
        self.assertEqual(sometimes.pass_rate, Fraction(1))
        never = self.by_id["never"]
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.skips, 4)

    def test_p95_uses_nearest_rank(self) -> None:
        runs = [report(passed("t", str(seconds))) for seconds in range(1, 21)]
        self.assertEqual(analyze_junit_runs(runs)[0].duration_p95, 19.0)

    def test_ranked_by_flakiness_then_failures(self) -> None:
        names = [s.test_id.split("::")[1] for s in self.summaries]
        self.assertEqual(
            names, ["flip", "regress", "broken", "added", "never", "sometimes", "steady"]
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(passed("a|b"), failed("z"), passed("m", "0.5")),
            report(failed("a|b"), failed("z"), passed("m", "1.5")),
            report(passed("a|b"), failed("z"), passed("m")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        summaries = analyze_junit_runs(self.runs)
        rendered = render_json(summaries)
        self.assertEqual(rendered, render_json(list(reversed(summaries))))
        payload = json.loads(rendered)
        self.assertEqual(list(payload), ["counts", "tests"])
        self.assertEqual(
            payload["counts"],
            {FLAKY: 1, NEVER_RUN: 0, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        self.assertEqual(
            [t["test_id"] for t in payload["tests"]], ["pkg.t::a|b", "pkg.t::z", "pkg.t::m"]
        )
        first = payload["tests"][0]
        self.assertEqual(first["pass_rate"], 0.6667)
        self.assertEqual(first["flip_rate"], 1.0)
        self.assertEqual(list(first), sorted(first))

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.runs))
        lines = markdown.splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.t::a\\|b | flaky | `PFP` | 0.6667 | 1.0000 | 1 | 0.100 |",
        )
        self.assertEqual(
            lines[4],
            "| 3 | pkg.t::m | stable_pass | `PPP` | 1.0000 | 0.0000 | 0 | 1.500 |",
        )

    def test_markdown_empty_report(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
