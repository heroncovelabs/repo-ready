import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_a01 import (
    FAILED,
    FLAKY,
    NEVER_RUN,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    aggregate_runs,
    analyze_reports,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(**outcomes: str) -> str:
    """Build a JUnit report from ``name=outcome`` pairs (pass/fail/error/skip)."""
    bodies = {
        "pass": "",
        "fail": "<failure message='boom'/>",
        "error": "<error message='crash'/>",
        "skip": "<skipped/>",
    }
    cases = "".join(
        f"<testcase classname='pkg.mod' name='{name}' time='1.5'>{bodies[outcome]}</testcase>"
        for name, outcome in outcomes.items()
    )
    return f"<testsuites><testsuite name='suite'>{cases}</testsuite></testsuites>"


def by_id(stats):
    return {item.test_id: item for item in stats}


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = (
            "<?xml version='1.0' encoding='UTF-8'?>"
            "<testsuites>"
            "<testsuite name='a'>"
            "<testcase classname='pkg.A' name='test_ok' time='0.25'/>"
            "<testcase classname='pkg.A' name='test_bad' time='1'><failure/></testcase>"
            "</testsuite>"
            "<testsuite name='b'>"
            "<testcase name='test_err'><error/></testcase>"
            "<testcase classname='pkg.B' name='test_skip'><skipped/></testcase>"
            "</testsuite>"
            "</testsuites>"
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.A::test_bad", FAILED, 1.0),
                TestResult("pkg.A::test_ok", PASSED, 0.25),
                TestResult("pkg.B::test_skip", SKIPPED, 0.0),
                TestResult("test_err", FAILED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        xml = b"<testsuite><testcase classname='c' name='t' time='2'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), [TestResult("c::t", PASSED, 2.0)])

    def test_empty_suites_yield_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml("<testsuites><testsuite name='x'/></testsuites>"), [])

    def test_repeated_attempt_in_one_run_counts_as_failed(self) -> None:
        xml = (
            "<testsuite>"
            "<testcase classname='c' name='t' time='1'><failure/></testcase>"
            "<testcase classname='c' name='t' time='3'/>"
            "</testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml), [TestResult("c::t", FAILED, 3.0)])

    def test_rejects_entity_expansion_payload(self) -> None:
        payload = (
            "<?xml version='1.0'?>"
            "<!DOCTYPE lolz [<!ENTITY lol 'lol'><!ENTITY lol2 '&lol;&lol;&lol;'>]>"
            "<testsuites><testsuite name='&lol2;'/></testsuites>"
        )
        with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_external_entity_and_lowercase_doctype(self) -> None:
        for payload in (
            "<!doctype testsuites SYSTEM 'file:///etc/passwd'><testsuites/>",
            "<!ENTITY xxe SYSTEM 'file:///etc/passwd'><testsuites/>",
            b"<!DOCTYPE testsuites><testsuites/>",
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_malformed_or_foreign_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<html/>",
            "<testsuite><testcase name='t' time='fast'/></testsuite>",
            "<testsuite><testcase name='t' time='-1'/></testsuite>",
            "<testsuite><testcase time='1'/></testsuite>",
            b"\xff\xfe<testsuites/>",
        ):
            with self.subTest(payload=payload), self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)


class AggregateRunsTest(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        stats = by_id(
            analyze_reports(
                [
                    report(steady="pass", broken="fail", flaky="pass", regressed="pass"),
                    report(steady="pass", broken="error", flaky="fail", regressed="pass"),
                    report(steady="pass", broken="fail", flaky="pass", regressed="fail"),
                    report(steady="pass", broken="fail", flaky="fail", regressed="fail"),
                ]
            )
        )
        self.assertEqual(stats["pkg.mod::steady"].classification, STABLE_PASS)
        self.assertEqual(stats["pkg.mod::broken"].classification, STABLE_FAIL)
        self.assertEqual(stats["pkg.mod::flaky"].classification, FLAKY)
        self.assertEqual(stats["pkg.mod::regressed"].classification, NEWLY_REGRESSED)

        flaky = stats["pkg.mod::flaky"]
        self.assertEqual(flaky.history, "PFPF")
        self.assertEqual(flaky.pass_rate, Fraction(1, 2))
        self.assertEqual(flaky.flakiness, Fraction(1))
        regressed = stats["pkg.mod::regressed"]
        self.assertEqual(regressed.pass_rate, Fraction(1, 2))
        self.assertEqual(regressed.flakiness, Fraction(1, 3))
        self.assertEqual(stats["pkg.mod::broken"].pass_rate, Fraction(0))
        self.assertEqual(stats["pkg.mod::steady"].pass_rate, Fraction(1))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        stats = by_id(analyze_reports([report(t="fail"), report(t="pass")]))
        self.assertEqual(stats["pkg.mod::t"].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        stats = by_id(
            analyze_reports(
                [
                    report(t="pass", only_skipped="skip"),
                    report(t="skip", only_skipped="skip"),
                    report(only_skipped="skip"),
                    report(t="fail", only_skipped="skip"),
                ]
            )
        )
        t = stats["pkg.mod::t"]
        self.assertEqual(t.history, "PS-F")
        self.assertEqual((t.passes, t.failures, t.skips), (1, 1, 1))
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.flakiness, Fraction(1))

        never = stats["pkg.mod::only_skipped"]
        self.assertEqual(never.classification, NEVER_RUN)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)
        self.assertEqual(never.flakiness, Fraction(0))

    def test_empty_runs(self) -> None:
        self.assertEqual(aggregate_runs([]), [])
        self.assertEqual(analyze_reports(["<testsuites/>", "<testsuite/>"]), [])

    def test_duration_p95_uses_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([TestResult("t", SKIPPED, 999.0)])
        (stats,) = aggregate_runs(runs)
        self.assertEqual(stats.duration_p95, 19.0)

        (single,) = aggregate_runs([[TestResult("t", FAILED, 0.5)]])
        self.assertEqual(single.duration_p95, 0.5)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        stats = analyze_reports(
            [
                report(b_fail="fail", a_fail="fail", flaky="pass", regressed="pass", ok="pass"),
                report(b_fail="fail", a_fail="fail", flaky="fail", regressed="pass", ok="pass"),
                report(b_fail="fail", a_fail="pass", flaky="pass", regressed="fail", ok="pass"),
            ]
        )
        self.assertEqual(
            [item.test_id.split("::")[1] for item in stats],
            ["flaky", "a_fail", "regressed", "b_fail", "ok"],
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.reports = [
            report(ok="pass", regressed="pass", gone="skip"),
            report(ok="pass", regressed="fail", gone="skip"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        stats = analyze_reports(self.reports)
        text = render_json(stats)
        self.assertEqual(text, render_json(list(reversed(stats))))
        self.assertEqual(text, json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n")

        payload = json.loads(text)
        self.assertEqual(
            payload["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1, NEVER_RUN: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::regressed")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flakiness"], "1/1")
        self.assertEqual(first["duration_p95"], 1.5)
        gone = next(item for item in payload["tests"] if item["test_id"] == "pkg.mod::gone")
        self.assertIsNone(gone["pass_rate"])
        self.assertIsNone(gone["duration_p95"])

    def test_markdown_table(self) -> None:
        stats = aggregate_runs(
            [
                [TestResult("a|b", PASSED, 0.1), TestResult("ok", PASSED, 0.2)],
                [TestResult("a|b", FAILED, 0.3), TestResult("ok", PASSED, 0.2)],
            ]
        )
        self.assertEqual(
            render_markdown(stats),
            "| Rank | Test | Classification | Pass rate | Failures | Flakiness | p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | `a\\|b` | newly_regressed | 50.00% | 1 | 1/1 | 0.300 | `PF` |\n"
            "| 2 | `ok` | stable_pass | 100.00% | 0 | 0/1 | 0.200 | `PP` |\n",
        )

    def test_markdown_for_empty_input_has_header_only(self) -> None:
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
