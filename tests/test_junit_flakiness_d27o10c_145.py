import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_145 import (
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


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.5") -> str:
    inner = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{inner}</testcase>'


def run(**outcomes: str) -> list[TestResult]:
    return parse_junit_xml(junit(*(case(name, outcome) for name, outcome in outcomes.items())))


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            case("b", FAILED, "1.25"),
            case("a", PASSED),
            case("c", SKIPPED),
            '<testcase classname="pkg.T" name="d"><error/></testcase>',
        )
        results = parse_junit_xml(xml)
        self.assertEqual(
            results,
            [
                TestResult("pkg.T::a", PASSED, 0.5),
                TestResult("pkg.T::b", FAILED, 1.25),
                TestResult("pkg.T::c", SKIPPED, 0.5),
                TestResult("pkg.T::d", FAILED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite><testcase name="only" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("only", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit()), [])

    def test_duplicate_test_in_run_keeps_most_severe(self) -> None:
        results = parse_junit_xml(junit(case("a", PASSED), case("a", FAILED)))
        self.assertEqual([r.outcome for r in results], [FAILED])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites>&lol;</testsuites>",
            '<!doctype x SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE t [<!ENTITY a "b">]><testsuites/>',
            '<!DOCTYPE t [<!ENTITY a "b">]><testsuites>&a;</testsuites>'.encode("utf-16"),
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<html/>", junit('<testcase name="a" time="x"/>')]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(stable="passed", broken="failed", regress="passed", flip="passed", skip="skipped"),
            run(stable="passed", broken="failed", regress="passed", flip="failed", skip="skipped"),
            run(stable="passed", broken="failed", regress="failed", flip="passed"),
            run(stable="passed", broken="failed", regress="failed", flip="failed", skip="skipped"),
        ]
        self.report = classify_runs(self.runs)
        self.by_id = {s.test_id.split("::")[1]: s for s in self.report.tests}

    def test_classifications(self) -> None:
        self.assertEqual(self.by_id["stable"].classification, STABLE_PASS)
        self.assertEqual(self.by_id["broken"].classification, STABLE_FAIL)
        self.assertEqual(self.by_id["regress"].classification, NEWLY_REGRESSED)
        self.assertEqual(self.by_id["flip"].classification, FLAKY)

    def test_multi_run_transitions_and_rates(self) -> None:
        flip = self.by_id["flip"]
        self.assertEqual(flip.transitions, 3)
        self.assertEqual(flip.flakiness, Fraction(1))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))
        self.assertEqual(flip.history, "PFPF")
        regress = self.by_id["regress"]
        self.assertEqual(regress.transitions, 1)
        self.assertEqual(regress.flakiness, Fraction(1, 3))
        self.assertEqual(self.by_id["stable"].pass_rate, Fraction(1))
        self.assertEqual(self.by_id["broken"].pass_rate, Fraction(0))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        report = classify_runs([run(a="failed"), run(a="passed")])
        self.assertEqual(report.tests[0].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report = classify_runs(
            [run(a="passed"), run(a="skipped"), run(b="passed"), run(a="failed")]
        )
        a = next(s for s in report.tests if s.test_id == "pkg.T::a")
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.passed, a.failed, a.skipped), (1, 1, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        self.assertEqual(a.history, "PS-F")

    def test_skipped_only_tests_are_listed_apart(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.T::skip",))
        self.assertNotIn("skip", self.by_id)

    def test_empty_runs(self) -> None:
        report = classify_runs([[], parse_junit_xml("<testsuites/>")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn("_no executed tests_", render_markdown(report))
        self.assertEqual(json.loads(render_json(classify_runs([])))["tests"], [])

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            parse_junit_xml(junit(case("a", PASSED, str(t)))) for t in range(1, 21)
        ]
        runs.append(parse_junit_xml(junit(case("a", SKIPPED, "999"))))
        self.assertEqual(classify_runs(runs).tests[0].duration_p95_s, 19.0)
        single = classify_runs([parse_junit_xml(junit(case("a", PASSED, "0.3")))])
        self.assertEqual(single.tests[0].duration_p95_s, 0.3)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        order = [s.test_id.split("::")[1] for s in self.report.tests]
        self.assertEqual(order, ["flip", "regress", "broken", "stable"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(z="passed", a="failed", m="passed"),
            run(z="failed", a="failed", m="passed"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(classify_runs(self.runs))
        second = render_json(classify_runs([list(reversed(r)) for r in self.runs]))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(
            [t["test_id"] for t in payload["tests"]], ["pkg.T::z", "pkg.T::a", "pkg.T::m"]
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["tests"][0]["classification"], NEWLY_REGRESSED)
        self.assertEqual(
            payload["counts"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1},
        )

    def test_markdown_table(self) -> None:
        markdown = render_markdown(classify_runs(self.runs))
        rows = [line for line in markdown.splitlines() if line.startswith("| ")]
        self.assertTrue(rows[0].startswith("| Rank | Test |"))
        self.assertIn("| 1 | `pkg.T::z` | newly_regressed | 1/2 (50.0%) | 1 |", rows[2])
        self.assertIn("`pkg.T::a`", rows[3])
        self.assertEqual(markdown, render_markdown(classify_runs(self.runs)))

    def test_markdown_escapes_pipes(self) -> None:
        results = [TestResult("a|b", PASSED, 0.1)]
        self.assertIn("`a\\|b`", render_markdown(classify_runs([results])))


if __name__ == "__main__":
    unittest.main()
