import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    SKIPPED_ONLY,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    UnsafeXMLError,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1", classname: str = "pkg.T") -> str:
    child = {PASSED: "", FAILED: '<failure message="boom"/>', SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{child}</testcase>'


def by_id(table):
    return {row.test_id: row for row in table}


class TestParse(unittest.TestCase):
    def test_outcomes_ids_and_durations(self) -> None:
        results = parse_junit_xml(
            report(
                case("ok"),
                case("bad", FAILED, "1.5"),
                case("skip", SKIPPED),
                '<testcase classname="pkg.T" name="err"><error type="E"/></testcase>',
                '<testcase name="bare" time="0.2"/>',
            )
        )
        self.assertEqual(
            results,
            (
                TestCaseResult("pkg.T::ok", PASSED, 0.1),
                TestCaseResult("pkg.T::bad", FAILED, 1.5),
                TestCaseResult("pkg.T::skip", SKIPPED, 0.1),
                TestCaseResult("pkg.T::err", FAILED, 0.0),
                TestCaseResult("bare", PASSED, 0.2),
            ),
        )

    def test_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (TestCaseResult("t", PASSED, 2.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())
        self.assertEqual(classify_runs([(), ()]), ())

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;">]><testsuites><testsuite name="&lol2;"/></testsuites>'
        )
        external = (
            '<!DOCTYPE x [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        for payload in (billion_laughs, external, billion_laughs.encode(), "<!doctype x><testsuites/>"):
            with self.subTest(payload=payload[:30]):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ("", "<testsuites>", "<html/>", report('<testcase classname="a"/>'),
                        report(case("t", time="abc")), report(case("t", time="-1")),
                        report(case("t", time="nan")), b"\xff\xfe<testsuites/>"):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def classify(self, *runs: str):
        return by_id(analyze_junit_runs(runs))

    def test_multi_run_transitions(self) -> None:
        table = self.classify(
            report(case("stable"), case("broken", FAILED), case("regress"), case("flaky"), case("fixed", FAILED)),
            report(case("stable"), case("broken", FAILED), case("regress"), case("flaky", FAILED), case("fixed")),
            report(case("stable"), case("broken", FAILED), case("regress", FAILED), case("flaky"), case("fixed")),
        )
        statuses = {test_id.split("::")[1]: row.status for test_id, row in table.items()}
        self.assertEqual(
            statuses,
            {
                "stable": STABLE_PASS,
                "broken": STABLE_FAIL,
                "regress": NEWLY_REGRESSED,
                "flaky": FLAKY,
                "fixed": FLAKY,
            },
        )
        flaky = table["pkg.T::flaky"]
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual(flaky.flips, 2)
        self.assertEqual(flaky.flakiness, Fraction(1))
        self.assertEqual(flaky.outcomes, (PASSED, FAILED, PASSED))
        self.assertEqual(table["pkg.T::regress"].pass_rate, Fraction(2, 3))
        self.assertEqual(table["pkg.T::broken"].pass_rate, Fraction(0))

    def test_regression_with_repeated_failures(self) -> None:
        runs = [report(case("t")), report(case("t")), report(case("t", FAILED)), report(case("t", FAILED))]
        row = self.classify(*runs)["pkg.T::t"]
        self.assertEqual(row.status, NEWLY_REGRESSED)
        self.assertEqual(row.pass_rate, Fraction(1, 2))

    def test_skipped_runs_are_ignored_for_status(self) -> None:
        table = self.classify(
            report(case("t"), case("never", SKIPPED)),
            report(case("t", SKIPPED), case("never", SKIPPED)),
            report(case("t"), case("never", SKIPPED)),
        )
        row = table["pkg.T::t"]
        self.assertEqual((row.status, row.passed, row.skipped), (STABLE_PASS, 2, 1))
        self.assertEqual(row.pass_rate, Fraction(1))
        never = table["pkg.T::never"]
        self.assertEqual((never.status, never.skipped, never.duration_p95), (SKIPPED_ONLY, 3, 0.0))
        self.assertEqual(never.pass_rate, Fraction(0))

    def test_missing_from_run_and_duplicate_entries(self) -> None:
        table = self.classify(
            report(case("t"), case("t", FAILED)),
            report(case("other")),
            report(case("t")),
        )
        row = table["pkg.T::t"]
        self.assertEqual(row.outcomes, (FAILED, PASSED))
        self.assertEqual(row.status, FLAKY)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestCaseResult("t", PASSED, float(n))] for n in range(1, 21)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        runs = [[TestCaseResult("t", PASSED, d)] for d in (3.0, 1.0, 2.0)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 3.0)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        table = analyze_junit_runs(
            [
                report(case("b", FAILED), case("a", FAILED), case("ok"), case("flip"), case("reg")),
                report(case("b", FAILED), case("a", FAILED), case("ok"), case("flip", FAILED), case("reg")),
                report(case("b", FAILED), case("a", FAILED), case("ok"), case("flip"), case("reg", FAILED)),
            ]
        )
        self.assertEqual(
            [row.test_id for row in table],
            ["pkg.T::flip", "pkg.T::reg", "pkg.T::a", "pkg.T::b", "pkg.T::ok"],
        )


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.table = analyze_junit_runs(
            [report(case("t"), case("p|ipe")), report(case("t", FAILED, "0.5"), case("p|ipe"))]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        rendered = render_json(self.table)
        self.assertEqual(rendered, render_json(tuple(self.table)))
        data = json.loads(rendered)
        self.assertEqual(
            data["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, SKIPPED_ONLY: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = data["tests"][0]
        self.assertEqual(first["test_id"], "pkg.T::t")
        self.assertEqual(first["pass_rate"], 0.5)
        self.assertEqual(first["duration_p95"], 0.5)
        self.assertEqual(list(first), sorted(first))
        self.assertTrue(rendered.endswith("}\n"))

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.table).splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(lines[2], "| 1 | `pkg.T::t` | newly_regressed | 50.0% | 1 | 1 | 0 | 1 | 0.500 |")
        self.assertIn("`pkg.T::p\\|ipe`", lines[3])

    def test_empty_render(self) -> None:
        self.assertEqual(json.loads(render_json(()))["tests"], [])
        self.assertIn("_no tests_", render_markdown(()))


if __name__ == "__main__":
    unittest.main()
