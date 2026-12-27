import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9a_155 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def suite(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="unit">' + "".join(cases) + "</testsuite></testsuites>"
    )


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"><failure message="boom"/></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="0"><skipped/></testcase>'


def by_id(results):
    return {r.test_id: r for r in results}


class TestParse(unittest.TestCase):
    def test_outcomes_and_ids(self) -> None:
        xml = suite(
            ok("test_a", "1.5"),
            fail("test_b"),
            '<testcase classname="pkg.mod" name="test_c"><error/></testcase>',
            skip("test_d"),
            '<testcase name="bare"/>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestResult("pkg.mod::test_a", PASSED, 1.5),
                TestResult("pkg.mod::test_b", FAILED, 0.1),
                TestResult("pkg.mod::test_c", FAILED, 0.0),
                TestResult("pkg.mod::test_d", SKIPPED, 0.0),
                TestResult("bare", PASSED, 0.0),
            ],
        )

    def test_bare_testsuite_root_and_bytes(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="2"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestResult("t", PASSED, 2.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(suite()), [])
        self.assertEqual(analyze_junit_runs([suite(), "<testsuites/>"]), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">]>'
            "<testsuites><testsuite><testcase name='&lol;'/></testsuite></testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<html/>", "<testsuite><testcase/></testsuite>",
                        suite(ok("t", "fast")), suite(ok("t", "-1")), b"\xff\xfe"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            suite(ok("stable"), fail("broken"), ok("regressed"), ok("flaky"), fail("recovered")),
            suite(ok("stable"), fail("broken"), ok("regressed"), fail("flaky"), ok("recovered")),
            suite(ok("stable"), fail("broken"), fail("regressed"), ok("flaky"), ok("recovered")),
            suite(ok("stable"), fail("broken"), fail("regressed"), fail("flaky"), ok("recovered")),
        ]
        results = by_id(analyze_junit_runs(runs))
        self.assertEqual(results["pkg.mod::stable"].status, STABLE_PASS)
        self.assertEqual(results["pkg.mod::broken"].status, STABLE_FAIL)
        self.assertEqual(results["pkg.mod::regressed"].status, NEWLY_REGRESSED)
        self.assertEqual(results["pkg.mod::flaky"].status, FLAKY)
        self.assertEqual(results["pkg.mod::recovered"].status, FLAKY)

        self.assertEqual(results["pkg.mod::flaky"].transitions, 3)
        self.assertEqual(results["pkg.mod::regressed"].transitions, 1)
        self.assertEqual(results["pkg.mod::regressed"].pass_rate, Fraction(1, 2))
        self.assertEqual(results["pkg.mod::recovered"].pass_rate, Fraction(3, 4))
        self.assertEqual(results["pkg.mod::broken"].pass_rate, Fraction(0))

    def test_regression_requires_latest_failure(self) -> None:
        runs = [suite(ok("t")), suite(ok("t")), suite(fail("t"))]
        self.assertEqual(analyze_junit_runs(runs)[0].status, NEWLY_REGRESSED)
        runs.append(suite(ok("t")))
        self.assertEqual(analyze_junit_runs(runs)[0].status, FLAKY)

    def test_skipped_runs_are_not_executions(self) -> None:
        runs = [suite(ok("t")), suite(skip("t")), suite(fail("t")), suite(skip("never"))]
        results = by_id(analyze_junit_runs(runs))
        t = results["pkg.mod::t"]
        self.assertEqual((t.status, t.passed, t.failed, t.skipped), (NEWLY_REGRESSED, 1, 1, 1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        never = results["pkg.mod::never"]
        self.assertEqual(never.status, NEVER_EXECUTED)
        self.assertIsNone(never.pass_rate)
        self.assertIsNone(never.duration_p95)

    def test_missing_from_some_runs(self) -> None:
        runs = [suite(ok("t")), suite(), suite(ok("t"))]
        t = analyze_junit_runs(runs)[0]
        self.assertEqual((t.status, t.passed), (STABLE_PASS, 2))

    def test_duplicate_in_run_worst_outcome_wins(self) -> None:
        results = classify_runs([[TestResult("t", FAILED, 1.0), TestResult("t", PASSED, 2.0)]])
        self.assertEqual((results[0].status, results[0].failed), (STABLE_FAIL, 1))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[TestResult("t", PASSED, float(d))] for d in range(20, 0, -1)]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 19.0)
        runs = [[TestResult("t", PASSED, 1.0)], [TestResult("t", FAILED, 7.5)]]
        self.assertEqual(classify_runs(runs)[0].duration_p95, 7.5)

    def test_ranking_by_flakiness_then_failures_then_id(self) -> None:
        runs = [
            suite(ok("b_pass"), fail("fail"), ok("flip"), ok("a_pass"), ok("reg")),
            suite(ok("b_pass"), fail("fail"), fail("flip"), ok("a_pass"), fail("reg")),
            suite(ok("b_pass"), fail("fail"), ok("flip"), ok("a_pass"), fail("reg")),
        ]
        ranked = [r.test_id.split("::")[1] for r in analyze_junit_runs(runs)]
        self.assertEqual(ranked, ["flip", "reg", "fail", "a_pass", "b_pass"])


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.results = analyze_junit_runs(
            [suite(ok("x|y", "0.25"), fail("z")), suite(fail("x|y", "0.5"), fail("z")), suite(skip("s"))]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(self.results)
        self.assertEqual(text, render_json(list(self.results)))
        data = json.loads(text)
        self.assertEqual(
            data["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 0, NEVER_EXECUTED: 1},
        )
        self.assertEqual(
            data["tests"][0],
            {
                "duration_p95": 0.5,
                "failed": 1,
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
                "status": NEWLY_REGRESSED,
                "test_id": "pkg.mod::x|y",
                "transitions": 1,
            },
        )
        self.assertEqual(
            [t["test_id"] for t in data["tests"]], ["pkg.mod::x|y", "pkg.mod::z", "pkg.mod::s"]
        )
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.results).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Status | Pass rate |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::x\\|y` | newly_regressed | 50.00% | 1 | 1 | 0 | 1 | 0.500 |"
        )
        self.assertEqual(lines[3], "| 2 | `pkg.mod::z` | stable_fail | 0.00% | 0 | 2 | 0 | 0 | 0.100 |")
        self.assertEqual(lines[4], "| 3 | `pkg.mod::s` | skipped | n/a | 0 | 0 | 1 | 0 | n/a |")

    def test_empty_report(self) -> None:
        self.assertEqual(json.loads(render_json([]))["tests"], [])
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
