import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o9b_119 import (
    FAILED,
    PASSED,
    SKIPPED,
    JUnitParseError,
    TestOutcome,
    analyze_junit_runs,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _suite(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0"?>\n<testsuites><testsuite name="ci">{body}</testsuite></testsuites>'


def _pass(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _fail(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure>x</failure></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def _by_id(report):
    return {item.identifier: item for item in report}


class ParseJUnitXmlTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _suite(
            _pass("a", "0.25"),
            _fail("b"),
            '<testcase name="c"><error type="E"/></testcase>',
            _skip("d"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestOutcome("pkg.a", PASSED, 0.25),
                TestOutcome("pkg.b", FAILED, 0.1),
                TestOutcome("c", FAILED, 0.0),
                TestOutcome("pkg.d", SKIPPED, 0.0),
            ],
        )

    def test_accepts_bytes_and_bare_testsuite_root(self) -> None:
        xml = b'<testsuite name="s"><testcase name="t" time="1"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestOutcome("t", PASSED, 1.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="e" tests="0"></testsuite>'), [])
        self.assertEqual(classify_runs([[], []]), [])
        self.assertEqual(json.loads(render_json([])), {"tests": []})
        self.assertEqual(len(render_markdown([]).splitlines()), 2)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "boom">]>'
            '<testsuites><testsuite name="&x;"/></testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b'<!DOCTYPE lol [<!ENTITY a "aaaa">]><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ["<testsuites>", "<report/>", '<testsuite><testcase time="x" name="t"/></testsuite>',
                        '<testsuite><testcase time="1"/></testsuite>', b"\xff\xfe"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyRunsTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            _suite(_pass("stable"), _fail("broken"), _pass("regress"), _pass("flaky"), _fail("fixed")),
            _suite(_pass("stable"), _fail("broken"), _pass("regress"), _fail("flaky"), _fail("fixed")),
            _suite(_pass("stable"), _fail("broken"), _fail("regress"), _pass("flaky"), _pass("fixed")),
            _suite(_pass("stable"), _fail("broken"), _fail("regress"), _fail("flaky"), _pass("fixed")),
        ]
        report = _by_id(analyze_junit_runs(runs))
        self.assertEqual(report["pkg.stable"].classification, "stable_pass")
        self.assertEqual(report["pkg.broken"].classification, "stable_fail")
        self.assertEqual(report["pkg.regress"].classification, "newly_regressed")
        self.assertEqual(report["pkg.flaky"].classification, "flaky")
        self.assertEqual(report["pkg.fixed"].classification, "flaky")
        self.assertEqual(report["pkg.flaky"].history, "PFPF")
        self.assertEqual(report["pkg.flaky"].flips, 3)
        self.assertEqual(report["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(report["pkg.stable"].pass_rate, Fraction(1))
        self.assertEqual(report["pkg.broken"].pass_rate, Fraction(0))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            _suite(_pass("t"), _skip("never")),
            _suite(_skip("t"), _skip("never")),
            _suite(_fail("t"), _pass("late")),
        ]
        report = _by_id(analyze_junit_runs(runs))
        t = report["pkg.t"]
        self.assertEqual((t.classification, t.history, t.skipped), ("newly_regressed", "PSF", 1))
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        never = report["pkg.never"]
        self.assertEqual((never.classification, never.pass_rate, never.duration_p95), ("not_run", None, None))
        late = report["pkg.late"]
        self.assertEqual((late.classification, late.history), ("stable_pass", "--P"))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [[TestOutcome("t", FAILED if n % 3 == 0 else PASSED, float(n))] for n in range(1, 21)]
        (item,) = classify_runs(runs)
        self.assertEqual(item.pass_rate, Fraction(14, 20))
        self.assertEqual(item.duration_p95, 19.0)
        (single,) = classify_runs([[TestOutcome("t", PASSED, 2.5)]])
        self.assertEqual(single.duration_p95, 2.5)

    def test_duplicate_cases_within_a_run_keep_worst_status(self) -> None:
        run = [TestOutcome("t", PASSED, 1.0), TestOutcome("t", FAILED, 3.0)]
        (item,) = classify_runs([run])
        self.assertEqual((item.classification, item.failed, item.duration_p95), ("stable_fail", 1, 3.0))

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        runs = [
            _suite(_pass("b"), _fail("a"), _pass("z"), _pass("y"), _fail("c")),
            _suite(_fail("b"), _fail("a"), _pass("z"), _pass("y"), _pass("c")),
            _suite(_pass("b"), _fail("a"), _pass("z"), _pass("y"), _fail("c")),
        ]
        order = [item.identifier for item in analyze_junit_runs(runs)]
        self.assertEqual(order, ["pkg.c", "pkg.b", "pkg.a", "pkg.y", "pkg.z"])


class RenderTests(unittest.TestCase):
    RUNS = [
        _suite(_pass("ok", "0.5"), _pass("flip|pipe", "1.0")),
        _suite(_pass("ok", "0.7"), _fail("flip|pipe", "2.0")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        first = render_json(report)
        self.assertEqual(first, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(first)
        self.assertEqual([t["identifier"] for t in data["tests"]], ["pkg.flip|pipe", "pkg.ok"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": "newly_regressed",
                "duration_p95": 2.0,
                "failed": 1,
                "flips": 1,
                "history": "PF",
                "identifier": "pkg.flip|pipe",
                "pass_rate": "1/2",
                "passed": 1,
                "skipped": 0,
            },
        )
        self.assertEqual(first, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.RUNS)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.flip\\|pipe` | newly_regressed | `PF` | 1 | 1 | 50.0% (1/2) | 2.000 |",
        )
        self.assertEqual(
            lines[3], "| 2 | `pkg.ok` | stable_pass | `PP` | 0 | 0 | 100.0% (2/2) | 0.700 |"
        )


if __name__ == "__main__":
    unittest.main()
