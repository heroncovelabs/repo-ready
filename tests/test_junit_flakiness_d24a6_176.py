import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_176 import (
    ERROR,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    UnsafeXMLError,
    aggregate_results,
    classify_runs,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.5", classname: str = "pkg.mod") -> str:
    child = {
        PASSED: "",
        FAILED: '<failure message="boom">trace</failure>',
        ERROR: '<error message="crash"/>',
        SKIPPED: "<skipped/>",
    }[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{child}</testcase>'


def by_id(entries):
    return {entry.test_id: entry for entry in entries}


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            report(
                case("b", FAILED, "1.25"),
                case("a"),
                case("c", ERROR),
                case("d", SKIPPED),
                case("e", classname=""),
            )
        )
        self.assertEqual(
            results,
            [
                TestCaseResult("e", PASSED, 0.5),
                TestCaseResult("pkg.mod::a", PASSED, 0.5),
                TestCaseResult("pkg.mod::b", FAILED, 1.25),
                TestCaseResult("pkg.mod::c", ERROR, 0.5),
                TestCaseResult("pkg.mod::d", SKIPPED, 0.5),
            ],
        )

    def test_accepts_bare_testsuite_root_and_bytes(self) -> None:
        results = parse_junit_xml(b'<testsuite><testcase name="t"/></testsuite>')
        self.assertEqual(results, [TestCaseResult("t", PASSED, 0.0)])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(report()), [])
        self.assertEqual(classify_runs([report(), "<testsuites/>"]), [])

    def test_duplicate_test_keeps_most_severe_outcome(self) -> None:
        results = parse_junit_xml(report(case("t", FAILED, "2"), case("t", PASSED, "3")))
        self.assertEqual(results, [TestCaseResult("pkg.mod::t", FAILED, 3.0)])

    def test_rejects_entity_declarations(self) -> None:
        payload = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;&lol;">]>'
            '<testsuites><testsuite><testcase name="&lol2;"/></testsuite></testsuites>'
        )
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(payload)
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(b'<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>')
        with self.assertRaises(UnsafeXMLError):
            parse_junit_xml(payload.replace("1.0", '1.0" encoding="utf-16').encode("utf-16"))
        with self.assertRaises(UnsafeXMLError):
            classify_runs([report(case("t")), payload])

    def test_rejects_malformed_input(self) -> None:
        for document in ("<testsuites>", "<html/>", report('<testcase time="1"/>')):
            with self.subTest(document=document), self.assertRaises(JUnitParseError):
                parse_junit_xml(document)
        for time in ("abc", "-1", "nan"):
            with self.subTest(time=time), self.assertRaises(JUnitParseError):
                parse_junit_xml(report(case("t", time=time)))
        with self.assertRaises(TypeError):
            parse_junit_xml(None)  # type: ignore[arg-type]


class ClassifyTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        runs = [
            report(case("steady"), case("broken", FAILED), case("flip", FAILED), case("regress")),
            report(case("steady"), case("broken", ERROR), case("flip"), case("regress")),
            report(case("steady"), case("broken", FAILED), case("flip", FAILED), case("regress", FAILED)),
            report(case("steady"), case("broken", FAILED), case("flip"), case("regress", ERROR)),
        ]
        entries = by_id(classify_runs(runs))

        self.assertEqual(entries["pkg.mod::steady"].status, STABLE_PASS)
        self.assertEqual(entries["pkg.mod::broken"].status, STABLE_FAIL)
        self.assertEqual(entries["pkg.mod::flip"].status, FLAKY)
        self.assertEqual(entries["pkg.mod::regress"].status, NEWLY_REGRESSED)

        flip = entries["pkg.mod::flip"]
        self.assertEqual(flip.outcomes, (FAILED, PASSED, FAILED, PASSED))
        self.assertEqual(flip.transitions, 3)
        self.assertEqual(flip.flip_rate, Fraction(1))
        self.assertEqual(flip.pass_rate, Fraction(1, 2))

        regress = entries["pkg.mod::regress"]
        self.assertEqual((regress.passes, regress.failures, regress.transitions), (2, 2, 1))
        self.assertEqual(regress.flip_rate, Fraction(1, 3))

    def test_recovered_test_is_flaky_not_regressed(self) -> None:
        runs = [report(case("t")), report(case("t", FAILED)), report(case("t"))]
        self.assertEqual(classify_runs(runs)[0].status, FLAKY)

    def test_skipped_and_missing_runs_are_ignored(self) -> None:
        runs = [
            report(case("t"), case("ghost", SKIPPED)),
            report(case("t", SKIPPED), case("ghost", SKIPPED)),
            report(),
            report(case("t", FAILED, "9")),
        ]
        entries = by_id(classify_runs(runs))
        self.assertNotIn("pkg.mod::ghost", entries)
        entry = entries["pkg.mod::t"]
        self.assertEqual(entry.status, NEWLY_REGRESSED)
        self.assertEqual((entry.executed, entry.skipped), (2, 1))
        self.assertEqual(entry.pass_rate, Fraction(1, 2))
        self.assertEqual(entry.duration_p95, 9.0)

    def test_single_run_has_zero_flip_rate(self) -> None:
        entry = classify_runs([report(case("t", FAILED))])[0]
        self.assertEqual((entry.status, entry.flip_rate), (STABLE_FAIL, Fraction(0)))

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 22)]), 20.0)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        results = [
            [
                TestCaseResult("z_flaky", FAILED, 1.0),
                TestCaseResult("a_fail", FAILED, 1.0),
                TestCaseResult("b_fail", FAILED, 1.0),
                TestCaseResult("pass", PASSED, 1.0),
                TestCaseResult("half", PASSED, 1.0),
            ],
            [
                TestCaseResult("z_flaky", PASSED, 1.0),
                TestCaseResult("a_fail", FAILED, 1.0),
                TestCaseResult("pass", PASSED, 1.0),
                TestCaseResult("half", PASSED, 1.0),
            ],
            [
                TestCaseResult("z_flaky", FAILED, 1.0),
                TestCaseResult("a_fail", FAILED, 1.0),
                TestCaseResult("pass", PASSED, 1.0),
                TestCaseResult("half", FAILED, 1.0),
            ],
        ]
        ranked = [entry.test_id for entry in aggregate_results(results)]
        self.assertEqual(ranked, ["z_flaky", "half", "a_fail", "b_fail", "pass"])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(case("ok"), case("flip|pipe", FAILED, "0.25")),
            report(case("ok"), case("flip|pipe", PASSED, "1.5")),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report_a = classify_runs(self.runs)
        rendered = render_json(report_a)
        self.assertEqual(rendered, render_json(list(reversed(report_a))))
        payload = json.loads(rendered)
        self.assertEqual(
            payload["summary"],
            {"total": 2, FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["test_id"], "pkg.mod::flip|pipe")
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["flip_rate"], "1/1")
        self.assertEqual(first["duration_p95"], 1.5)
        self.assertEqual(rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith("| Rank | Test | Status |"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.mod::flip\\|pipe` | flaky | 1/2 (50.0%) | 1 | 1 | 2 | 1.500 |"
        )
        self.assertTrue(lines[3].startswith("| 2 | `pkg.mod::ok` | stable_pass |"))

    def test_empty_report_renders(self) -> None:
        self.assertIn("_no executed tests_", render_markdown([]))
        self.assertEqual(json.loads(render_json([]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
