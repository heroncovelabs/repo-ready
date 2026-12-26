import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o8a_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    CaseResult,
    analyze_junit_runs,
    classify_history,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, body: str = "", time: str = "0.1") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


def suite(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'
    )


FAIL = '<failure message="boom">trace</failure>'
ERROR = '<error message="crash"/>'
SKIP = "<skipped/>"


class TestParse(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            suite(case("a"), case("b", FAIL, "1.5"), case("c", ERROR), case("d", SKIP))
        )
        self.assertEqual(
            results,
            {
                "pkg.T::a": CaseResult(PASSED, 0.1),
                "pkg.T::b": CaseResult(FAILED, 1.5),
                "pkg.T::c": CaseResult(FAILED, 0.1),
                "pkg.T::d": CaseResult(SKIPPED, 0.1),
            },
        )

    def test_bare_testsuite_root_and_missing_time(self) -> None:
        results = parse_junit_xml('<testsuite><testcase name="solo"/></testsuite>')
        self.assertEqual(results, {"solo": CaseResult(PASSED, 0.0)})

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml(suite()), {})

    def test_duplicate_case_failure_wins(self) -> None:
        results = parse_junit_xml(suite(case("a", time="1"), case("a", FAIL, "2")))
        self.assertEqual(results, {"pkg.T::a": CaseResult(FAILED, 3.0)})

    def test_rejects_entity_payloads(self) -> None:
        billion_laughs = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites>&lol2;</testsuites>"
        )
        external = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuite>&xxe;</testsuite>"
        )
        for payload in (billion_laughs, external, billion_laughs.encode()):
            with self.assertRaises(JUnitParseError):
                parse_junit_xml(payload)

    def test_rejects_lowercase_doctype(self) -> None:
        with self.assertRaises(JUnitParseError):
            parse_junit_xml("<!doctype testsuites><testsuites/>")

    def test_rejects_doctype_hidden_by_utf16_encoding(self) -> None:
        payload = (
            '<?xml version="1.0" encoding="UTF-16"?>'
            '<!DOCTYPE t [<!ENTITY a "x">]>'
            '<testsuite><testcase name="&a;"/></testsuite>'
        ).encode("utf-16")
        with self.assertRaises(JUnitParseError):
            parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            suite('<testcase classname="x"/>'),
            suite(case("a", time="soon")),
            suite(case("a", time="-1")),
        ):
            with self.assertRaises(JUnitParseError, msg=payload):
                parse_junit_xml(payload)


class TestClassify(unittest.TestCase):
    def test_classify_history(self) -> None:
        self.assertEqual(classify_history([PASSED, PASSED]), STABLE_PASS)
        self.assertEqual(classify_history([FAILED, FAILED]), STABLE_FAIL)
        self.assertEqual(classify_history([PASSED, FAILED, FAILED]), NEWLY_REGRESSED)
        self.assertEqual(classify_history([PASSED, FAILED, PASSED]), FLAKY)
        self.assertEqual(classify_history([FAILED, PASSED]), FLAKY)
        with self.assertRaises(ValueError):
            classify_history([])

    def test_duration_p95_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([]), 0.0)
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(n) for n in range(20, 0, -1)]), 19.0)
        self.assertEqual(duration_p95([float(n) for n in range(1, 22)]), 20.0)

    def test_multi_run_transitions(self) -> None:
        runs = [
            suite(case("ok"), case("bad", FAIL), case("flip"), case("reg", time="1")),
            suite(case("ok"), case("bad", FAIL), case("flip", FAIL), case("reg", time="2")),
            suite(case("ok"), case("bad", FAIL), case("flip"), case("reg", FAIL, "4")),
        ]
        report = analyze_junit_runs(runs)
        by_id = {entry.test_id: entry for entry in report.tests}
        self.assertEqual(report.runs, 3)
        self.assertEqual(
            [entry.test_id for entry in report.tests],
            ["pkg.T::flip", "pkg.T::reg", "pkg.T::bad", "pkg.T::ok"],
        )
        flip = by_id["pkg.T::flip"]
        self.assertEqual(flip.classification, FLAKY)
        self.assertEqual(flip.flips, 2)
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.history, (PASSED, FAILED, PASSED))
        reg = by_id["pkg.T::reg"]
        self.assertEqual(reg.classification, NEWLY_REGRESSED)
        self.assertEqual(reg.duration_p95, 4.0)
        self.assertEqual(by_id["pkg.T::bad"].classification, STABLE_FAIL)
        self.assertEqual(by_id["pkg.T::bad"].pass_rate, Fraction(0))
        self.assertEqual(by_id["pkg.T::ok"].classification, STABLE_PASS)
        self.assertEqual(by_id["pkg.T::ok"].pass_rate, Fraction(1))

    def test_skipped_runs_are_ignored(self) -> None:
        report = analyze_junit_runs(
            [
                suite(case("a"), case("never", SKIP)),
                suite(case("a", SKIP), case("never", SKIP)),
                suite(case("a")),
            ]
        )
        self.assertEqual(report.skipped_only, ("pkg.T::never",))
        (entry,) = report.tests
        self.assertEqual(entry.classification, STABLE_PASS)
        self.assertEqual((entry.executed, entry.skipped), (2, 1))
        self.assertEqual(entry.pass_rate, Fraction(1))

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", suite()])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("No executed tests found.", render_markdown(report))
        self.assertEqual(analyze_junit_runs([]).runs, 0)


class TestRender(unittest.TestCase):
    RUNS = [
        suite(case("b|pipe", FAIL), case("a"), case("c", SKIP)),
        suite(case("a", FAIL), case("b|pipe", FAIL), case("c", SKIP)),
        suite(case("a"), case("b|pipe", FAIL)),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        text = render_json(analyze_junit_runs(self.RUNS))
        self.assertEqual(text, render_json(analyze_junit_runs(self.RUNS)))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 1, STABLE_PASS: 0},
        )
        self.assertEqual(data["skipped_only"], ["pkg.T::c"])
        first, second = data["tests"]
        self.assertEqual(first["test_id"], "pkg.T::a")
        self.assertEqual(first["pass_rate"], "2/3")
        self.assertEqual(first["pass_rate_pct"], 66.67)
        self.assertEqual(second["test_id"], "pkg.T::b|pipe")
        self.assertEqual(second["pass_rate"], "0/3")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        self.assertEqual(
            markdown.splitlines()[4:8],
            [
                "| Rank | Test | Classification | Flips | Failed | Pass rate | p95 (s) |",
                "| ---: | --- | --- | ---: | ---: | ---: | ---: |",
                "| 1 | `pkg.T::a` | flaky | 2 | 1 | 2/3 | 0.100 |",
                "| 2 | `pkg.T::b\\|pipe` | stable_fail | 0 | 3 | 0/3 | 0.100 |",
            ],
        )
        self.assertIn("- `pkg.T::c`", markdown)


if __name__ == "__main__":
    unittest.main()
