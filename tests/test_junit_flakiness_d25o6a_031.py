import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_031 import (
    FAILED,
    PASSED,
    SKIPPED,
    CaseResult,
    JunitParseError,
    analyze_junit_runs,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def _report(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "0.1") -> str:
    return f"<testcase classname='pkg.T' name='{name}' time='{time}'/>"


def _fail(name: str, time: str = "0.1") -> str:
    return (
        f"<testcase classname='pkg.T' name='{name}' time='{time}'>"
        "<failure message='boom'/></testcase>"
    )


def _skip(name: str) -> str:
    return f"<testcase classname='pkg.T' name='{name}'><skipped/></testcase>"


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = _report(
            _ok("a", "1.5"),
            _fail("b"),
            "<testcase name='c'><error/></testcase>",
            _skip("d"),
        )
        self.assertEqual(
            parse_junit_xml(xml),
            (
                CaseResult("pkg.T::a", PASSED, 1.5),
                CaseResult("pkg.T::b", FAILED, 0.1),
                CaseResult("c", FAILED, 0.0),
                CaseResult("pkg.T::d", SKIPPED, 0.0),
            ),
        )

    def test_accepts_bytes_and_single_testsuite_root(self) -> None:
        xml = b"<?xml version='1.0'?><testsuite><testcase name='x'/></testsuite>"
        self.assertEqual(parse_junit_xml(xml), (CaseResult("x", PASSED, 0.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'boom'>]>"
            "<testsuites><testcase name='&x;'/></testsuites>",
            "<!doctype testsuites><testsuites/>",
            "<testsuites><!-- <!ENTITY sneaky 'x'> --></testsuites>",
            b"<!DOCTYPE t SYSTEM 'file:///etc/passwd'><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JunitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_reports(self) -> None:
        for payload in [
            "",
            "<testsuites>",
            "<html/>",
            "<testsuites><testcase/></testsuites>",
            "<testsuites><testcase name='a' time='-1'/></testsuites>",
            "<testsuites><testcase name='a' time='nan'/></testsuites>",
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JunitParseError):
                    parse_junit_xml(payload)


class ClassificationTests(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            _report(_ok("stable", "1"), _fail("broken"), _ok("flip", "1"), _ok("regress"), _skip("gone")),
            _report(_ok("stable", "2"), _fail("broken"), _fail("flip", "2"), _ok("regress"), _skip("gone")),
            _report(_ok("stable", "3"), _fail("broken"), _ok("flip", "3"), _fail("regress")),
            _report(_ok("stable", "4"), _fail("broken"), _skip("flip"), _fail("regress")),
        ]
        self.report = analyze_junit_runs(runs)
        self.by_id = {item.test_id: item for item in self.report.tests}

    def test_classifies_multi_run_transitions(self) -> None:
        classes = {key: item.classification for key, item in self.by_id.items()}
        self.assertEqual(
            classes,
            {
                "pkg.T::stable": "stable_pass",
                "pkg.T::broken": "stable_fail",
                "pkg.T::flip": "flaky",
                "pkg.T::regress": "newly_regressed",
            },
        )
        self.assertEqual(self.by_id["pkg.T::flip"].transitions, 2)
        self.assertEqual(self.by_id["pkg.T::regress"].transitions, 1)

    def test_exact_pass_rates_and_p95(self) -> None:
        flip = self.by_id["pkg.T::flip"]
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.skipped, 1)
        self.assertEqual(flip.duration_p95, 3.0)
        self.assertEqual(self.by_id["pkg.T::regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.by_id["pkg.T::stable"].duration_p95, 4.0)

    def test_skipped_only_tests_listed_separately(self) -> None:
        self.assertEqual(self.report.skipped_only, ("pkg.T::gone",))
        self.assertNotIn("pkg.T::gone", self.by_id)

    def test_ranked_by_transitions_then_failures(self) -> None:
        self.assertEqual(
            [item.test_id for item in self.report.tests],
            ["pkg.T::flip", "pkg.T::regress", "pkg.T::broken", "pkg.T::stable"],
        )

    def test_fail_then_recover_is_flaky(self) -> None:
        report = analyze_runs(
            [[CaseResult("t", FAILED, 0.0)], [CaseResult("t", PASSED, 0.0)]]
        )
        self.assertEqual(report.tests[0].classification, "flaky")

    def test_duplicate_cases_in_a_run_keep_worst_outcome(self) -> None:
        run = [CaseResult("t", PASSED, 1.0), CaseResult("t", FAILED, 2.0)]
        stats = analyze_runs([run]).tests[0]
        self.assertEqual((stats.failed, stats.passed, stats.duration_p95), (1, 0, 2.0))

    def test_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(i))] for i in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)

    def test_empty_runs(self) -> None:
        report = analyze_junit_runs(["<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (2, (), ()))
        self.assertIn("No executed tests.", render_markdown(report))


class RenderTests(unittest.TestCase):
    def test_json_is_deterministic_and_sorted(self) -> None:
        runs_a = [_report(_ok("b"), _fail("a")), _report(_fail("b"), _ok("a"))]
        runs_b = [_report(_fail("a"), _ok("b")), _report(_ok("a"), _fail("b"))]
        text = render_json(analyze_junit_runs(runs_a))
        self.assertEqual(text, render_json(analyze_junit_runs(runs_b)))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual([t["test_id"] for t in data["tests"]], ["pkg.T::a", "pkg.T::b"])
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["pass_rate_pct"], 50.0)
        self.assertEqual(data["summary"]["flaky"], 1)
        self.assertEqual(data["summary"]["newly_regressed"], 1)

    def test_markdown_table(self) -> None:
        runs = [
            _report(_ok("x|y"), _ok("ok"), _skip("s")),
            _report(_fail("x|y", "0.25"), _ok("ok")),
        ]
        markdown = render_markdown(analyze_junit_runs(runs))
        lines = markdown.splitlines()
        header = lines.index(
            "| Rank | Test | Classification | Pass rate | Failures | Transitions | p95 (s) |"
        )
        self.assertEqual(
            lines[header + 2],
            "| 1 | `pkg.T::x\\|y` | newly_regressed | 1/2 | 1 | 1 | 0.250 |",
        )
        self.assertEqual(
            lines[header + 3], "| 2 | `pkg.T::ok` | stable_pass | 1/1 | 0 | 0 | 0.100 |"
        )
        self.assertIn("- `pkg.T::s`", lines)
        self.assertTrue(markdown.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
