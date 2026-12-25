import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o3_067 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    TestResult,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = '<testcase classname="pkg" name="{name}" time="{time}"><failure>token=hunter2</failure></testcase>'
ERROR = '<testcase classname="pkg" name="{name}" time="{time}"><error/></testcase>'
SKIP = '<testcase classname="pkg" name="{name}" time="{time}"><skipped/></testcase>'


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="unit">{body}</testsuite></testsuites>'


def case(template: str, name: str, time: str = "1.0") -> str:
    return template.format(name=name, time=time)


class ParseJunitRunTest(unittest.TestCase):
    def test_statuses_durations_and_sorting(self) -> None:
        results = parse_junit_run(
            junit(
                case(SKIP, "c", "0"),
                case(FAIL, "b", "2.5"),
                case(ERROR, "d"),
                case(PASS, "a", "0.25"),
            )
        )
        self.assertEqual(
            results,
            (
                TestResult("pkg.a", "passed", 0.25),
                TestResult("pkg.b", "failed", 2.5),
                TestResult("pkg.c", "skipped", 0.0),
                TestResult("pkg.d", "failed", 1.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t" time="3"/></testsuite>'
        self.assertEqual(parse_junit_run(xml), (TestResult("t", "passed", 3.0),))

    def test_repeated_case_in_one_run_merges_to_failure(self) -> None:
        results = parse_junit_run(junit(case(PASS, "a", "1"), case(FAIL, "a", "4")))
        self.assertEqual(results, (TestResult("pkg.a", "failed", 4.0),))

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(junit()), ())

    def test_rejects_doctype_and_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!doctype testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- c --></testsuites><!ENTITY x "y">',
            '<!-- leading comment --><!DOCTYPE testsuites><testsuites/>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_and_invalid_documents(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase></testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(junit(case(PASS, "a", "soon")))
        with self.assertRaisesRegex(ValueError, "time"):
            parse_junit_run(junit(case(PASS, "a", "-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]

    def test_error_messages_do_not_leak_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites>hunter2<</testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))


class ClassifyRunsTest(unittest.TestCase):
    def analyze(self, *runs: list[str]):
        report = analyze_junit_runs([junit(*run) for run in runs])
        return report, {test.identifier: test for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        report, tests = self.analyze(
            [case(PASS, "ok"), case(FAIL, "bad"), case(PASS, "reg"), case(PASS, "flip")],
            [case(PASS, "ok"), case(FAIL, "bad"), case(PASS, "reg"), case(FAIL, "flip")],
            [case(PASS, "ok"), case(FAIL, "bad"), case(FAIL, "reg"), case(PASS, "flip")],
            [case(PASS, "ok"), case(FAIL, "bad"), case(FAIL, "reg"), case(FAIL, "flip")],
        )
        self.assertEqual(report.run_count, 4)
        self.assertEqual(tests["pkg.ok"].classification, STABLE_PASS)
        self.assertEqual(tests["pkg.bad"].classification, STABLE_FAIL)
        self.assertEqual(tests["pkg.reg"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["pkg.flip"].classification, FLAKY)

        self.assertEqual(tests["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(tests["pkg.bad"].pass_rate, Fraction(0))
        self.assertEqual(tests["pkg.reg"].pass_rate, Fraction(1, 2))
        self.assertEqual(tests["pkg.reg"].flip_rate, Fraction(1, 3))
        self.assertEqual(tests["pkg.flip"].flip_rate, Fraction(1))
        self.assertEqual(tests["pkg.flip"].history, "PFPF")

        ranked = [test.identifier for test in report.tests]
        self.assertEqual(ranked, ["pkg.flip", "pkg.reg", "pkg.bad", "pkg.ok"])

    def test_recovery_after_failure_is_flaky(self) -> None:
        _, tests = self.analyze([case(FAIL, "a")], [case(PASS, "a")])
        self.assertEqual(tests["pkg.a"].classification, FLAKY)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        report, tests = self.analyze(
            [case(PASS, "a", "1"), case(SKIP, "never")],
            [case(SKIP, "a", "0")],
            [case(PASS, "other")],
            [case(FAIL, "a", "3")],
        )
        test = tests["pkg.a"]
        self.assertEqual(test.history, "PS-F")
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.duration_p95, 3.0)
        self.assertEqual(report.never_executed, ("pkg.never",))
        self.assertNotIn("pkg.never", tests)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[case(PASS, "a", str(seconds))] for seconds in range(20, 0, -1)]
        _, tests = self.analyze(*runs)
        self.assertEqual(tests["pkg.a"].duration_p95, 19.0)
        _, tests = self.analyze([case(PASS, "a", "2")], [case(PASS, "a", "7")])
        self.assertEqual(tests["pkg.a"].duration_p95, 7.0)

    def test_empty_suites(self) -> None:
        report = analyze_junit_runs([junit(), "<testsuites/>"])
        self.assertEqual((report.run_count, report.tests, report.never_executed), (2, (), ()))
        self.assertEqual(analyze_junit_runs([]).run_count, 0)


class RenderTest(unittest.TestCase):
    RUNS = [
        junit(case(PASS, "a|b", "0.5"), case(FAIL, "z"), case(PASS, "f")),
        junit(case(PASS, "a|b", "0.5"), case(FAIL, "z"), case(FAIL, "f")),
        junit(case(PASS, "a|b", "0.5"), case(FAIL, "z"), case(PASS, "f")),
    ]

    def test_json_is_sorted_ranked_and_deterministic(self) -> None:
        report = analyze_junit_runs(self.RUNS)
        text = render_json(report)
        self.assertEqual(text, render_json(analyze_junit_runs(list(self.RUNS))))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(
            [(t["rank"], t["identifier"]) for t in data["tests"]],
            [(1, "pkg.f"), (2, "pkg.z"), (3, "pkg.a|b")],
        )
        flaky = data["tests"][0]
        self.assertEqual(flaky["classification"], FLAKY)
        self.assertEqual(flaky["pass_rate"], "0.666667")
        self.assertEqual(flaky["pass_rate_exact"], "2/3")
        self.assertEqual(flaky["flip_rate_exact"], "1/1")
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        markdown = render_markdown(analyze_junit_runs(self.RUNS))
        lines = markdown.splitlines()
        self.assertEqual(lines[0], "# Flaky test triage (3 runs)")
        self.assertEqual(
            lines[4], "| 1 | pkg.f | flaky | 66.67% | 2 | 1 | 0 | 100.00% | 1.000 | `PFP` |"
        )
        self.assertIn("| 3 | pkg.a\\|b | stable_pass |", lines[6])
        self.assertTrue(markdown.endswith("\n"))

    def test_markdown_empty_and_never_executed(self) -> None:
        markdown = render_markdown(analyze_junit_runs([junit(case(SKIP, "s"))]))
        self.assertIn("_no executed tests_", markdown)
        self.assertIn("- pkg.s", markdown)


if __name__ == "__main__":
    unittest.main()
