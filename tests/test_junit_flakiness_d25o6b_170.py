import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6b_170 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    "<failure>token=hunter2</failure></testcase>"
)
ERROR = '<testcase classname="pkg" name="{name}" time="{time}"><error/></testcase>'
SKIP = '<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


def run(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<testsuites><testsuite name=\"unit\">"
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def case(template: str, name: str, time: str = "1.0") -> str:
    return template.format(name=name, time=time)


class ParseJunitRunTest(unittest.TestCase):
    def test_parses_statuses_and_durations_sorted(self) -> None:
        results = parse_junit_run(
            run(
                case(PASS, "b", "0.5"),
                case(FAIL, "a", "2"),
                case(ERROR, "c"),
                case(SKIP, "d"),
            )
        )
        self.assertEqual(
            results,
            (
                CaseResult("pkg.a", "failed", 2.0),
                CaseResult("pkg.b", "passed", 0.5),
                CaseResult("pkg.c", "failed", 1.0),
                CaseResult("pkg.d", "skipped", 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = (
            '<ns:testsuite xmlns:ns="urn:x">'
            '<ns:testcase name="t"><ns:failure/></ns:testcase></ns:testsuite>'
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("t", "failed", None),))

    def test_repeated_case_keeps_worst_status_and_longest_time(self) -> None:
        results = parse_junit_run(run(case(PASS, "t", "3"), case(FAIL, "t", "1")))
        self.assertEqual(results, (CaseResult("pkg.t", "failed", 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(run()), ())

    def test_rejects_doctype_and_entity_declarations(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<testsuites><!ENTITY x 'y'></testsuites>",
            "<!-- c --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_malformed_input_without_echoing_content(self) -> None:
        for payload in ["", "<testsuites><testcase name='hunter2'>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_unexpected_root_and_bad_time(self) -> None:
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<report/>")
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(run(case(PASS, "t", "fast")))
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(run(case(PASS, "t", "-1")))

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                run(
                    case(PASS, "stable", "1"),
                    case(FAIL, "broken"),
                    case(PASS, "flaky", "1"),
                    case(PASS, "regressed"),
                    case(SKIP, "ignored"),
                    case(SKIP, "sometimes"),
                ),
                run(
                    case(PASS, "stable", "2"),
                    case(FAIL, "broken"),
                    case(FAIL, "flaky", "4"),
                    case(PASS, "regressed"),
                    case(SKIP, "ignored"),
                    case(PASS, "sometimes"),
                ),
                run(
                    case(PASS, "stable", "3"),
                    case(ERROR, "broken"),
                    case(PASS, "flaky", "2"),
                    case(FAIL, "regressed"),
                    case(SKIP, "ignored"),
                ),
            ]
        )
        self.by_id = {test.identifier: test for test in self.report.tests}

    def test_classifications(self) -> None:
        self.assertEqual(
            {name: test.classification for name, test in self.by_id.items()},
            {
                "pkg.stable": STABLE_PASS,
                "pkg.broken": STABLE_FAIL,
                "pkg.flaky": FLAKY,
                "pkg.regressed": NEWLY_REGRESSED,
                "pkg.sometimes": STABLE_PASS,
            },
        )
        self.assertEqual(self.report.always_skipped, ("pkg.ignored",))
        self.assertEqual(self.report.run_count, 3)

    def test_transition_patterns(self) -> None:
        patterns = {
            "PPFF": NEWLY_REGRESSED,
            "FFPP": FLAKY,
            "PFPF": FLAKY,
            "PSFF": NEWLY_REGRESSED,
            "PFSF": NEWLY_REGRESSED,
            "SSSP": STABLE_PASS,
            "FSSF": STABLE_FAIL,
        }
        templates = {"P": PASS, "F": FAIL, "S": SKIP}
        for pattern, expected in patterns.items():
            with self.subTest(pattern=pattern):
                report = classify_runs(
                    [run(case(templates[symbol], "t")) for symbol in pattern]
                )
                (test,) = report.tests
                self.assertEqual(test.classification, expected)
                self.assertEqual(test.history, pattern)

    def test_exact_pass_rates_flips_and_skips(self) -> None:
        flaky = self.by_id["pkg.flaky"]
        self.assertEqual(flaky.pass_rate, Fraction(2, 3))
        self.assertEqual((flaky.passes, flaky.failures, flaky.flips), (2, 1, 2))
        sometimes = self.by_id["pkg.sometimes"]
        self.assertEqual(sometimes.pass_rate, Fraction(1))
        self.assertEqual(sometimes.skips, 1)
        self.assertEqual(sometimes.history, "SP-")
        self.assertEqual(self.by_id["pkg.broken"].pass_rate, Fraction(0))

    def test_duration_p95_nearest_rank_excludes_skips(self) -> None:
        self.assertEqual(self.by_id["pkg.flaky"].duration_p95, 4.0)
        self.assertEqual(self.by_id["pkg.stable"].duration_p95, 3.0)
        times = [str(n) for n in range(1, 21)]
        report = classify_runs([run(case(PASS, "t", t)) for t in times])
        self.assertEqual(report.tests[0].duration_p95, 19.0)
        report = classify_runs([run('<testcase name="t"/>')])
        self.assertIsNone(report.tests[0].duration_p95)

    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        self.assertEqual(
            [test.identifier for test in self.report.tests],
            [
                "pkg.flaky",
                "pkg.regressed",
                "pkg.broken",
                "pkg.sometimes",
                "pkg.stable",
            ],
        )

    def test_no_runs_and_empty_runs(self) -> None:
        for reports in ([], [run(), "<testsuites/>"]):
            with self.subTest(reports=reports):
                report = classify_runs(reports)
                self.assertEqual(report.tests, ())
                self.assertEqual(report.always_skipped, ())
                self.assertIn("_no executed tests_", render_markdown(report))


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            run(case(PASS, "b|c", "0.25"), case(FAIL, "a"), case(SKIP, "s")),
            run(case(FAIL, "b|c", "0.5"), case(FAIL, "a"), case(SKIP, "s")),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(classify_runs(self.runs))
        self.assertEqual(text, render_json(classify_runs(list(self.runs))))
        data = json.loads(text)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["always_skipped"], ["pkg.s"])
        self.assertEqual(
            data["tests"][0],
            {
                "classification": NEWLY_REGRESSED,
                "duration_p95": 0.5,
                "failures": 1,
                "flips": 1,
                "history": "PF",
                "identifier": "pkg.b|c",
                "pass_rate": "1/2",
                "pass_rate_value": 0.5,
                "passes": 1,
                "rank": 1,
                "skips": 0,
            },
        )
        self.assertEqual(data["tests"][1]["identifier"], "pkg.a")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(classify_runs(self.runs)),
            "# Flaky test triage (2 runs)\n"
            "\n"
            "| Rank | Test | Classification | Pass rate | Failures | Flips "
            "| Skips | p95 (s) | History |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
            "| 1 | pkg.b\\|c | newly_regressed | 1/2 (50.00%) | 1 | 1 "
            "| 0 | 0.500 | `PF` |\n"
            "| 2 | pkg.a | stable_fail | 0/2 (0.00%) | 2 | 0 "
            "| 0 | 1.000 | `FF` |\n"
            "\n"
            "Always skipped:\n"
            "\n"
            "- pkg.s\n",
        )


if __name__ == "__main__":
    unittest.main()
