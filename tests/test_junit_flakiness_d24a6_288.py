import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24a6_288 import (
    FAILED,
    FLAKY,
    NEVER_EXECUTED,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    TestOutcome,
    UnsafeXMLError,
    aggregate_runs,
    analyze_junit_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, status: str = PASSED, time: str = "1.0") -> str:
    body = {
        PASSED: "",
        FAILED: "<failure message='boom'/>",
        SKIPPED: "<skipped/>",
    }[status]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{body}</testcase>'


def report(*cases: str) -> str:
    return f'<testsuites><testsuite name="suite">{"".join(cases)}</testsuite></testsuites>'


def run(**statuses: str) -> tuple[TestOutcome, ...]:
    return tuple(
        TestOutcome(identifier=name, status=status, duration=1.0)
        for name, status in statuses.items()
    )


class TestParse(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        outcomes = parse_junit_xml(
            report(
                case("b", FAILED, "2.5"),
                case("a"),
                case("c", SKIPPED, ""),
                '<testcase classname="pkg.mod" name="d"><error/></testcase>',
            )
        )
        self.assertEqual(
            outcomes,
            (
                TestOutcome("pkg.mod.a", PASSED, 1.0),
                TestOutcome("pkg.mod.b", FAILED, 2.5),
                TestOutcome("pkg.mod.c", SKIPPED, 0.0),
                TestOutcome("pkg.mod.d", FAILED, 0.0),
            ),
        )

    def test_single_testsuite_root_and_namespaces(self) -> None:
        xml = '<testsuite xmlns="urn:x"><testcase name="t"><skipped/></testcase></testsuite>'
        self.assertEqual(parse_junit_xml(xml), (TestOutcome("t", SKIPPED, 0.0),))

    def test_repeated_case_keeps_most_severe_status(self) -> None:
        outcomes = parse_junit_xml(report(case("a", PASSED, "3"), case("a", FAILED, "1")))
        self.assertEqual(outcomes, (TestOutcome("pkg.mod.a", FAILED, 3.0),))

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml('<testsuite name="s" tests="0"></testsuite>'), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuites/>"]), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(UnsafeXMLError):
                    parse_junit_xml(payload)

    def test_rejects_invalid_reports(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_xml(payload)
        with self.assertRaises(ValueError):
            parse_junit_xml(report(case("a", PASSED, "-1")))
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")  # type: ignore[arg-type]


class TestAggregate(unittest.TestCase):
    def classify(self, *statuses: str) -> str:
        (history,) = aggregate_runs(run(t=status) for status in statuses)
        return history.classification

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(self.classify(PASSED, PASSED, PASSED), STABLE_PASS)
        self.assertEqual(self.classify(FAILED, FAILED), STABLE_FAIL)
        self.assertEqual(self.classify(PASSED, PASSED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(PASSED, FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED), FLAKY)
        self.assertEqual(self.classify(FAILED, PASSED, FAILED), FLAKY)

    def test_skipped_runs_are_ignored(self) -> None:
        self.assertEqual(self.classify(PASSED, SKIPPED, FAILED), NEWLY_REGRESSED)
        self.assertEqual(self.classify(SKIPPED, PASSED, SKIPPED), STABLE_PASS)
        (history,) = aggregate_runs([run(t=SKIPPED), run(t=SKIPPED)])
        self.assertEqual(history.classification, NEVER_EXECUTED)
        self.assertIsNone(history.pass_rate)
        self.assertIsNone(history.duration_p95)
        self.assertEqual(history.skipped, 2)

    def test_exact_pass_rate_and_counts(self) -> None:
        (history,) = aggregate_runs(
            run(t=status) for status in (PASSED, FAILED, SKIPPED, PASSED, PASSED)
        )
        self.assertEqual(history.pass_rate, Fraction(3, 4))
        self.assertEqual((history.passed, history.failed, history.skipped), (3, 1, 1))
        self.assertEqual(history.transitions, 2)
        self.assertEqual(
            history.statuses, (PASSED, FAILED, SKIPPED, PASSED, PASSED)
        )

    def test_duration_p95_nearest_rank_excludes_skipped(self) -> None:
        runs = [
            (TestOutcome("t", PASSED, float(seconds)),) for seconds in range(1, 21)
        ]
        runs.append((TestOutcome("t", SKIPPED, 999.0),))
        (history,) = aggregate_runs(runs)
        self.assertEqual(history.duration_p95, 19.0)

    def test_missing_from_run_and_ranking(self) -> None:
        histories = aggregate_runs(
            [
                run(steady=PASSED, broken=FAILED, flip=PASSED, regress=PASSED),
                run(steady=PASSED, broken=FAILED, flip=FAILED),
                run(steady=PASSED, broken=FAILED, flip=PASSED, regress=FAILED),
            ]
        )
        self.assertEqual(
            [(h.identifier, h.classification) for h in histories],
            [
                ("flip", FLAKY),
                ("regress", NEWLY_REGRESSED),
                ("broken", STABLE_FAIL),
                ("steady", STABLE_PASS),
            ],
        )
        self.assertEqual(histories[1].statuses, (PASSED, FAILED))


class TestRender(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = analyze_junit_runs(
            [
                report(case("a"), case("b|c"), case("z")),
                report(case("a", FAILED, "4"), case("b|c"), case("z", FAILED)),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.histories)
        self.assertEqual(text, render_json(reversed(self.histories)))
        data = json.loads(text)
        self.assertEqual(data["summary"], {NEWLY_REGRESSED: 2, STABLE_PASS: 1})
        self.assertEqual(
            [test["identifier"] for test in data["tests"]],
            ["pkg.mod.a", "pkg.mod.z", "pkg.mod.b|c"],
        )
        self.assertEqual(data["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(data["tests"][0]["duration_p95"], 4.0)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.histories).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[2],
            "| 1 | `pkg.mod.a` | newly_regressed | 50.0% | 1 | 1 | 0 | 1 | 4.000 |",
        )
        self.assertIn("`pkg.mod.b\\|c`", lines[4])

    def test_empty_render(self) -> None:
        self.assertEqual(json.loads(render_json(())), {"summary": {}, "tests": []})
        self.assertEqual(len(render_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
