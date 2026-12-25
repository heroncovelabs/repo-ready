import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_150 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def report(*cases: str) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<testsuites><testsuite name="unit">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def passing(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def failing(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg" name="{name}" time="{time}">'
        '<failure message="boom">token=hunter2</failure></testcase>'
    )


def skipped(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class ParseJunitRunTest(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            report(
                passing("a", "0.5"),
                failing("b"),
                '<testcase classname="pkg" name="c"><error/></testcase>',
                skipped("d"),
            )
        )
        self.assertEqual(results["pkg.a"].status, PASSED)
        self.assertEqual(results["pkg.a"].duration, 0.5)
        self.assertEqual(results["pkg.b"].status, FAILED)
        self.assertEqual(results["pkg.c"].status, FAILED)
        self.assertEqual(results["pkg.d"].status, SKIPPED)
        self.assertEqual(results["pkg.d"].duration, 0.0)

    def test_single_testsuite_root_and_namespaces(self) -> None:
        results = parse_junit_run(
            '<testsuite xmlns="urn:x"><testcase name="t"><failure/></testcase></testsuite>'
        )
        self.assertEqual(results["t"].status, FAILED)

    def test_duplicate_identifier_keeps_most_severe(self) -> None:
        results = parse_junit_run(report(failing("a", "0.2"), passing("a", "0.3")))
        self.assertEqual(results["pkg.a"].status, FAILED)
        self.assertEqual(results["pkg.a"].duration, 0.3)

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run(report()), {})
        self.assertEqual(classify_runs([report(), "<testsuite tests='0'/>"]), ())

    def test_rejects_entity_and_doctype_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!doctype testsuites><testsuites/>',
            '<testsuites><!-- <!ENTITY x "y"> --></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_rejects_invalid_input(self) -> None:
        for payload in ["", "   ", "<testsuites>", "<html/>"]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "invalid time"):
            parse_junit_run(report(passing("a", "-1")))
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class ClassifyRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(passing("ok"), failing("broken"), passing("regress"),
                   passing("flaky"), passing("recovered"), skipped("skip")),
            report(passing("ok"), failing("broken"), passing("regress"),
                   failing("flaky"), failing("recovered"), skipped("skip")),
            report(passing("ok"), failing("broken"), failing("regress"),
                   passing("flaky"), passing("recovered")),
            report(passing("ok"), failing("broken"), failing("regress"),
                   failing("flaky"), passing("recovered")),
        ]
        self.tests = {test.identifier: test for test in classify_runs(self.runs)}

    def test_multi_run_transitions(self) -> None:
        expected = {
            "pkg.ok": (STABLE_PASS, 0),
            "pkg.broken": (STABLE_FAIL, 0),
            "pkg.regress": (NEWLY_REGRESSED, 1),
            "pkg.flaky": (FLAKY, 3),
            "pkg.recovered": (FLAKY, 2),
        }
        actual = {
            name: (test.classification, test.flips) for name, test in self.tests.items()
        }
        self.assertEqual(actual, expected)
        self.assertEqual(self.tests["pkg.flaky"].history, "PFPF")

    def test_exact_pass_rates(self) -> None:
        self.assertEqual(self.tests["pkg.ok"].pass_rate, Fraction(1))
        self.assertEqual(self.tests["pkg.broken"].pass_rate, Fraction(0))
        self.assertEqual(self.tests["pkg.regress"].pass_rate, Fraction(1, 2))
        self.assertEqual(self.tests["pkg.recovered"].pass_rate, Fraction(3, 4))

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        runs = [
            report(passing("t")),
            report(skipped("t")),
            report(),
            report(failing("t")),
        ]
        (test,) = classify_runs(runs)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.history, "PS-F")
        self.assertEqual(test.flips, 1)

    def test_never_executed_tests_are_omitted(self) -> None:
        self.assertNotIn("pkg.skip", self.tests)

    def test_single_failure_is_stable_fail_not_regression(self) -> None:
        (test,) = classify_runs([report(skipped("t")), report(failing("t"))])
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [report(passing("t", str(t))) for t in range(1, 21)]
        (test,) = classify_runs(runs)
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = classify_runs([report(passing("t", "0.25"))])
        self.assertEqual(single.duration_p95, 0.25)

    def test_ranking_by_flips_then_failures_then_name(self) -> None:
        ranked = [test.identifier for test in classify_runs(self.runs)]
        self.assertEqual(
            ranked,
            ["pkg.flaky", "pkg.recovered", "pkg.regress", "pkg.broken", "pkg.ok"],
        )


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            report(passing("b|pipe"), failing("a")),
            report(failing("b|pipe"), failing("a")),
        ]

    def test_json_is_sorted_and_deterministic(self) -> None:
        tests = classify_runs(self.runs)
        rendered = to_json(tests)
        self.assertEqual(rendered, to_json(classify_runs(list(self.runs))))
        payload = json.loads(rendered)
        self.assertEqual(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", rendered
        )
        first = payload["tests"][0]
        self.assertEqual(first["identifier"], "pkg.b|pipe")
        self.assertEqual(first["classification"], NEWLY_REGRESSED)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(payload["tests"][1]["classification"], STABLE_FAIL)

    def test_empty_json(self) -> None:
        self.assertEqual(json.loads(to_json(())), {"tests": []})

    def test_markdown_table(self) -> None:
        rendered = to_markdown(classify_runs(self.runs))
        lines = rendered.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2],
            "| 1 | pkg.b\\|pipe | newly_regressed | 1/2 (50.0%) | 1 | 1 | 0.100 | `PF` |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | pkg.a | stable_fail | 0/2 (0.0%) | 2 | 0 | 0.100 | `FF` |",
        )
        self.assertEqual(len(lines), 4)


if __name__ == "__main__":
    unittest.main()
