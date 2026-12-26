import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7c_131 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitFlakinessError,
    aggregate_runs,
    classify_history,
    duration_p95,
    parse_junit_xml,
    render_json,
    render_markdown,
)

PASS = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<failure message="boom"/></testcase>'
)
ERROR = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<error type="RuntimeError"/></testcase>'
)
SKIP = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    "<skipped/></testcase>"
)


def report(*cases: str) -> str:
    body = "".join(cases)
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="unit">'
        f"{body}</testsuite></testsuites>"
    )


def case(template: str, name: str, time: str = "0.1") -> str:
    return template.format(name=name, time=time)


class ParseJUnitXmlTest(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        cases = parse_junit_xml(
            report(
                case(PASS, "ok", "1.5"),
                case(FAIL, "bad"),
                case(ERROR, "err"),
                case(SKIP, "skip"),
            )
        )
        self.assertEqual(
            [(c.identifier, c.outcome) for c in cases],
            [
                ("pkg.ok", PASSED),
                ("pkg.bad", FAILED),
                ("pkg.err", FAILED),
                ("pkg.skip", SKIPPED),
            ],
        )
        self.assertEqual(cases[0].duration, 1.5)

    def test_accepts_bare_testsuite_root(self) -> None:
        cases = parse_junit_xml(b'<testsuite><testcase name="solo"/></testsuite>')
        self.assertEqual([(c.identifier, c.duration) for c in cases], [("solo", 0.0)])

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), ())
        self.assertEqual(parse_junit_xml(report()), ())

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<!ENTITY x "boom"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_entity_payload_in_non_utf8_encoding(self) -> None:
        payload = (
            '<?xml version="1.0" encoding="UTF-16"?>'
            '<!DOCTYPE t [<!ENTITY x "boom">]>'
            '<testsuites><testcase name="&x;"/></testsuites>'
        ).encode("utf-16")
        with self.assertRaisesRegex(JUnitFlakinessError, "DOCTYPE/ENTITY"):
            parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in (
            "<testsuites>",
            "<report/>",
            report('<testcase name="t" time="soon"/>'),
            report('<testcase name="t" time="-1"/>'),
            report("<testcase/>"),
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitFlakinessError):
                    parse_junit_xml(payload)


class ClassifyHistoryTest(unittest.TestCase):
    def test_transitions(self) -> None:
        cases = {
            (PASSED, PASSED, PASSED): STABLE_PASS,
            (FAILED, FAILED): STABLE_FAIL,
            (PASSED, PASSED, FAILED, FAILED): NEWLY_REGRESSED,
            (PASSED, FAILED, PASSED): FLAKY,
            (FAILED, PASSED): FLAKY,
            (PASSED, FAILED, PASSED, FAILED): FLAKY,
        }
        for history, expected in cases.items():
            with self.subTest(history=history):
                self.assertEqual(classify_history(history), expected)

    def test_skipped_runs_are_ignored(self) -> None:
        self.assertEqual(classify_history((PASSED, SKIPPED, PASSED)), STABLE_PASS)
        self.assertEqual(
            classify_history((PASSED, SKIPPED, FAILED)), NEWLY_REGRESSED
        )
        self.assertIsNone(classify_history((SKIPPED, SKIPPED)))
        self.assertIsNone(classify_history(()))


class DurationP95Test(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        self.assertEqual(duration_p95([3.0]), 3.0)
        self.assertEqual(duration_p95([float(i) for i in range(1, 21)]), 19.0)
        self.assertEqual(duration_p95([float(i) for i in range(21, 0, -1)]), 20.0)

    def test_empty_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            duration_p95([])


class AggregateRunsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            (
                "run-1",
                report(
                    case(PASS, "flip", "1.0"),
                    case(PASS, "regress"),
                    case(FAIL, "broken"),
                    case(PASS, "steady"),
                    case(SKIP, "ignored"),
                ),
            ),
            (
                "run-2",
                report(
                    case(FAIL, "flip", "2.0"),
                    case(FAIL, "regress"),
                    case(FAIL, "broken"),
                    case(SKIP, "steady"),
                    case(SKIP, "ignored"),
                ),
            ),
            (
                "run-3",
                report(
                    case(PASS, "flip", "3.0"),
                    case(FAIL, "regress"),
                    case(ERROR, "broken"),
                    case(PASS, "steady"),
                ),
            ),
        ]

    def test_classifies_and_ranks(self) -> None:
        result = aggregate_runs(self.runs)
        self.assertEqual(result.run_ids, ("run-1", "run-2", "run-3"))
        self.assertEqual(
            [(t.identifier, t.classification) for t in result.tests],
            [
                ("pkg.flip", FLAKY),
                ("pkg.regress", NEWLY_REGRESSED),
                ("pkg.broken", STABLE_FAIL),
                ("pkg.steady", STABLE_PASS),
            ],
        )
        self.assertEqual(result.never_executed, ("pkg.ignored",))

        flip, regress, broken, steady = result.tests
        self.assertEqual(flip.pass_rate, Fraction(2, 3))
        self.assertEqual(flip.transitions, 2)
        self.assertEqual(flip.duration_p95, 3.0)
        self.assertEqual(regress.pass_rate, Fraction(1, 3))
        self.assertEqual(broken.failed, 3)
        self.assertEqual(steady.skipped, 1)
        self.assertEqual(steady.pass_rate, Fraction(1))
        self.assertEqual(steady.history, (PASSED, SKIPPED, PASSED))

    def test_repeated_case_in_one_run_keeps_worst_outcome(self) -> None:
        result = aggregate_runs(
            [("r1", report(case(FAIL, "retry", "0.5"), case(PASS, "retry", "0.2")))]
        )
        (test,) = result.tests
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.duration_p95, 0.5)

    def test_empty_runs(self) -> None:
        result = aggregate_runs([("r1", "<testsuites/>"), ("r2", report())])
        self.assertEqual(result.tests, ())
        self.assertEqual(result.never_executed, ())
        self.assertIn("No executed tests.", render_markdown(result))
        self.assertEqual(json.loads(render_json(result))["tests"], [])

    def test_duplicate_run_ids_are_rejected(self) -> None:
        with self.assertRaises(JUnitFlakinessError):
            aggregate_runs([("r1", report()), ("r1", report())])

    def test_entity_payload_in_any_run_fails_closed(self) -> None:
        evil = '<!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>'
        with self.assertRaises(JUnitFlakinessError):
            aggregate_runs([("r1", report(case(PASS, "a"))), ("r2", evil)])


class RenderTest(unittest.TestCase):
    def setUp(self) -> None:
        self.result = aggregate_runs(
            [
                ("r1", report(case(PASS, "a|b"), case(PASS, "z"), case(SKIP, "s"))),
                ("r2", report(case(FAIL, "a|b"), case(PASS, "z"), case(SKIP, "s"))),
            ]
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        rendered = render_json(self.result)
        self.assertEqual(rendered, render_json(self.result))
        payload = json.loads(rendered)
        self.assertEqual(
            rendered, json.dumps(payload, indent=2, sort_keys=True) + "\n"
        )
        self.assertEqual(payload["runs"], ["r1", "r2"])
        self.assertEqual(
            payload["summary"],
            {FLAKY: 0, NEWLY_REGRESSED: 1, STABLE_FAIL: 0, STABLE_PASS: 1},
        )
        first = payload["tests"][0]
        self.assertEqual(first["id"], "pkg.a|b")
        self.assertEqual(first["rank"], 1)
        self.assertEqual(first["pass_rate"], "1/2")
        self.assertEqual(payload["never_executed"], ["pkg.s"])

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.result)
        self.assertIn(
            "| 1 | pkg.a\\|b | newly_regressed | 1/2 (50.00%) | 1 | 1 | 0 | 1 | 0.100 |",
            markdown,
        )
        self.assertIn(
            "| 2 | pkg.z | stable_pass | 1 (100.00%) | 2 | 0 | 0 | 0 | 0.100 |",
            markdown,
        )
        self.assertIn("## Never executed\n\n- pkg.s\n", markdown)
        self.assertTrue(markdown.endswith("\n"))


if __name__ == "__main__":
    unittest.main()
