import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_194 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JunitXmlError,
    TestCaseResult,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(cases: str) -> str:
    return f'<testsuites><testsuite name="s">{cases}</testsuite></testsuites>'


def case(name: str, body: str = "", time: str = "1.0") -> str:
    return f'<testcase classname="pkg.T" name="{name}" time="{time}">{body}</testcase>'


PASS = ""
FAIL = '<failure message="boom"/>'
SKIP = "<skipped/>"


def runs_from(histories: dict[str, list[str]]) -> list[list[TestCaseResult]]:
    run_count = len(next(iter(histories.values())))
    return [
        parse_junit_xml(
            junit("".join(case(name, h[i]) for name, h in histories.items()))
        )
        for i in range(run_count)
    ]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        xml = junit(
            case("ok", PASS, "0.5")
            + case("bad", FAIL)
            + case("err", "<error/>")
            + case("skip", SKIP)
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestCaseResult("pkg.T::ok", PASSED, 0.5),
                TestCaseResult("pkg.T::bad", FAILED, 1.0),
                TestCaseResult("pkg.T::err", FAILED, 1.0),
                TestCaseResult("pkg.T::skip", SKIPPED, 1.0),
            ],
        )

    def test_accepts_single_testsuite_root_and_bytes(self) -> None:
        xml = b'<?xml version="1.0"?><testsuite><testcase name="t"/></testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("t", PASSED, 0.0)])

    def test_empty_suite(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml(junit("")), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]>'
            "<testsuites>&x;</testsuites>",
            '<!DOCTYPE t SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
            b"<!doctype t><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JunitXmlError, "DOCTYPE and ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in ("<testsuites>", "<report/>", junit(case("t", time="-1"))):
            with self.subTest(payload=payload):
                with self.assertRaises(JunitXmlError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        report = aggregate_runs(
            runs_from(
                {
                    "always_ok": [PASS, PASS, PASS, PASS],
                    "always_bad": [FAIL, FAIL, FAIL, FAIL],
                    "regressed": [PASS, PASS, FAIL, FAIL],
                    "flip": [PASS, FAIL, PASS, FAIL],
                    "recovered": [FAIL, FAIL, PASS, PASS],
                }
            )
        )
        by_id = {t.test_id.split("::")[1]: t for t in report.tests}
        self.assertEqual(by_id["always_ok"].status, STABLE_PASS)
        self.assertEqual(by_id["always_bad"].status, STABLE_FAIL)
        self.assertEqual(by_id["regressed"].status, NEWLY_REGRESSED)
        self.assertEqual(by_id["flip"].status, FLAKY)
        self.assertEqual(by_id["recovered"].status, FLAKY)
        self.assertEqual(by_id["flip"].pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["flip"].flakiness, Fraction(1))
        self.assertEqual(by_id["regressed"].flakiness, Fraction(1, 3))
        self.assertEqual(
            [t.test_id.split("::")[1] for t in report.tests],
            ["flip", "recovered", "regressed", "always_bad", "always_ok"],
        )

    def test_skipped_runs_are_ignored(self) -> None:
        report = aggregate_runs(
            runs_from({"sometimes": [PASS, SKIP, PASS], "never": [SKIP, SKIP, SKIP]})
        )
        (test,) = report.tests
        self.assertEqual(test.status, STABLE_PASS)
        self.assertEqual((test.passes, test.failures, test.skips), (2, 0, 1))
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(report.skipped_tests, ("pkg.T::never",))

    def test_exact_pass_rate_and_p95(self) -> None:
        runs = [
            [TestCaseResult("t", PASSED if i % 3 else FAILED, float(i))]
            for i in range(1, 21)
        ]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(14, 20))
        self.assertEqual(test.duration_p95, 19.0)

    def test_missing_test_in_some_runs_and_duplicates(self) -> None:
        runs = [
            [TestCaseResult("a", PASSED, 1.0)],
            [],
            [TestCaseResult("a", PASSED, 1.0), TestCaseResult("a", FAILED, 2.0)],
        ]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.outcomes, (PASSED, FAILED))
        self.assertEqual(test.status, NEWLY_REGRESSED)

    def test_empty_runs(self) -> None:
        report = aggregate_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual((report.run_count, report.tests), (1, ()))
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = runs_from(
            {"b|pipe": [PASS, FAIL, PASS], "a": [PASS, PASS, PASS], "c": [SKIP] * 3}
        )

    def test_json_is_deterministic_and_ranked(self) -> None:
        first = render_json(aggregate_runs(self.runs))
        self.assertEqual(first, render_json(aggregate_runs(self.runs)))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["skipped_tests"], ["pkg.T::c"])
        self.assertEqual(
            data["tests"][0],
            {
                "duration_p95": 1.0,
                "failures": 1,
                "flakiness": "1",
                "outcomes": ["passed", "failed", "passed"],
                "pass_rate": "2/3",
                "passes": 2,
                "rank": 1,
                "skips": 0,
                "status": "flaky",
                "test_id": "pkg.T::b|pipe",
            },
        )
        self.assertEqual(data["tests"][1]["test_id"], "pkg.T::a")

    def test_markdown_table(self) -> None:
        self.assertEqual(
            render_markdown(aggregate_runs(self.runs)),
            "## Flaky test triage (3 runs)\n"
            "\n"
            "| Rank | Test | Status | Pass rate | Failures | Flakiness | p95 (s) |\n"
            "| ---: | --- | --- | ---: | ---: | ---: | ---: |\n"
            "| 1 | `pkg.T::b\\|pipe` | flaky | 2/3 (66.7%) | 1 | 1 | 1.000 |\n"
            "| 2 | `pkg.T::a` | stable_pass | 3/3 (100.0%) | 0 | 0 | 1.000 |\n"
            "\n"
            "Skipped in every run:\n"
            "\n"
            "- `pkg.T::c`\n",
        )


if __name__ == "__main__":
    unittest.main()
