import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d24e1_100 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    TestCaseResult,
    aggregate_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<testsuites><testsuite name="suite">{body}</testsuite></testsuites>'


def case(name: str, outcome: str = PASSED, time: str = "0.1") -> str:
    inner = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}">{inner}</testcase>'


def runs_for(sequences: dict[str, str]) -> list[list[TestCaseResult]]:
    """Build parsed runs from per-test outcome strings such as ``"PPF"``."""
    letters = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    run_count = max(len(seq) for seq in sequences.values())
    return [
        parse_junit_xml(
            junit(*(case(name, letters[seq[i]]) for name, seq in sequences.items()))
        )
        for i in range(run_count)
    ]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_ids_and_durations(self) -> None:
        xml = junit(
            case("ok", PASSED, "1.5"),
            case("bad", FAILED),
            case("skip", SKIPPED),
            '<testcase name="bare"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_xml(xml),
            [
                TestCaseResult("pkg.mod::ok", PASSED, 1.5),
                TestCaseResult("pkg.mod::bad", FAILED, 0.1),
                TestCaseResult("pkg.mod::skip", SKIPPED, 0.1),
                TestCaseResult("bare", FAILED, 0.0),
            ],
        )

    def test_accepts_bare_testsuite_root(self) -> None:
        xml = f'<testsuite name="s">{case("ok")}</testsuite>'
        self.assertEqual(parse_junit_xml(xml), [TestCaseResult("pkg.mod::ok", PASSED, 0.1)])

    def test_empty_suites_parse_to_no_results(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(parse_junit_xml('<testsuite name="empty" tests="0"></testsuite>'), [])

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            "<!doctype testsuites><testsuites/>",
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "DOCTYPE/ENTITY"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_documents(self) -> None:
        for payload in [
            "<testsuites>",
            "<report/>",
            junit('<testcase classname="c"/>'),
            junit(case("t", time="soon")),
            junit(case("t", time="-1")),
        ]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class AggregateTests(unittest.TestCase):
    def classify(self, sequences: dict[str, str]) -> dict[str, str]:
        report = aggregate_runs(runs_for(sequences))
        return {test.test_id.split("::")[1]: test.classification for test in report.tests}

    def test_multi_run_transitions(self) -> None:
        self.assertEqual(
            self.classify(
                {
                    "always_ok": "PPPP",
                    "always_bad": "FFFF",
                    "broke_once": "PPFF",
                    "broke_last": "PPPF",
                    "recovered": "FFPP",
                    "flip_flop": "PFPF",
                    "fail_then_back": "PFFP",
                }
            ),
            {
                "always_ok": STABLE_PASS,
                "always_bad": STABLE_FAIL,
                "broke_once": NEWLY_REGRESSED,
                "broke_last": NEWLY_REGRESSED,
                "recovered": FLAKY,
                "flip_flop": FLAKY,
                "fail_then_back": FLAKY,
            },
        )

    def test_skipped_runs_are_excluded_from_rates(self) -> None:
        report = aggregate_runs(runs_for({"a": "PSFS", "b": "SSSS", "c": "PSPP"}))
        by_id = {test.test_id: test for test in report.tests}
        self.assertNotIn("pkg.mod::b", by_id)
        a = by_id["pkg.mod::a"]
        self.assertEqual(a.classification, NEWLY_REGRESSED)
        self.assertEqual((a.passed, a.failed, a.skipped, a.flips), (1, 1, 2, 1))
        self.assertEqual(a.pass_rate, Fraction(1, 2))
        self.assertEqual(by_id["pkg.mod::c"].classification, STABLE_PASS)

    def test_tests_missing_from_some_runs(self) -> None:
        runs = [parse_junit_xml(junit(case("t"))), [], parse_junit_xml(junit(case("t", FAILED)))]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.skipped, 0)

    def test_exact_pass_rate_and_p95(self) -> None:
        outcomes = [PASSED, PASSED, FAILED] * 7  # 21 runs: 14 passes
        runs = [
            [TestCaseResult("t", outcome, float(i + 1))] for i, outcome in enumerate(outcomes)
        ]
        (test,) = aggregate_runs(runs).tests
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        # Nearest rank: ceil(0.95 * 21) = 20th smallest duration.
        self.assertEqual(test.duration_p95_s, 20.0)

    def test_duplicate_ids_in_one_run_keep_worst_outcome(self) -> None:
        run = parse_junit_xml(junit(case("t", PASSED, "1"), case("t", FAILED, "2")))
        (test,) = aggregate_runs([run]).tests
        self.assertEqual((test.classification, test.duration_p95_s), (STABLE_FAIL, 3.0))

    def test_empty_runs(self) -> None:
        report = aggregate_runs([parse_junit_xml("<testsuites/>")] * 2)
        self.assertEqual((report.run_count, report.tests), (2, ()))
        self.assertIn("No executed tests.", render_markdown(report))
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class RenderTests(unittest.TestCase):
    SEQUENCES = {"ok": "PPPP", "bad": "FFFF", "flaky_a": "PFPF", "flaky_b": "FPPF", "new": "PPFF"}

    def test_json_is_ranked_and_deterministic(self) -> None:
        report = aggregate_runs(runs_for(self.SEQUENCES))
        shuffled = aggregate_runs(runs_for(dict(reversed(list(self.SEQUENCES.items())))))
        self.assertEqual(render_json(report), render_json(shuffled))

        payload = json.loads(render_json(report))
        self.assertEqual(
            [test["test_id"] for test in payload["tests"]],
            ["pkg.mod::flaky_a", "pkg.mod::flaky_b", "pkg.mod::new", "pkg.mod::bad", "pkg.mod::ok"],
        )
        self.assertEqual(
            payload["summary"],
            {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1},
        )
        self.assertEqual(payload["tests"][0]["pass_rate"], "1/2")
        self.assertEqual(payload["run_count"], 4)
        self.assertTrue(render_json(report).endswith("}\n"))

    def test_failure_count_breaks_ties_between_equal_flips(self) -> None:
        report = aggregate_runs(runs_for({"few": "FPPPF", "many": "FPFFF"}))
        self.assertEqual([t.test_id for t in report.tests], ["pkg.mod::many", "pkg.mod::few"])

    def test_markdown_table(self) -> None:
        report = aggregate_runs(runs_for(self.SEQUENCES))
        lines = render_markdown(report).splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (4 runs)")
        self.assertEqual(
            lines[4],
            "| 1 | `pkg.mod::flaky_a` | flaky | 2/4 (50.0%) | 2 | 3 | 0 | 0.100 |",
        )
        self.assertEqual(len(lines), 4 + len(self.SEQUENCES))

    def test_markdown_escapes_pipes(self) -> None:
        report = aggregate_runs([[TestCaseResult("a|b", PASSED, 0.0)]])
        self.assertIn("`a\\|b`", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
