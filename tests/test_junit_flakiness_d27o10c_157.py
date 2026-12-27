import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27o10c_157 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)


def case(name: str, outcome: str = PASSED, time: str = "0.1", classname: str = "pkg.Mod") -> str:
    body = {PASSED: "", FAILED: "<failure message='boom'/>", SKIPPED: "<skipped/>"}[outcome]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{body}</testcase>'


def report(*cases: str) -> str:
    return f'<testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def runs_for(name: str, outcomes: str) -> list[dict]:
    symbols = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    return [parse_junit_xml(report(case(name, symbols[o]))) for o in outcomes]


class ParseTests(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        results = parse_junit_xml(
            report(
                case("ok", PASSED, "1.5"),
                case("bad", FAILED),
                case("skip", SKIPPED),
                '<testcase name="err"><error/></testcase>',
            )
        )
        self.assertEqual(results["pkg.Mod::ok"].outcome, PASSED)
        self.assertEqual(results["pkg.Mod::ok"].duration, 1.5)
        self.assertEqual(results["pkg.Mod::bad"].outcome, FAILED)
        self.assertEqual(results["pkg.Mod::skip"].outcome, SKIPPED)
        self.assertEqual(results["err"].outcome, FAILED)
        self.assertEqual(results["err"].duration, 0.0)

    def test_bare_testsuite_root_and_bytes(self) -> None:
        payload = f'<?xml version="1.0"?><testsuite>{case("a")}</testsuite>'.encode()
        self.assertEqual(list(parse_junit_xml(payload)), ["pkg.Mod::a"])

    def test_empty_suites(self) -> None:
        self.assertEqual(parse_junit_xml("<testsuites/>"), {})
        self.assertEqual(parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), {})

    def test_duplicate_test_id_failure_wins(self) -> None:
        results = parse_junit_xml(report(case("a", PASSED, "2"), case("a", FAILED, "1")))
        self.assertEqual(results["pkg.Mod::a"].outcome, FAILED)
        self.assertEqual(results["pkg.Mod::a"].duration, 2.0)

    def test_rejects_entity_payloads(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            b'<!doctype testsuites><testsuites/>',
            '<testsuites><!ENTITY x "y"></testsuites>',
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(JUnitParseError, "refusing"):
                    parse_junit_xml(payload)

    def test_rejects_malformed_input(self) -> None:
        for payload in ["<testsuites>", "<report/>", report(case("a", time="slow")), b"\xff\xfe<"]:
            with self.subTest(payload=payload):
                with self.assertRaises(JUnitParseError):
                    parse_junit_xml(payload)


class ClassifyTests(unittest.TestCase):
    def classify_one(self, outcomes: str):
        (test,) = classify_runs(runs_for("t", outcomes)).tests
        return test

    def test_multi_run_transitions(self) -> None:
        cases = {
            "PPP": (STABLE_PASS, 0),
            "FFF": (STABLE_FAIL, 0),
            "PPF": (NEWLY_REGRESSED, 1),
            "PFF": (NEWLY_REGRESSED, 1),
            "FFP": (FLAKY, 1),
            "PFP": (FLAKY, 2),
            "PFPF": (FLAKY, 3),
        }
        for outcomes, (classification, transitions) in cases.items():
            with self.subTest(outcomes=outcomes):
                test = self.classify_one(outcomes)
                self.assertEqual(test.classification, classification)
                self.assertEqual(test.transitions, transitions)
                self.assertEqual(test.history, outcomes)

    def test_exact_pass_rate(self) -> None:
        test = self.classify_one("PFP")
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.passes, 2)
        self.assertEqual(test.failures, 1)

    def test_skipped_runs_are_not_executions(self) -> None:
        test = self.classify_one("PSF")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.skips, 1)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.history, "PSF")

    def test_always_skipped_and_missing_tests(self) -> None:
        runs = [
            parse_junit_xml(report(case("skip", SKIPPED), case("a"))),
            parse_junit_xml(report(case("skip", SKIPPED))),
        ]
        result = classify_runs(runs)
        self.assertEqual(result.skipped_tests, ("pkg.Mod::skip",))
        self.assertEqual([t.history for t in result.tests], ["P-"])

    def test_empty_runs(self) -> None:
        empty = classify_runs([parse_junit_xml("<testsuites/>")])
        self.assertEqual(empty.tests, ())
        self.assertEqual(empty.run_count, 1)
        self.assertEqual(classify_runs([]).tests, ())

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [parse_junit_xml(report(case("t", time=str(i)))) for i in range(1, 21)]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = classify_runs(runs[:1]).tests
        self.assertEqual(single.duration_p95, 1.0)


class RenderTests(unittest.TestCase):
    def build_report(self):
        symbols = {"P": PASSED, "F": FAILED, "S": SKIPPED}
        histories = {"stable": "PPPP", "broken": "FFFF", "flip": "PFPF", "regress": "PPFF", "x|y": "FPPP"}
        runs = []
        for index in range(4):
            runs.append(
                parse_junit_xml(report(*(case(name, symbols[h[index]]) for name, h in histories.items())))
            )
        return classify_runs(runs)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ids = [t.test_id for t in self.build_report().tests]
        self.assertEqual(
            ids,
            ["pkg.Mod::flip", "pkg.Mod::regress", "pkg.Mod::x|y", "pkg.Mod::broken", "pkg.Mod::stable"],
        )

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = render_json(self.build_report())
        self.assertEqual(first, render_json(self.build_report()))
        document = json.loads(first)
        self.assertEqual(list(document), sorted(document))
        self.assertEqual(
            document["counts"], {FLAKY: 2, NEWLY_REGRESSED: 1, STABLE_FAIL: 1, STABLE_PASS: 1}
        )
        top = document["tests"][0]
        self.assertEqual(top["test_id"], "pkg.Mod::flip")
        self.assertEqual(top["pass_rate"], "1/2")
        self.assertEqual(top["history"], "PFPF")

    def test_markdown_table(self) -> None:
        markdown = render_markdown(self.build_report())
        lines = markdown.splitlines()
        self.assertTrue(lines[0].startswith("| Rank | Test | Classification"))
        self.assertEqual(
            lines[2], "| 1 | `pkg.Mod::flip` | flaky | 3 | 2 | 1/2 (50.00%) | 0.100 | `PFPF` |"
        )
        self.assertIn("`pkg.Mod::x\\|y`", markdown)
        self.assertEqual(len(lines), 2 + 5)


if __name__ == "__main__":
    unittest.main()
