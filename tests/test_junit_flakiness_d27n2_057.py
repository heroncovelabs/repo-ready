import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_057 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    NOT_EXECUTED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_runs,
    classify_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

PASS_CASE = '<testcase classname="pkg" name="{name}" time="{time}"/>'
FAIL_CASE = (
    '<testcase classname="pkg" name="{name}" time="{time}">'
    '<failure message="boom">token=hunter2</failure></testcase>'
)
SKIP_CASE = '<testcase classname="pkg" name="{name}"><skipped/></testcase>'


def report(*cases: str) -> str:
    return '<testsuites><testsuite name="unit">' + "".join(cases) + "</testsuite></testsuites>"


def case(status: str, name: str, time: float = 0.1) -> str:
    template = {PASSED: PASS_CASE, FAILED: FAIL_CASE, SKIPPED: SKIP_CASE}[status]
    return template.format(name=name, time=time)


def run_history(history: str, name: str = "t") -> list[str]:
    """Build one report per character: P passed, F failed, S skipped, - absent."""
    statuses = {"P": PASSED, "F": FAILED, "S": SKIPPED}
    return [report(case(statuses[c], name)) if c != "-" else report() for c in history]


def by_id(tests):
    return {test.identifier: test for test in tests}


class TestParseJunitRun(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        xml = report(
            case(PASSED, "ok", 0.25),
            case(FAILED, "bad", 1.5),
            case(SKIPPED, "skip"),
            '<testcase classname="pkg" name="err"><error/></testcase>',
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseResult("pkg.bad", FAILED, 1.5),
                CaseResult("pkg.err", FAILED, 0.0),
                CaseResult("pkg.ok", PASSED, 0.25),
                CaseResult("pkg.skip", SKIPPED, 0.0),
            ),
        )

    def test_bare_testsuite_root_and_namespaces(self) -> None:
        xml = '<j:testsuite xmlns:j="urn:x"><j:testcase name="a" time="2"/></j:testsuite>'
        self.assertEqual(parse_junit_run(xml), (CaseResult("a", PASSED, 2.0),))

    def test_invalid_durations_are_zero(self) -> None:
        xml = report(
            '<testcase name="a" time="abc"/>',
            '<testcase name="b" time="-3"/>',
            '<testcase name="c" time="nan"/>',
        )
        self.assertEqual({r.duration for r in parse_junit_run(xml)}, {0.0})

    def test_duplicate_case_keeps_worst_outcome(self) -> None:
        xml = report(case(PASSED, "a", 0.5), case(FAILED, "a", 0.2))
        self.assertEqual(parse_junit_run(xml), (CaseResult("pkg.a", FAILED, 0.5),))

    def test_empty_inputs(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuite name="x" tests="0"></testsuite>'), ())

    def test_rejects_doctype_and_entities(self) -> None:
        payloads = [
            '<?xml version="1.0"?><!DOCTYPE t [<!ENTITY x "boom">]><testsuites>&x;</testsuites>',
            '<!DOCTYPE testsuites SYSTEM "file:///etc/passwd"><testsuites/>',
            '<testsuites><!-- c --></testsuites><!ENTITY x "y">',
            "<!-- lead --><!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                    parse_junit_run(payload)

    def test_malformed_and_unexpected_root(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_run("<testsuites><testcase></testsuites>")
        with self.assertRaisesRegex(ValueError, "root"):
            parse_junit_run("<html/>")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def classify(self, history: str):
        (test,) = analyze_junit_runs(run_history(history))
        return test

    def test_transitions(self) -> None:
        expected = {
            "PPP": STABLE_PASS,
            "FFF": STABLE_FAIL,
            "PPF": NEWLY_REGRESSED,
            "PFF": NEWLY_REGRESSED,
            "PFP": FLAKY,
            "FPF": FLAKY,
            "FFP": FLAKY,
            "F": STABLE_FAIL,
            "P": STABLE_PASS,
        }
        for history, classification in expected.items():
            with self.subTest(history=history):
                self.assertEqual(self.classify(history).classification, classification)

    def test_skipped_and_absent_runs_are_ignored(self) -> None:
        test = self.classify("PS-F")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.passed, test.failed, test.skipped), (1, 1, 1))
        self.assertEqual(test.history, "PS-F")
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_always_skipped(self) -> None:
        test = self.classify("SS")
        self.assertEqual(test.classification, NOT_EXECUTED)
        self.assertIsNone(test.pass_rate)
        self.assertIsNone(test.duration_p95)
        self.assertEqual(test.to_dict()["pass_rate"], None)

    def test_exact_pass_rate_and_flips(self) -> None:
        test = self.classify("PFPPF")
        self.assertEqual(test.pass_rate, Fraction(3, 5))
        self.assertEqual(test.flips, 3)
        self.assertEqual(self.classify("PPF").pass_rate, Fraction(2, 3))

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [[CaseResult("t", PASSED, float(seconds))] for seconds in range(1, 21)]
        runs.append([CaseResult("t", SKIPPED, 999.0)])
        (test,) = classify_runs(runs)
        self.assertEqual(test.duration_p95, 19.0)
        (single,) = classify_runs([[CaseResult("t", FAILED, 0.5)]])
        self.assertEqual(single.duration_p95, 0.5)

    def test_empty_runs(self) -> None:
        self.assertEqual(classify_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", ""]), ())

    def test_ranking_by_flips_then_failures(self) -> None:
        histories = {"stable": "PPPP", "broken": "FFFF", "flaky": "PFPF", "regress": "PPFF", "wobbly": "PFPP"}
        statuses = {"P": PASSED, "F": FAILED}
        runs = [
            [CaseResult(name, statuses[h[i]], 0.1) for name, h in sorted(histories.items(), reverse=True)]
            for i in range(4)
        ]
        ranked = [test.identifier for test in classify_runs(runs)]
        self.assertEqual(ranked, ["flaky", "wobbly", "regress", "broken", "stable"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        runs = [
            report(case(PASSED, "a|b", 0.2), case(PASSED, "steady"), case(SKIPPED, "skip")),
            report(case(FAILED, "a|b", 0.4), case(PASSED, "steady"), case(SKIPPED, "skip")),
            report(case(PASSED, "a|b", 0.3), case(PASSED, "steady")),
        ]
        self.tests = analyze_junit_runs(runs)

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = render_json(self.tests, 3)
        self.assertEqual(text, render_json(analyze_junit_runs([]) + self.tests, 3))
        data = json.loads(text)
        self.assertEqual(text, json.dumps(data, indent=2, sort_keys=True) + "\n")
        self.assertEqual(data["runs"], 3)
        self.assertEqual(
            data["summary"],
            {FLAKY: 1, NEWLY_REGRESSED: 0, STABLE_FAIL: 0, STABLE_PASS: 1, NOT_EXECUTED: 1},
        )
        first = data["tests"][0]
        self.assertEqual(first["identifier"], "pkg.a|b")
        self.assertEqual(first["classification"], FLAKY)
        self.assertEqual(first["pass_rate"], 2 / 3)
        self.assertEqual(first["duration_p95"], 0.4)
        self.assertEqual(first["history"], "PFP")
        self.assertEqual([t["identifier"] for t in data["tests"]], ["pkg.a|b", "pkg.skip", "pkg.steady"])
        self.assertNotIn("hunter2", text)

    def test_markdown_table(self) -> None:
        text = render_markdown(self.tests, 3)
        lines = text.splitlines()
        self.assertEqual(lines[0], "## Flaky test triage (3 runs)")
        self.assertTrue(lines[2].startswith("| Rank | Test | Classification |"))
        self.assertEqual(
            lines[4],
            "| 1 | pkg.a\\|b | flaky | 66.7% | 2 | 1 | 0 | 2 | 0.400 | `PFP` |",
        )
        self.assertIn("| 2 | pkg.skip | skipped | n/a | 0 | 0 | 2 | 0 | n/a | `SS-` |", text)
        self.assertEqual(len(lines), 7)

    def test_markdown_empty(self) -> None:
        self.assertEqual(
            render_markdown((), 0),
            "## Flaky test triage (0 runs)\n\n_No test cases found._\n",
        )


if __name__ == "__main__":
    unittest.main()
