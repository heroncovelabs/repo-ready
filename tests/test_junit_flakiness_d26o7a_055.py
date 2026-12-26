import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7a_055 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_run,
    rank_histories,
    render_json,
    render_markdown,
)


def run(*cases: tuple[str, str, str]) -> str:
    """Build a JUnit run from (name, status, time) triples."""
    parts = ['<testsuite name="s">']
    for name, status, seconds in cases:
        head = f'<testcase classname="suite" name="{name}" time="{seconds}">'
        body = {
            "pass": "",
            "fail": "<failure/>",
            "skip": "<skipped/>",
        }[status]
        parts.append(head + body + "</testcase>")
    parts.append("</testsuite>")
    return "".join(parts)


def by_id(histories, identifier):
    return next(h for h in histories if h.identifier == identifier)


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self) -> None:
        results = parse_junit_run(
            run(("a", "pass", "0.5"), ("b", "fail", "1.25"), ("c", "skip", "0"))
        )
        self.assertEqual(
            results,
            (
                CaseResult("suite.a", "passed", 0.5),
                CaseResult("suite.b", "failed", 1.25),
                CaseResult("suite.c", "skipped", 0.0),
            ),
        )

    def test_missing_time_is_zero(self) -> None:
        results = parse_junit_run('<testsuite><testcase name="x"/></testsuite>')
        self.assertEqual(results, (CaseResult("x", "passed", 0.0),))

    def test_empty_suite_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("   "), ())

    def test_duplicate_identifier_within_run_is_merged(self) -> None:
        xml = (
            '<testsuite><testcase name="d" time="1"/>'
            '<testcase name="d" time="2"><failure/></testcase></testsuite>'
        )
        self.assertEqual(parse_junit_run(xml), (CaseResult("d", "failed", 3.0),))

    def test_doctype_is_rejected(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&x;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_internal_entity_expansion_payload_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?>'
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            classify_runs([run(("ok", "pass", "1")), xml])

    def test_doctype_after_comment_is_rejected(self) -> None:
        xml = '<!-- note --><!DOCTYPE t [<!ENTITY x "y">]><testsuite/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run("<testsuite>")

    def test_bad_time_attribute_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            xml = f'<testsuite><testcase name="t" time="{bad}"/></testsuite>'
            with self.assertRaises(ValueError):
                parse_junit_run(xml)

    def test_non_string_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def test_stable_pass_and_stable_fail(self) -> None:
        histories = classify_runs(
            [
                run(("ok", "pass", "0.1"), ("bad", "fail", "0.2")),
                run(("ok", "pass", "0.3"), ("bad", "fail", "0.4")),
            ]
        )
        ok = by_id(histories, "suite.ok")
        bad = by_id(histories, "suite.bad")
        self.assertEqual(ok.category, STABLE_PASS)
        self.assertEqual(bad.category, STABLE_FAIL)
        self.assertEqual(ok.pass_rate, Fraction(1))
        self.assertEqual(bad.pass_rate, Fraction(0))
        self.assertEqual(ok.flip_rate, Fraction(0))

    def test_newly_regressed_after_passing_history(self) -> None:
        histories = classify_runs(
            [
                run(("t", "pass", "0.1")),
                run(("t", "pass", "0.2")),
                run(("t", "fail", "0.3")),
            ]
        )
        t = histories[0]
        self.assertEqual(t.category, NEWLY_REGRESSED)
        self.assertEqual((t.runs, t.passed, t.failed, t.skipped), (3, 2, 1, 0))
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.flip_rate, Fraction(1, 2))
        self.assertEqual(t.duration_p95, 0.3)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        histories = classify_runs([run(("t", "fail", "1")), run(("t", "pass", "1"))])
        self.assertEqual(histories[0].category, FLAKY)
        self.assertEqual(histories[0].flip_rate, Fraction(1))

    def test_pass_fail_pass_is_flaky(self) -> None:
        histories = classify_runs(
            [run(("t", "pass", "1")), run(("t", "fail", "1")), run(("t", "pass", "1"))]
        )
        t = histories[0]
        self.assertEqual(t.category, FLAKY)
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.flip_rate, Fraction(1))

    def test_single_failing_run_is_stable_fail(self) -> None:
        histories = classify_runs([run(("t", "fail", "1"))])
        self.assertEqual(histories[0].category, STABLE_FAIL)
        self.assertEqual(histories[0].flip_rate, Fraction(0))

    def test_skipped_runs_are_not_executed(self) -> None:
        histories = classify_runs(
            [run(("t", "pass", "1")), run(("t", "skip", "0")), run(("t", "pass", "2"))]
        )
        t = histories[0]
        self.assertEqual(t.category, STABLE_PASS)
        self.assertEqual((t.runs, t.passed, t.skipped), (2, 2, 1))
        self.assertEqual(t.pass_rate, Fraction(1))

    def test_skipped_then_fail_is_not_regression(self) -> None:
        histories = classify_runs([run(("t", "skip", "0")), run(("t", "fail", "1"))])
        self.assertEqual(histories[0].category, STABLE_FAIL)
        self.assertEqual(histories[0].skipped, 1)

    def test_always_skipped_test_is_left_out(self) -> None:
        histories = classify_runs([run(("t", "skip", "0")), run(("t", "skip", "0"))])
        self.assertEqual(histories, ())

    def test_empty_suites_produce_no_histories(self) -> None:
        self.assertEqual(classify_runs(["<testsuites/>", "<testsuite/>"]), ())

    def test_p95_nearest_rank(self) -> None:
        durations = [str(i) for i in range(1, 21)]
        histories = classify_runs([run(("t", "pass", d)) for d in durations])
        self.assertEqual(histories[0].duration_p95, 19.0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs([])
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")
        with self.assertRaises(ValueError):
            classify_runs(["<!DOCTYPE t><testsuite/>"])


class TestRenderingAndRanking(unittest.TestCase):
    def setUp(self) -> None:
        self.histories = classify_runs(
            [
                run(("steady", "pass", "1"), ("flip", "pass", "1"), ("bad", "fail", "1")),
                run(("steady", "pass", "1"), ("flip", "fail", "1"), ("bad", "fail", "1")),
                run(("steady", "pass", "1"), ("flip", "pass", "1"), ("bad", "fail", "1")),
            ]
        )

    def test_ranking_by_flakiness_then_failures(self) -> None:
        ranked = [h.identifier for h in rank_histories(self.histories)]
        self.assertEqual(ranked, ["suite.flip", "suite.bad", "suite.steady"])

    def test_json_is_deterministic_and_exact(self) -> None:
        text = render_json(self.histories)
        self.assertEqual(text, render_json(self.histories))
        data = json.loads(text)
        flip = data["tests"][0]
        self.assertEqual(flip["identifier"], "suite.flip")
        self.assertEqual(flip["category"], FLAKY)
        self.assertEqual(flip["pass_rate"], "2/3")
        self.assertEqual(flip["flip_rate"], "1/1")
        self.assertEqual(flip["duration_p95"], 1.0)

    def test_markdown_table(self) -> None:
        lines = render_markdown(self.histories).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[0].startswith("| Rank | Test"))
        self.assertEqual(
            lines[2],
            "| 1 | suite.flip | flaky | 3 | 1 | 66.67% | 100.00% | 1.000 |",
        )

    def test_empty_render(self) -> None:
        self.assertEqual(json.loads(render_json([]))["tests"], [])
        self.assertEqual(len(render_markdown([]).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
