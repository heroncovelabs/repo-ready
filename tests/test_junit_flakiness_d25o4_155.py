from __future__ import annotations

import json
import unittest

from repo_ready.junit_flakiness_d25o4_155 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseRun,
    classify_runs,
    parse_junit_run,
    rank_for_triage,
    summarize_counts,
    to_json,
    to_markdown,
)


def case(name: str, status: str = "pass", time: str | None = None) -> str:
    attrs = f' classname="suite" name="{name}"'
    if time is not None:
        attrs += f' time="{time}"'
    if status == "pass":
        return f"<testcase{attrs}/>"
    if status == "fail":
        return f"<testcase{attrs}><failure/></testcase>"
    if status == "error":
        return f"<testcase{attrs}><error/></testcase>"
    return f"<testcase{attrs}><skipped/></testcase>"


def report(*cases: str) -> str:
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


class TestParseJunitRun(unittest.TestCase):
    def test_status_mapping_and_durations(self) -> None:
        xml = report(
            case("a", "pass", "0.5"),
            case("b", "fail", "1.25"),
            case("c", "error"),
            case("d", "skip", "2"),
        )
        self.assertEqual(
            parse_junit_run(xml),
            (
                CaseRun("suite.a", PASSED, 0.5),
                CaseRun("suite.b", FAILED, 1.25),
                CaseRun("suite.c", FAILED, 0.0),
                CaseRun("suite.d", SKIPPED, 2.0),
            ),
        )

    def test_empty_suites_yield_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run("<testsuites><testsuite/></testsuites>"), ())
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n\t"), ())

    def test_doctype_is_rejected_fail_closed(self) -> None:
        xml = (
            '<!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_entity_declaration_after_prolog_comment_is_rejected(self) -> None:
        xml = (
            '<?xml version="1.0"?><!-- note -->'
            '<!DOCTYPE t [<!ENTITY a "x">]><testsuite/>'
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_run(xml)

    def test_malformed_xml_is_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_is_rejected(self) -> None:
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_run(report(case("a", "pass", bad)))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuite/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def only(self, *runs: str, name: str = "suite.t"):
        results = {item.identifier: item for item in classify_runs(runs)}
        return results[name]

    def test_stable_pass_and_stable_fail(self) -> None:
        p = report(case("t", "pass"))
        f = report(case("t", "fail"))
        passing = self.only(p, p, p)
        self.assertEqual(passing.classification, STABLE_PASS)
        self.assertEqual(passing.pass_rate, 1.0)
        self.assertEqual(passing.flip_count, 0)
        failing = self.only(f, f)
        self.assertEqual(failing.classification, STABLE_FAIL)
        self.assertEqual(failing.pass_rate, 0.0)
        self.assertEqual(failing.failed_runs, 2)

    def test_newly_regressed_after_passing_history(self) -> None:
        p = report(case("t", "pass"))
        f = report(case("t", "fail"))
        item = self.only(p, p, f)
        self.assertEqual(item.classification, NEWLY_REGRESSED)
        self.assertEqual(item.outcomes, (PASSED, PASSED, FAILED))
        self.assertEqual(item.pass_rate, 2 / 3)
        self.assertEqual(item.flip_count, 1)

    def test_single_failing_run_is_stable_fail_not_regression(self) -> None:
        f = report(case("t", "fail"))
        self.assertEqual(self.only(f).classification, STABLE_FAIL)

    def test_single_passing_run_is_stable_pass(self) -> None:
        p = report(case("t", "pass"))
        self.assertEqual(self.only(p).classification, STABLE_PASS)

    def test_fail_then_pass_is_flaky(self) -> None:
        p = report(case("t", "pass"))
        f = report(case("t", "fail"))
        item = self.only(f, p)
        self.assertEqual(item.classification, FLAKY)
        self.assertEqual(item.pass_rate, 0.5)
        self.assertEqual(item.flip_count, 1)

    def test_pass_fail_pass_is_flaky_with_two_flips(self) -> None:
        p = report(case("t", "pass"))
        f = report(case("t", "fail"))
        item = self.only(p, f, p)
        self.assertEqual(item.classification, FLAKY)
        self.assertEqual(item.flip_count, 2)
        self.assertEqual(item.passed_runs, 2)
        self.assertEqual(item.failed_runs, 1)

    def test_skipped_runs_are_not_executions(self) -> None:
        p = report(case("t", "pass"))
        s = report(case("t", "skip"))
        f = report(case("t", "fail"))
        item = self.only(p, s, f)
        self.assertEqual(item.executed_runs, 2)
        self.assertEqual(item.outcomes, (PASSED, FAILED))
        self.assertEqual(item.classification, NEWLY_REGRESSED)
        self.assertEqual(item.flip_count, 1)

    def test_test_skipped_everywhere_is_omitted(self) -> None:
        s = report(case("t", "skip"), case("u", "pass"))
        results = classify_runs((s, s))
        self.assertEqual([item.identifier for item in results], ["suite.u"])

    def test_missing_in_some_runs_uses_executed_runs(self) -> None:
        p_only_u = report(case("u", "pass"))
        p_t = report(case("t", "pass"))
        f_t = report(case("t", "fail"))
        item = self.only(p_only_u, p_t, f_t)
        self.assertEqual(item.outcomes, (PASSED, FAILED))
        self.assertEqual(item.classification, NEWLY_REGRESSED)

    def test_duration_p95_nearest_rank(self) -> None:
        durations = ["1", "2", "3", "4"]
        runs = [report(case("t", "pass", d)) for d in durations]
        self.assertEqual(self.only(*runs).duration_p95, 4.0)
        one = self.only(report(case("t", "pass", "0.75")))
        self.assertEqual(one.duration_p95, 0.75)

    def test_duration_p95_of_twenty_runs_is_nineteenth_value(self) -> None:
        runs = [report(case("t", "pass", str(i))) for i in range(1, 21)]
        self.assertEqual(self.only(*runs).duration_p95, 19.0)

    def test_results_are_sorted_by_identifier(self) -> None:
        xml = report(case("b"), case("a"), case("c", "fail"))
        names = [item.identifier for item in classify_runs((xml,))]
        self.assertEqual(names, ["suite.a", "suite.b", "suite.c"])

    def test_empty_run_list_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs(())

    def test_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("<testsuite/>")  # type: ignore[arg-type]

    def test_non_string_entry_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs([report(), None])  # type: ignore[list-item]

    def test_doctype_in_any_run_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            classify_runs((report(), "<!DOCTYPE t><testsuite/>"))


class TestTriageOutput(unittest.TestCase):
    def sample(self):
        p = report(case("steady", "pass"), case("flip", "pass"), case("bad", "fail"))
        f = report(case("steady", "pass"), case("flip", "fail"), case("bad", "fail"))
        return classify_runs((p, f, p))

    def test_counts_include_every_class(self) -> None:
        counts = summarize_counts(self.sample())
        self.assertEqual(
            counts,
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 0},
        )

    def test_triage_ranks_by_flips_then_failures(self) -> None:
        ranked = [item.identifier for item in rank_for_triage(self.sample())]
        self.assertEqual(ranked, ["suite.flip", "suite.bad", "suite.steady"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = to_json(self.sample())
        self.assertEqual(text, to_json(self.sample()))
        payload = json.loads(text)
        self.assertEqual([t["identifier"] for t in payload["tests"]],
                         ["suite.bad", "suite.flip", "suite.steady"])
        flip = payload["tests"][1]
        self.assertEqual(flip["outcomes"], ["passed", "failed", "passed"])
        self.assertEqual(flip["classification"], FLAKY)
        self.assertEqual(flip["flip_count"], 2)
        self.assertEqual(payload["counts"][FLAKY], 1)

    def test_markdown_table_ranked(self) -> None:
        lines = to_markdown(self.sample()).splitlines()
        self.assertEqual(len(lines), 5)
        self.assertIn("| 1 | suite.flip | flaky | 3 | 2 | 1 | 0.6667 | 2 |", lines[2])
        self.assertIn("| 3 | suite.steady | stable_pass |", lines[4])

    def test_empty_classification_renders(self) -> None:
        self.assertEqual(json.loads(to_json(()))["tests"], [])
        self.assertEqual(len(to_markdown(()).splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
