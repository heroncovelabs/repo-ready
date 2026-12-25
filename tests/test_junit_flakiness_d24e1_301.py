import json
import unittest

from repo_ready.junit_flakiness_d24e1_301 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    classify_runs,
    parse_run,
)


def suite(*cases: str) -> str:
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{"".join(cases)}</testsuite></testsuites>'


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"/>'


def bad(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}"><failure message="x">boom</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="m" name="{name}" time="0"><skipped/></testcase>'


class TestParseRun(unittest.TestCase):
    def test_parses_outcomes_and_durations(self) -> None:
        outcomes = parse_run(suite(ok("a", "0.5"), bad("b", "2"), skip("c")))
        self.assertEqual(outcomes["m.a"].status, "passed")
        self.assertEqual(outcomes["m.a"].duration, 0.5)
        self.assertEqual(outcomes["m.b"].status, "failed")
        self.assertEqual(outcomes["m.c"].status, "skipped")

    def test_error_child_counts_as_failed(self) -> None:
        xml = suite('<testcase classname="m" name="e"><error message="x"/></testcase>')
        self.assertEqual(parse_run(xml)["m.e"].status, "failed")

    def test_namespaced_document(self) -> None:
        xml = '<testsuites xmlns="urn:x"><testcase name="n"><failure/></testcase></testsuites>'
        self.assertEqual(parse_run(xml)["n"].status, "failed")

    def test_empty_suite_and_blank_input(self) -> None:
        self.assertEqual(parse_run(suite()), {})
        self.assertEqual(parse_run("  \n"), {})
        self.assertEqual(parse_run("\ufeff"), {})

    def test_unnamed_case(self) -> None:
        self.assertIn("<unnamed>", parse_run(suite("<testcase/>")))

    def test_duplicate_identifier_merges_failed_wins(self) -> None:
        outcomes = parse_run(suite(ok("d", "1"), bad("d", "2")))
        self.assertEqual(outcomes["m.d"].status, "failed")
        self.assertEqual(outcomes["m.d"].duration, 3.0)

    def test_duplicate_skipped_and_passed_merges_to_passed(self) -> None:
        outcomes = parse_run(suite(skip("d"), ok("d")))
        self.assertEqual(outcomes["m.d"].status, "passed")

    def test_rejects_doctype(self) -> None:
        xml = '<?xml version="1.0"?><!DOCTYPE testsuites><testsuites/>'
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_run(xml)

    def test_rejects_doctype_after_comment_and_bom(self) -> None:
        xml = "\ufeff<!-- c --><!DOCTYPE x><x/>"
        with self.assertRaises(ValueError):
            parse_run(xml)

    def test_rejects_entity_billion_laughs(self) -> None:
        xml = (
            '<!DOCTYPE lol [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_run(xml)
        self.assertNotIn("lol", str(ctx.exception))

    def test_rejects_entity_declaration_anywhere(self) -> None:
        with self.assertRaises(ValueError):
            parse_run("<testsuites><!ENTITY x 'y'><testcase name='a'/></testsuites>")

    def test_rejects_malformed_without_leaking_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_run("<testsuites><testcase name='secret-token'")
        self.assertIn("malformed JUnit XML", str(ctx.exception))
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_bad_time(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    parse_run(suite(ok("t", value)))

    def test_blank_time_is_zero(self) -> None:
        self.assertEqual(parse_run(suite(ok("t", " ")))["m.t"].duration, 0.0)

    def test_type_error_for_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_run(b"<x/>")  # type: ignore[arg-type]


class TestClassifyRuns(unittest.TestCase):
    def classify(self, *runs: str):
        report = classify_runs(list(runs))
        return {test.identifier: test for test in report.tests}

    def test_stable_pass_and_stable_fail(self) -> None:
        tests = self.classify(suite(ok("a"), bad("b")), suite(ok("a"), bad("b")))
        self.assertEqual(tests["m.a"].classification, STABLE_PASS)
        self.assertEqual(tests["m.a"].pass_rate, 1.0)
        self.assertEqual(tests["m.b"].classification, STABLE_FAIL)
        self.assertEqual(tests["m.b"].pass_rate, 0.0)

    def test_newly_regressed_single_transition(self) -> None:
        tests = self.classify(suite(ok("a")), suite(ok("a")), suite(bad("a")))
        self.assertEqual(tests["m.a"].classification, NEWLY_REGRESSED)
        self.assertEqual(tests["m.a"].flakiness_score, 0.5)

    def test_flaky_alternating(self) -> None:
        tests = self.classify(suite(ok("a")), suite(bad("a")), suite(ok("a")), suite(bad("a")))
        self.assertEqual(tests["m.a"].classification, FLAKY)
        self.assertEqual(tests["m.a"].pass_rate, 0.5)
        self.assertEqual(tests["m.a"].flakiness_score, 1.0)

    def test_recovery_after_failure_is_flaky(self) -> None:
        tests = self.classify(suite(bad("a")), suite(ok("a")))
        self.assertEqual(tests["m.a"].classification, FLAKY)

    def test_single_failing_run_is_stable_fail(self) -> None:
        tests = self.classify(suite(bad("a")))
        self.assertEqual(tests["m.a"].classification, STABLE_FAIL)
        self.assertEqual(tests["m.a"].flakiness_score, 0.0)

    def test_pass_fail_fail_is_newly_regressed_only_when_last_run_transition_once(self) -> None:
        tests = self.classify(suite(ok("a")), suite(bad("a")), suite(bad("a")))
        self.assertEqual(tests["m.a"].classification, NEWLY_REGRESSED)

    def test_skipped_runs_excluded_from_rates(self) -> None:
        tests = self.classify(suite(ok("a")), suite(skip("a")), suite(ok("a")), suite(bad("a")))
        t = tests["m.a"]
        self.assertEqual(t.executed_runs, 3)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.pass_rate, 0.6667)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_skipped_only_test(self) -> None:
        t = self.classify(suite(skip("s")), suite(skip("s")))["m.s"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed_runs, 0)
        self.assertIsNone(t.pass_rate)
        self.assertEqual(t.duration_p95, 0.0)
        self.assertEqual(t.skipped, 2)

    def test_absent_test_only_counts_present_runs(self) -> None:
        tests = self.classify(suite(), suite(bad("late")))
        self.assertEqual(tests["m.late"].executed_runs, 1)
        self.assertNotIn("m.missing", tests)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [suite(ok("p", str(v))) for v in range(1, 21)]
        self.assertEqual(self.classify(*runs)["m.p"].duration_p95, 19.0)
        single = self.classify(suite(ok("q", "4.5")))["m.q"]
        self.assertEqual(single.duration_p95, 4.5)

    def test_empty_inputs(self) -> None:
        report = classify_runs([])
        self.assertEqual(report.runs, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(classify_runs([suite()]).tests, ())

    def test_rejects_bad_runs_argument(self) -> None:
        with self.assertRaises(TypeError):
            classify_runs("<x/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            classify_runs([b"<x/>"])  # type: ignore[list-item]

    def test_propagates_entity_rejection(self) -> None:
        bad_run = "<!DOCTYPE t [<!ENTITY e 'x'>]><t/>"
        with self.assertRaises(ValueError):
            classify_runs([suite(ok("a")), bad_run])


class TestRanking(unittest.TestCase):
    def test_ranked_by_flakiness_then_failures_then_identifier(self) -> None:
        runs = [
            suite(ok("flaky"), bad("stable_b"), ok("zeta")),
            suite(bad("flaky"), bad("stable_b"), ok("zeta")),
            suite(ok("flaky"), bad("stable_b"), ok("zeta")),
        ]
        ids = [t.identifier for t in classify_runs(runs).tests]
        self.assertEqual(ids, ["m.flaky", "m.stable_b", "m.zeta"])


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.report = classify_runs(
            [
                suite(ok("a"), bad("b"), skip("c")),
                suite(bad("a"), bad("b"), skip("c")),
                suite(ok("a"), bad("b|x"), ok("c")),
            ]
        )

    def test_json_is_sorted_and_deterministic(self) -> None:
        text = self.report.to_json()
        self.assertEqual(text, classify_runs(self.report_runs()).to_json())
        data = json.loads(text)
        self.assertEqual(data["runs"], 3)
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))
        self.assertEqual(data["tests"][0]["identifier"], "m.a")

    def report_runs(self):
        return [
            suite(ok("a"), bad("b"), skip("c")),
            suite(bad("a"), bad("b"), skip("c")),
            suite(ok("a"), bad("b|x"), ok("c")),
        ]

    def test_markdown_table(self) -> None:
        md = self.report.to_markdown().splitlines()
        self.assertTrue(md[0].startswith("| Rank | Test |"))
        self.assertEqual(len(md), 2 + len(self.report.tests))
        self.assertIn("| 1 | m.a | flaky |", md[2])
        self.assertIn("m.b\\|x", "\n".join(md))

    def test_markdown_empty_report(self) -> None:
        md = classify_runs([]).to_markdown().splitlines()
        self.assertEqual(len(md), 2)

    def test_skipped_only_renders_na(self) -> None:
        md = classify_runs([suite(skip("s"))]).to_markdown()
        self.assertIn("| n/a |", md)


if __name__ == "__main__":
    unittest.main()
