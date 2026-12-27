import json
import unittest

from repo_ready.junit_flakiness_d27o9b_019 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitError,
    analyze_runs,
    parse_junit_cases,
    to_json,
    to_markdown,
)


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite name='s'>{''.join(cases)}</testsuite></testsuites>"


def ok(name: str, time: str = "1") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'/>"


def bad(name: str, time: str = "1") -> str:
    return f"<testcase classname='m' name='{name}' time='{time}'><failure message='x'/></testcase>"


def skip(name: str) -> str:
    return f"<testcase classname='m' name='{name}' time='0'><skipped/></testcase>"


DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n<!DOCTYPE r [<!ENTITY e "boom">]>'
    "<testsuites><testsuite name='s'><testcase name='t'>&e;</testcase></testsuite></testsuites>"
)


def _by_id(report):
    return {t.identifier: t for t in report.tests}


class TestEntityRejection(unittest.TestCase):
    def assertRejected(self, data):
        with self.assertRaises(JUnitError):
            parse_junit_cases(data)

    def test_utf8_doctype_with_entity_rejected(self) -> None:
        self.assertRejected(DOCTYPE_DOC.encode("utf-8"))

    def test_utf16_with_bom_doctype_rejected(self) -> None:
        self.assertRejected(DOCTYPE_DOC.encode("utf-16"))

    def test_utf16_without_bom_doctype_rejected(self) -> None:
        # Expat detects BOM-less UTF-16 itself; the check must not rely on bytes.
        self.assertRejected(DOCTYPE_DOC.encode("utf-16-le"))

    def test_text_doctype_rejected(self) -> None:
        self.assertRejected(DOCTYPE_DOC)

    def test_doctype_without_entities_rejected(self) -> None:
        self.assertRejected("<!DOCTYPE testsuites><testsuites/>")

    def test_bare_entity_reference_without_doctype_rejected(self) -> None:
        self.assertRejected("<testsuites><testsuite><testcase name='&e;'/></testsuite></testsuites>")

    def test_malformed_xml_rejected(self) -> None:
        self.assertRejected("<testsuites><testsuite>")

    def test_unexpected_root_rejected(self) -> None:
        self.assertRejected("<report/>")

    def test_invalid_time_rejected(self) -> None:
        for value in ("abc", "-1", "nan", "inf"):
            with self.subTest(value=value):
                self.assertRejected(suite(ok("t", value)))

    def test_utf16_without_bom_valid_document_parses(self) -> None:
        cases = parse_junit_cases(suite(ok("t")).encode("utf-16-le"))
        self.assertEqual([c.identifier for c in cases], ["m.t"])

    def test_non_text_input_rejected_with_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_cases(None)  # type: ignore[arg-type]


class TestMultiRunTransitions(unittest.TestCase):
    def test_stable_pass(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a")), suite(ok("a"))]))["m.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.history, "PP")
        self.assertEqual(t.flakiness, 0.0)

    def test_stable_fail(self) -> None:
        t = _by_id(analyze_runs([suite(bad("a")), suite(bad("a"))]))["m.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.failed_runs, 2)

    def test_newly_regressed_pass_then_fail(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a")), suite(ok("a")), suite(bad("a"))]))["m.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.history, "PPF")

    def test_newly_regressed_stays_failing(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a")), suite(bad("a")), suite(bad("a"))]))["m.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_flaky_flip_back_to_pass(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a")), suite(bad("a")), suite(ok("a"))]))["m.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.history, "PFP")

    def test_flaky_fail_then_pass(self) -> None:
        t = _by_id(analyze_runs([suite(bad("a")), suite(ok("a"))]))["m.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_flaky_pass_fail_pass_fail_not_newly_regressed(self) -> None:
        runs = [suite(ok("a")), suite(bad("a")), suite(ok("a")), suite(bad("a"))]
        t = _by_id(analyze_runs(runs))["m.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, 1.0)  # 3 flips over 3 gaps
        self.assertEqual(t.pass_rate_fraction, "2/4")
        self.assertEqual(t.pass_rate, 0.5)

    def test_flakiness_is_flip_rate(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a")), suite(bad("a")), suite(ok("a")), suite(ok("a"))]))["m.a"]
        self.assertAlmostEqual(t.flakiness, 2 / 3)

    def test_exact_pass_rate_not_rounded(self) -> None:
        runs = [suite(ok("a")), suite(ok("a")), suite(bad("a"))]
        t = _by_id(analyze_runs(runs))["m.a"]
        self.assertEqual(t.pass_rate_fraction, "2/3")
        self.assertEqual(t.pass_rate, 2 / 3)

    def test_p95_nearest_rank(self) -> None:
        runs = [suite(ok("a", str(v))) for v in (1, 2, 3, 4)]
        t = _by_id(analyze_runs(runs))["m.a"]
        self.assertEqual(t.duration_p95_s, 4.0)
        runs = [suite(ok("a", str(v))) for v in range(1, 21)]
        self.assertEqual(_by_id(analyze_runs(runs))["m.a"].duration_p95_s, 19.0)

    def test_p95_ignores_skipped_and_absent_runs(self) -> None:
        runs = [suite(ok("a", "5")), suite(skip("a")), suite(), suite(ok("a", "7"))]
        t = _by_id(analyze_runs(runs))["m.a"]
        self.assertEqual(t.duration_p95_s, 7.0)
        self.assertEqual(t.history, "PS-P")

    def test_ranking_by_flakiness_then_failures_then_name(self) -> None:
        runs = [
            suite(ok("z"), ok("b"), bad("c"), ok("a")),
            suite(bad("z"), ok("b"), bad("c"), bad("a")),
            suite(ok("z"), ok("b"), bad("c"), ok("a")),
        ]
        report = analyze_runs(runs)
        # a and z both flip twice-in-three (flakiness 1.0, one failure): name breaks the tie.
        # c fails every run but never flips, so flakiness ranks it above stable b.
        self.assertEqual([t.identifier for t in report.tests], ["m.a", "m.z", "m.c", "m.b"])

    def test_ranking_tie_broken_by_failed_run_count(self) -> None:
        runs = [suite(ok("x"), bad("y")), suite(bad("x"), ok("y")), suite(bad("y"))]
        report = analyze_runs(runs)
        self.assertEqual([t.flakiness for t in report.tests], [1.0, 1.0])
        self.assertEqual([t.identifier for t in report.tests], ["m.y", "m.x"])


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_do_not_count_as_executions(self) -> None:
        t = _by_id(analyze_runs([suite(bad("a")), suite(skip("a")), suite(bad("a"))]))["m.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.executed_runs, 2)
        self.assertEqual(t.skipped_runs, 1)
        self.assertEqual(t.history, "FSF")

    def test_only_skipped_test_is_not_classified(self) -> None:
        report = analyze_runs([suite(skip("a"), ok("b")), suite(skip("a"), ok("b"))])
        self.assertEqual([t.identifier for t in report.tests], ["m.b"])
        self.assertEqual(report.skipped_only, ("m.a",))

    def test_absent_test_is_not_classified(self) -> None:
        report = analyze_runs([suite(ok("a")), suite()])
        self.assertEqual(report.tests[0].absent_runs, 1)
        self.assertEqual(report.tests[0].classification, STABLE_PASS)
        self.assertEqual(report.skipped_only, ())

    def test_duplicate_case_in_one_run_failure_wins(self) -> None:
        t = _by_id(analyze_runs([suite(ok("a"), bad("a"))]))["m.a"]
        self.assertEqual(t.history, "F")

    def test_empty_suite_counts_as_run_without_tests(self) -> None:
        report = analyze_runs(["<testsuites/>", "<testsuite name='x'/>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(json.loads(to_json(report))["classification_counts"],
                         {"stable_pass": 0, "stable_fail": 0, "flaky": 0, "newly_regressed": 0})

    def test_no_runs_yields_empty_report(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertIn("_No classified tests._", to_markdown(report))

    def test_empty_suite_markdown_has_no_table_rows(self) -> None:
        text = to_markdown(analyze_runs(["<testsuites/>"]))
        self.assertIn("_No classified tests._", text)
        self.assertNotIn("| Rank |", text)


class TestOutputs(unittest.TestCase):
    RUNS = [
        suite(ok("a"), bad("b"), ok("c"), skip("d")),
        suite(bad("a"), bad("b"), ok("c"), skip("d")),
        suite(ok("a"), bad("b"), ok("c")),
    ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(analyze_runs(self.RUNS))
        self.assertEqual(first, to_json(analyze_runs(list(self.RUNS))))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["skipped_only"], ["m.d"])
        self.assertEqual([t["rank"] for t in data["tests"]], [1, 2, 3])
        self.assertEqual([t["identifier"] for t in data["tests"]], ["m.a", "m.b", "m.c"])
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["tests"][1]["classification"], STABLE_FAIL)
        self.assertEqual(data["tests"][2]["classification"], STABLE_PASS)
        self.assertEqual(data["classification_counts"]["flaky"], 1)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_ranked_table(self) -> None:
        text = to_markdown(analyze_runs(self.RUNS))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "m." in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | m.a | flaky |", rows[0])
        self.assertIn("| 2 | m.b | stable_fail |", rows[1])
        self.assertIn("| 3 | m.c | stable_pass |", rows[2])
        self.assertIn("## Never executed", text)
        self.assertIn("- m.d", text)

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        text = to_markdown(analyze_runs([suite(ok("x|y"))]))
        self.assertIn("m.x\\|y", text)


if __name__ == "__main__":
    unittest.main()
