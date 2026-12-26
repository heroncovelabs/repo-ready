import json
import unittest

from repo_ready.junit_flakiness_d26o7a_170 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    to_json,
    to_markdown,
)


def _suite(*cases: str) -> str:
    return "<testsuites><testsuite name='s'>" + "".join(cases) + "</testsuite></testsuites>"


def _ok(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='C' name='{name}' time='{time}'/>"


def _bad(name: str, time: str = "1.0") -> str:
    return f"<testcase classname='C' name='{name}' time='{time}'><failure message='x'/></testcase>"


def _skip(name: str) -> str:
    return f"<testcase classname='C' name='{name}' time='0'><skipped/></testcase>"


def _case(name: str, status: str, duration: float = 1.0) -> CaseResult:
    return CaseResult(identifier=f"C.{name}", status=status, duration=duration)


class ParseTests(unittest.TestCase):
    def test_parses_statuses_and_durations(self):
        cases = parse_junit_xml(_suite(_ok("a", "0.5"), _bad("b", "2"), _skip("c")))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("C.a", "passed", 0.5), ("C.b", "failed", 2.0), ("C.c", "skipped", 0.0)],
        )

    def test_error_child_counts_as_failed(self):
        xml = _suite("<testcase classname='C' name='e'><error type='boom'/></testcase>")
        self.assertEqual(parse_junit_xml(xml)[0].status, "failed")

    def test_bare_testsuite_root_accepted(self):
        xml = "<testsuite name='s'>" + _ok("a") + "</testsuite>"
        self.assertEqual(len(parse_junit_xml(xml)), 1)

    def test_empty_suite_yields_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites><testsuite/></testsuites>"), ())

    def test_empty_and_whitespace_input_yield_no_cases(self):
        self.assertEqual(parse_junit_xml(""), ())
        self.assertEqual(parse_junit_xml("  \n "), ())

    def test_rejects_doctype_fail_closed(self):
        xml = "<!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_entity_declaration_fail_closed(self):
        xml = (
            "<?xml version='1.0'?><!DOCTYPE t [<!ENTITY x 'boom'>]>"
            "<testsuites><testsuite><testcase name='&x;'/></testsuite></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(xml)
        self.assertNotIn("boom", str(ctx.exception))

    def test_rejects_entity_declaration_without_doctype_text(self):
        xml = "<testsuites><!ENTITY x 'boom'><testsuite/></testsuites>"
        with self.assertRaises(ValueError):
            parse_junit_xml(xml)

    def test_rejects_invalid_time(self):
        for bad in ("nan", "-1", "inf", "soon"):
            with self.subTest(time=bad):
                with self.assertRaises(ValueError):
                    parse_junit_xml(_suite(_ok("a", bad)))

    def test_rejects_non_string(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuites/>")

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-token'></testsuites>")
        self.assertNotIn("secret-token", str(ctx.exception))


class ClassificationTests(unittest.TestCase):
    def _classify(self, *runs):
        return {t.identifier: t for t in classify_runs(runs).tests}

    def test_always_passing_is_stable_pass(self):
        t = self._classify([_case("a", "passed")], [_case("a", "passed")])["C.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, 1.0)
        self.assertEqual(t.flip_count, 0)

    def test_always_failing_is_stable_fail(self):
        t = self._classify([_case("a", "failed")], [_case("a", "failed")])["C.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, 0.0)
        self.assertEqual(t.failed, 2)

    def test_pass_then_fail_is_newly_regressed(self):
        t = self._classify(
            [_case("a", "passed")], [_case("a", "passed")], [_case("a", "failed")]
        )["C.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.pass_rate, 2 / 3)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        t = self._classify([_case("a", "failed")], [_case("a", "passed")])["C.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_pass_fail_pass_is_flaky_with_flip_rate(self):
        t = self._classify(
            [_case("a", "passed")], [_case("a", "failed")], [_case("a", "passed")]
        )["C.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flip_count, 2)
        self.assertEqual(t.flakiness, 1.0)

    def test_regression_recovered_then_regressed_again_is_flaky(self):
        t = self._classify(
            [_case("a", "passed")],
            [_case("a", "failed")],
            [_case("a", "passed")],
            [_case("a", "failed")],
        )["C.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_order_matters_for_regression(self):
        t = self._classify(
            [_case("a", "failed")], [_case("a", "passed")], [_case("a", "passed")]
        )["C.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_skipped_attempts_excluded_from_pass_rate(self):
        t = self._classify(
            [_case("a", "passed")], [_case("a", "skipped")], [_case("a", "passed")]
        )["C.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.runs, 3)
        self.assertEqual(t.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_does_not_hide_regression(self):
        t = self._classify(
            [_case("a", "passed")], [_case("a", "skipped")], [_case("a", "failed")]
        )["C.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_all_skipped_test_is_listed_separately(self):
        report = classify_runs([[_case("a", "skipped")], [_case("a", "skipped")]])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("C.a",))

    def test_test_absent_from_some_runs_counts_only_its_runs(self):
        report = classify_runs([[_case("a", "passed")], [], [_case("a", "passed")]])
        t = report.tests[0]
        self.assertEqual(t.runs, 2)
        self.assertEqual(t.executed, 2)

    def test_p95_is_nearest_rank(self):
        runs = [[_case("a", "passed", float(d))] for d in range(1, 21)]
        t = classify_runs(runs).tests[0]
        self.assertEqual(t.duration_p95, 19.0)

    def test_p95_single_value(self):
        t = classify_runs([[_case("a", "passed", 3.5)]]).tests[0]
        self.assertEqual(t.duration_p95, 3.5)

    def test_empty_input_yields_empty_report(self):
        report = classify_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertEqual(report.counts["flaky"], 0)

    def test_counts_per_classification(self):
        report = classify_runs(
            [
                [_case("a", "passed"), _case("b", "failed"), _case("c", "passed")],
                [_case("a", "passed"), _case("b", "failed"), _case("c", "failed")],
            ]
        )
        self.assertEqual(report.counts[STABLE_PASS], 1)
        self.assertEqual(report.counts[STABLE_FAIL], 1)
        self.assertEqual(report.counts[NEWLY_REGRESSED], 1)
        self.assertEqual(report.counts[FLAKY], 0)

    def test_full_pipeline_from_xml_runs(self):
        runs = [
            parse_junit_xml(_suite(_ok("a"), _bad("b"))),
            parse_junit_xml(_suite(_bad("a"), _ok("b"))),
        ]
        by_id = {t.identifier: t.classification for t in classify_runs(runs).tests}
        self.assertEqual(by_id, {"C.a": NEWLY_REGRESSED, "C.b": FLAKY})


class RenderTests(unittest.TestCase):
    def _report(self):
        return classify_runs(
            [
                [_case("a", "passed"), _case("b", "failed"), _case("z", "skipped")],
                [_case("a", "failed"), _case("b", "failed"), _case("z", "skipped")],
                [_case("a", "passed"), _case("b", "failed"), _case("z", "skipped")],
            ]
        )

    def test_json_is_sorted_and_deterministic(self):
        report = self._report()
        first, second = to_json(report), to_json(report)
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["skipped_only"], ["C.z"])

    def test_json_ranks_flakiest_first(self):
        data = json.loads(to_json(self._report()))
        self.assertEqual([t["identifier"] for t in data["tests"]], ["C.a", "C.b"])
        self.assertEqual(data["tests"][0]["pass_rate"], 2 / 3)

    def test_markdown_table_ranked_and_deterministic(self):
        report = self._report()
        md = to_markdown(report)
        self.assertEqual(md, to_markdown(report))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "---" not in line]
        self.assertTrue(rows[0].startswith("| Rank"))
        self.assertIn("| 1 | C.a | flaky |", rows[1])
        self.assertIn("| 2 | C.b | stable_fail |", rows[2])
        self.assertIn("Skipped only", md)

    def test_markdown_escapes_pipes(self):
        report = classify_runs([[CaseResult("x|y", "passed", 1.0)]])
        self.assertIn("x\\|y", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
