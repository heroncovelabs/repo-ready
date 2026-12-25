import json
import unittest

from repo_ready.junit_flakiness_d24e1_288 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_run_records,
    to_json,
    to_markdown,
)


def _suite(*cases: tuple[str, str, str, str]) -> str:
    """Build a run from (name, status, time, ...) tuples; status pass/fail/skip."""
    parts = []
    for name, status, time in cases:
        if status == "pass":
            body = ""
        elif status == "fail":
            body = '<failure message="boom"/>'
        else:
            body = "<skipped/>"
        parts.append(
            f'<testcase classname="mod" name="{name}" time="{time}">{body}</testcase>'
        )
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(parts)
        + "</testsuite></testsuites>"
    )


def _run(status: str, name: str = "t", time: str = "1") -> str:
    return _suite((name, status, time))


class TestTransitions(unittest.TestCase):
    def _only(self, runs):
        report = analyze_runs(runs)
        self.assertEqual(len(report.tests), 1)
        return report.tests[0]

    def test_stable_pass(self):
        test = self._only([_run("pass"), _run("pass"), _run("pass")])
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.runs, test.passed, test.failed), (3, 3, 0))
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flips, 0)
        self.assertEqual(test.identifier, "mod.t")

    def test_stable_fail(self):
        test = self._only([_run("fail"), _run("fail")])
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.failed, 2)

    def test_newly_regressed_pass_then_fail(self):
        test = self._only([_run("pass"), _run("pass"), _run("fail")])
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)
        self.assertAlmostEqual(test.pass_rate, 2 / 3)

    def test_flaky_alternating(self):
        test = self._only([_run("pass"), _run("fail"), _run("pass"), _run("fail")])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 3)
        self.assertEqual(test.pass_rate, 0.5)

    def test_flaky_recovery_fail_then_pass(self):
        test = self._only([_run("fail"), _run("pass")])
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 1)

    def test_fail_pass_fail_is_flaky_not_regression(self):
        test = self._only([_run("fail"), _run("pass"), _run("fail")])
        self.assertEqual(test.classification, FLAKY)

    def test_run_order_matters(self):
        forward = self._only([_run("pass"), _run("fail")])
        backward = self._only([_run("fail"), _run("pass")])
        self.assertEqual(forward.classification, NEWLY_REGRESSED)
        self.assertEqual(backward.classification, FLAKY)


class TestSkipped(unittest.TestCase):
    def test_skipped_runs_are_ignored(self):
        report = analyze_runs([_run("pass"), _run("skip"), _run("pass")])
        test = report.tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.runs, 2)
        self.assertEqual(report.skipped_only, ())

    def test_skipped_in_every_run_is_reported_separately(self):
        report = analyze_runs([_run("skip", name="a"), _run("skip", name="a")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("mod.a",))

    def test_skipped_does_not_count_toward_p95(self):
        runs = [_suite(("t", "pass", "1")), _suite(("t", "skip", "100"))]
        test = analyze_runs(runs).tests[0]
        self.assertEqual(test.duration_p95, 1.0)


class TestEmptyAndEdgeInputs(unittest.TestCase):
    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (0, (), ()))

    def test_empty_suites(self):
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())

    def test_blank_document_is_empty(self):
        self.assertEqual(parse_run_records("   \n"), ())

    def test_empty_run_does_not_break_history(self):
        report = analyze_runs(["<testsuites/>", _run("pass"), _run("fail")])
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)

    def test_rejects_str_as_sequence(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_rejects_non_str_run(self):
        with self.assertRaises(TypeError):
            analyze_runs([None])
        with self.assertRaises(TypeError):
            parse_run_records(b"<testsuites/>")


class TestDurations(unittest.TestCase):
    def test_nearest_rank_p95(self):
        runs = [_suite(("t", "pass", str(i))) for i in range(1, 21)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)

    def test_single_run_p95_is_its_duration(self):
        self.assertEqual(analyze_runs([_run("pass", time="2.5")]).tests[0].duration_p95, 2.5)

    def test_missing_or_blank_time_is_zero(self):
        xml = '<testsuites><testsuite><testcase name="t"/></testsuite></testsuites>'
        self.assertEqual(analyze_runs([xml]).tests[0].duration_p95, 0.0)
        self.assertEqual(analyze_runs([_run("pass", time=" ")]).tests[0].duration_p95, 0.0)

    def test_invalid_time_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze_runs([_run("pass", time=bad)])


class TestXmlRejection(unittest.TestCase):
    def test_doctype_rejected(self):
        xml = '<!DOCTYPE testsuites [<!ENTITY a "b">]><testsuites/>'
        with self.assertRaises(ValueError):
            analyze_runs([xml])

    def test_doctype_after_xml_declaration_rejected(self):
        xml = '<?xml version="1.0"?>\n<!DOCTYPE x SYSTEM "file:///etc/passwd"><testsuites/>'
        with self.assertRaises(ValueError):
            parse_run_records(xml)

    def test_entity_reference_without_doctype_rejected(self):
        xml = '<testsuites><testsuite><testcase name="&xxe;"/></testsuite></testsuites>'
        with self.assertRaises(ValueError):
            analyze_runs([xml])

    def test_malformed_xml_rejected(self):
        with self.assertRaises(ValueError):
            analyze_runs(["<testsuites>"])


class TestOutputs(unittest.TestCase):
    def _report(self):
        return analyze_runs([
            _suite(("steady", "pass", "1"), ("flip", "pass", "1"), ("bad", "fail", "1")),
            _suite(("steady", "pass", "1"), ("flip", "fail", "1"), ("bad", "fail", "1")),
            _suite(("steady", "pass", "1"), ("flip", "pass", "1"), ("bad", "fail", "1")),
        ])

    def test_ranking_by_flips_then_failures(self):
        names = [t.identifier for t in self._report().tests]
        self.assertEqual(names, ["mod.flip", "mod.bad", "mod.steady"])

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(self._report())
        self.assertEqual(first, to_json(self._report()))
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertEqual(data["tests"][0]["classification"], FLAKY)

    def test_markdown_table(self):
        text = to_markdown(self._report())
        self.assertIn("| Rank | Test |", text)
        self.assertIn("| 1 | mod.flip | flaky | 3 | 2 | 1 | 66.67% | 2 | 1.000 |", text)
        self.assertLess(text.index("mod.flip"), text.index("mod.steady"))

    def test_markdown_escapes_pipes_and_lists_skipped(self):
        report = analyze_runs([_suite(("a|b", "skip", "1"), ("ok", "pass", "1"))])
        text = to_markdown(report)
        self.assertIn("mod.a\\|b", text)
        self.assertIn("Skipped in every run: mod.a\\|b", text)

    def test_empty_report_markdown(self):
        text = to_markdown(analyze_runs([]))
        self.assertIn("Runs analyzed: 0", text)
        self.assertNotIn("| 1 |", text)


if __name__ == "__main__":
    unittest.main()
