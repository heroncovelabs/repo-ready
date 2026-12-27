import json
import unittest

from repo_ready.junit_flakiness_d27o10c_005 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

SUITE = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="unit" tests="4">
    <testcase classname="pkg.a" name="test_ok" time="0.5"/>
    <testcase classname="pkg.a" name="test_fail" time="1.0">
      <failure message="boom">token=hunter2</failure>
    </testcase>
    <testcase classname="pkg.b" name="test_error" time="2.0">
      <error type="RuntimeError">boom</error>
    </testcase>
    <testcase classname="pkg.b" name="test_skip">
      <skipped message="not on linux"/>
    </testcase>
  </testsuite>
</testsuites>
"""

DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE r [<!ENTITY e "EXPANDED">]>\n'
    "<r><testcase name=\"x\">&e;</testcase></r>"
)


def run(**outcomes):
    """Build one run from name -> status ('p', 'f' or 's')."""
    mapping = {"p": "passed", "f": "failed", "s": "skipped"}
    return [CaseResult(name, mapping[code]) for name, code in outcomes.items()]


def classify_history(*codes):
    """Classify a single test 'T' whose per-run outcomes are ``codes``."""
    report = classify_runs([run(T=c) for c in codes])
    (test,) = report.tests
    return test


class TestParseJunit(unittest.TestCase):
    def test_statuses_and_identifiers(self):
        results = parse_junit_xml(SUITE)
        self.assertEqual(
            [(r.identifier, r.status) for r in results],
            [
                ("pkg.a.test_ok", "passed"),
                ("pkg.a.test_fail", "failed"),
                ("pkg.b.test_error", "failed"),
                ("pkg.b.test_skip", "skipped"),
            ],
        )

    def test_durations_read_from_time_attribute(self):
        results = parse_junit_xml(SUITE)
        self.assertEqual(results[0].duration, 0.5)
        self.assertIsNone(results[3].duration)

    def test_failure_text_is_discarded(self):
        self.assertNotIn("hunter2", repr(parse_junit_xml(SUITE)))

    def test_empty_suites_yield_no_cases(self):
        self.assertEqual(parse_junit_xml("<testsuites/>"), [])
        self.assertEqual(
            parse_junit_xml('<testsuites><testsuite name="e"/></testsuites>'), []
        )

    def test_empty_suite_run_contributes_nothing(self):
        report = classify_runs([[], run(T="p")])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests[0].runs, 1)
        self.assertEqual(report.tests[0].classification, STABLE_PASS)

    def test_no_runs_gives_empty_report(self):
        report = classify_runs([])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.run_count, 0)

    def test_repeated_identifier_within_run_is_merged(self):
        xml = (
            "<testsuites>"
            '<testcase name="t" time="1"/>'
            '<testcase name="t" time="2"><failure/></testcase>'
            "</testsuites>"
        )
        (result,) = parse_junit_xml(xml)
        self.assertEqual((result.status, result.duration), ("failed", 3.0))

    def test_rejects_non_text_input(self):
        with self.assertRaises(TypeError):
            parse_junit_xml(None)

    def test_malformed_xml_is_value_error_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml("<testsuites><testcase name='secret-42'></testsuites>")
        self.assertNotIn("secret-42", str(ctx.exception))


class TestEntityRejection(unittest.TestCase):
    def assertRefused(self, source):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_xml(source)
        self.assertIn("DOCTYPE", str(ctx.exception))
        self.assertNotIn("EXPANDED", str(ctx.exception))

    def test_doctype_with_entity_refused_as_text(self):
        self.assertRefused(DOCTYPE_DOC)

    def test_doctype_with_entity_refused_as_utf8_bytes(self):
        self.assertRefused(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_refused_as_utf16_with_bom(self):
        self.assertRefused(DOCTYPE_DOC.encode("utf-16"))

    def test_doctype_refused_as_utf16_without_bom_little_endian(self):
        self.assertRefused(DOCTYPE_DOC.encode("utf-16-le"))

    def test_doctype_refused_as_utf16_without_bom_big_endian(self):
        self.assertRefused(DOCTYPE_DOC.encode("utf-16-be"))

    def test_doctype_refused_when_text_declares_utf16(self):
        text = DOCTYPE_DOC.replace('version="1.0"?>', 'version="1.0" encoding="UTF-16"?>')
        self.assertRefused(text)

    def test_doctype_without_entities_still_refused(self):
        self.assertRefused("<!DOCTYPE testsuites><testsuites/>")

    def test_plain_utf16_without_bom_is_accepted(self):
        xml = '<testsuites><testcase name="ok"/></testsuites>'
        results = parse_junit_xml(xml.encode("utf-16-le"))
        self.assertEqual([r.identifier for r in results], ["ok"])


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self):
        test = classify_history("p", "p", "p")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.passed, test.failed, test.executed), (3, 0, 3))
        self.assertEqual(test.pass_rate, 1.0)

    def test_stable_fail(self):
        test = classify_history("f", "f")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)

    def test_newly_regressed_pass_then_fail(self):
        test = classify_history("p", "p", "f", "f")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.pass_rate, 0.5)
        self.assertEqual(test.flip_rate, 1 / 3)

    def test_flaky_alternating(self):
        test = classify_history("p", "f", "p", "f")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flip_rate, 1.0)

    def test_flaky_pass_then_fail_then_pass(self):
        self.assertEqual(classify_history("p", "f", "p").classification, FLAKY)

    def test_recovery_from_failure_is_flaky(self):
        self.assertEqual(classify_history("f", "f", "p").classification, FLAKY)

    def test_single_run_pass_and_fail(self):
        self.assertEqual(classify_history("p").classification, STABLE_PASS)
        self.assertEqual(classify_history("f").classification, STABLE_FAIL)

    def test_skipped_runs_do_not_count_as_executed(self):
        test = classify_history("p", "s", "f", "s")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual((test.executed, test.skipped, test.runs), (2, 2, 4))
        self.assertEqual(test.pass_rate, 0.5)

    def test_skipped_only_test_is_not_run(self):
        report = classify_runs([run(T="s"), run(T="s")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.not_run, ("T",))

    def test_absent_from_some_runs(self):
        report = classify_runs([run(A="p"), run(A="p", B="f"), run(B="f")])
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["A"].classification, STABLE_PASS)
        self.assertEqual(by_name["A"].runs, 2)
        self.assertEqual(by_name["B"].classification, STABLE_FAIL)
        self.assertEqual(by_name["B"].runs, 2)

    def test_duration_p95_nearest_rank(self):
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [[CaseResult("T", "passed", d)] for d in durations]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_ignores_skipped_and_missing(self):
        runs = [
            [CaseResult("T", "passed", 4.0)],
            [CaseResult("T", "skipped", 100.0)],
            [CaseResult("T", "failed", None)],
        ]
        (test,) = classify_runs(runs).tests
        self.assertEqual(test.duration_p95, 4.0)

    def test_duration_p95_none_without_durations(self):
        (test,) = classify_runs([run(T="p")]).tests
        self.assertIsNone(test.duration_p95)


class TestRendering(unittest.TestCase):
    def setUp(self):
        self.runs = [
            [CaseResult("steady", "passed", 1.0), CaseResult("flip", "failed", 2.0)],
            [CaseResult("steady", "passed", 1.0), CaseResult("flip", "passed", 2.0)],
            [CaseResult("steady", "passed", 1.0), CaseResult("flip", "failed", 2.0)],
            [CaseResult("broke", "passed", 0.1), CaseResult("never", "skipped")],
            [CaseResult("broke", "failed", 0.1), CaseResult("never", "skipped")],
        ]

    def test_json_is_sorted_and_classified(self):
        text = render_json(classify_runs(self.runs))
        payload = json.loads(text)
        self.assertEqual(payload["counts"], {
            "stable_pass": 1, "stable_fail": 0, "flaky": 1, "newly_regressed": 1,
        })
        self.assertEqual(payload["not_run"], ["never"])
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")

    def test_ranking_flakiness_then_failures(self):
        report = classify_runs(self.runs)
        self.assertEqual(
            [t.identifier for t in report.tests], ["flip", "broke", "steady"]
        )

    def test_output_is_deterministic(self):
        self.assertEqual(
            render_json(classify_runs(self.runs)),
            render_json(classify_runs(list(self.runs))),
        )
        self.assertEqual(
            render_markdown(classify_runs(self.runs)),
            render_markdown(classify_runs(list(self.runs))),
        )

    def test_markdown_table_rows_in_rank_order(self):
        lines = render_markdown(classify_runs(self.runs)).splitlines()
        rows = [line for line in lines if line.startswith("| ") and "---" not in line]
        self.assertTrue(rows[0].startswith("| Rank |"))
        self.assertIn("| 1 | flip | flaky |", rows[1])
        self.assertIn("| 2 | broke | newly_regressed |", rows[2])
        self.assertIn("| 3 | steady | stable_pass |", rows[3])
        self.assertIn("- never", render_markdown(classify_runs(self.runs)))

    def test_markdown_escapes_pipes(self):
        report = classify_runs([run(**{"a|b": "p"})])
        self.assertIn("a\\|b", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
