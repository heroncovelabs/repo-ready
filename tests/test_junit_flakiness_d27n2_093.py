import json
import unittest

from repo_ready.junit_flakiness_d27n2_093 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_report,
)

ENTITY_DOC = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE testsuites [<!ENTITY boom "x">]>'
    '<testsuites><testsuite><testcase classname="c" name="t">'
    "<system-out>&boom;</system-out></testcase></testsuite></testsuites>"
)


def _case(name, status="p", time=None, classname="pkg"):
    attrs = f' classname="{classname}" name="{name}"'
    if time is not None:
        attrs += f' time="{time}"'
    child = {"f": "<failure/>", "e": "<error/>", "s": "<skipped/>"}.get(status, "")
    return f"<testcase{attrs}>{child}</testcase>"


def _report(*cases):
    return "<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>"


def _verdicts(reports):
    return {v.identifier: v for v in analyze_runs(reports).tests}


class TestXmlParsing(unittest.TestCase):
    def test_parses_plain_testsuites(self):
        cases = parse_junit_report(_report(_case("a", "p", 1.5), _case("b", "f")))
        self.assertEqual([c.identifier for c in cases], ["pkg.a", "pkg.b"])
        self.assertEqual([c.status for c in cases], ["pass", "fail"])
        self.assertEqual(cases[0].duration_s, 1.5)
        self.assertIsNone(cases[1].duration_s)

    def test_rejects_doctype_in_utf8_bytes(self):
        with self.assertRaises(ValueError):
            parse_junit_report(ENTITY_DOC.encode("utf-8"))

    def test_rejects_doctype_in_utf16_with_bom(self):
        with self.assertRaises(ValueError):
            parse_junit_report(ENTITY_DOC.encode("utf-16"))

    def test_rejects_doctype_in_utf16_le_without_bom(self):
        # Without a BOM the parser detects UTF-16 by itself; a byte search
        # over UTF-8 would miss this DOCTYPE.
        with self.assertRaises(ValueError):
            parse_junit_report(ENTITY_DOC.encode("utf-16-le"))

    def test_rejects_doctype_in_utf16_be_without_bom(self):
        with self.assertRaises(ValueError):
            parse_junit_report(ENTITY_DOC.encode("utf-16-be"))

    def test_rejects_doctype_as_text(self):
        with self.assertRaises(ValueError):
            parse_junit_report(ENTITY_DOC)

    def test_rejects_doctype_after_comment_and_whitespace(self):
        doc = "<!-- lead -->\n  " + ENTITY_DOC
        with self.assertRaises(ValueError):
            parse_junit_report(doc.encode("utf-8"))

    def test_rejects_entity_reference_without_doctype(self):
        with self.assertRaises(ValueError):
            parse_junit_report("<testsuite><testcase name=\"a\">&boom;</testcase></testsuite>")

    def test_rejects_malformed_xml_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_report("<testsuite><secret-token")
        self.assertNotIn("secret-token", str(ctx.exception))

    def test_rejects_wrong_root(self):
        with self.assertRaises(ValueError):
            parse_junit_report("<html><body/></html>")

    def test_rejects_non_text_input(self):
        with self.assertRaises(TypeError):
            parse_junit_report(12)  # type: ignore[arg-type]


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self):
        v = _verdicts([_report(_case("a")), _report(_case("a"))])["pkg.a"]
        self.assertEqual(v.classification, STABLE_PASS)
        self.assertEqual((v.executed, v.passed, v.failed, v.flips), (2, 2, 0, 0))

    def test_stable_fail(self):
        v = _verdicts([_report(_case("a", "f")), _report(_case("a", "e"))])["pkg.a"]
        self.assertEqual(v.classification, STABLE_FAIL)
        self.assertEqual(v.pass_rate, 0.0)

    def test_flaky_alternating(self):
        v = _verdicts([_report(_case("a")), _report(_case("a", "f")), _report(_case("a"))])["pkg.a"]
        self.assertEqual(v.classification, FLAKY)
        self.assertEqual(v.flips, 2)
        self.assertEqual(v.flakiness, 1.0)

    def test_flaky_when_fixed_after_failure(self):
        v = _verdicts([_report(_case("a", "f")), _report(_case("a"))])["pkg.a"]
        self.assertEqual(v.classification, FLAKY)

    def test_newly_regressed_pass_then_fail(self):
        v = _verdicts([_report(_case("a")), _report(_case("a")), _report(_case("a", "f"))])["pkg.a"]
        self.assertEqual(v.classification, NEWLY_REGRESSED)
        self.assertEqual(v.flips, 1)

    def test_exact_pass_rate_fraction(self):
        v = _verdicts([_report(_case("a")), _report(_case("a", "f")), _report(_case("a"))])["pkg.a"]
        self.assertEqual(v.pass_rate_fraction, "2/3")
        self.assertEqual(v.pass_rate, 2 / 3)

    def test_p95_nearest_rank(self):
        runs = [_report(_case("a", time=float(t))) for t in range(1, 21)]
        v = _verdicts(runs)["pkg.a"]
        self.assertEqual(v.p95_duration_s, 19.0)

    def test_p95_none_without_durations(self):
        v = _verdicts([_report(_case("a")), _report(_case("a"))])["pkg.a"]
        self.assertIsNone(v.p95_duration_s)

    def test_invalid_durations_ignored(self):
        v = _verdicts([_report(_case("a", time="nan")), _report(_case("a", time="-1")), _report(_case("a", time=2))])["pkg.a"]
        self.assertEqual(v.p95_duration_s, 2.0)

    def test_test_absent_from_some_runs_uses_only_its_runs(self):
        v = _verdicts([_report(_case("a", "f")), _report(), _report(_case("a", "f"))])["pkg.a"]
        self.assertEqual(v.executed, 2)
        self.assertEqual(v.classification, STABLE_FAIL)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_outcomes_do_not_count_toward_pass_rate(self):
        v = _verdicts([_report(_case("a")), _report(_case("a", "s")), _report(_case("a", "f"))])["pkg.a"]
        self.assertEqual(v.skipped, 1)
        self.assertEqual(v.pass_rate_fraction, "1/2")
        self.assertEqual(v.classification, NEWLY_REGRESSED)

    def test_skipped_outcome_does_not_break_transition(self):
        v = _verdicts([_report(_case("a")), _report(_case("a", "s")), _report(_case("a"))])["pkg.a"]
        self.assertEqual(v.classification, STABLE_PASS)
        self.assertEqual(v.flips, 0)

    def test_skipped_in_every_run_is_listed_not_classified(self):
        report = analyze_runs([_report(_case("a", "s")), _report(_case("a", "s"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.a",))


class TestEmptyInputs(unittest.TestCase):
    def test_empty_suite_yields_no_tests_but_counts_run(self):
        report = analyze_runs(["<testsuites/>", "<testsuites><testsuite/></testsuites>"])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_whitespace_report_is_empty(self):
        self.assertEqual(parse_junit_report("  \n"), ())

    def test_no_runs(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.counts(), {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_entity_report_rejected_in_analysis(self):
        with self.assertRaises(ValueError):
            analyze_runs([_report(_case("a")), ENTITY_DOC])


class TestRankingAndOutput(unittest.TestCase):
    def _runs(self):
        return [
            _report(_case("a"), _case("b"), _case("c", "f"), _case("d")),
            _report(_case("a", "f"), _case("b"), _case("c", "f"), _case("d", "f")),
            _report(_case("a"), _case("b"), _case("c", "f"), _case("d")),
        ]

    def test_ranked_by_flakiness_then_failures_then_name(self):
        ranked = [v.identifier for v in analyze_runs(self._runs()).tests]
        # a and d are both P F P (flakiness 1.0, one failure): name breaks the tie.
        # c is stable fail (flakiness 0, three failures); b is stable pass.
        self.assertEqual(ranked, ["pkg.a", "pkg.d", "pkg.c", "pkg.b"])

    def test_ranks_are_sequential(self):
        self.assertEqual([v.rank for v in analyze_runs(self._runs()).tests], [1, 2, 3, 4])

    def test_json_is_deterministic_and_sorted(self):
        first = analyze_runs(self._runs()).to_json()
        second = analyze_runs(self._runs()).to_json()
        self.assertEqual(first, second)
        self.assertEqual(first, json.dumps(json.loads(first), sort_keys=True, indent=2) + "\n")
        self.assertEqual(json.loads(first)["counts"][FLAKY], 2)

    def test_markdown_table_rows_in_rank_order(self):
        md = analyze_runs(self._runs()).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual([row.split("|")[2].strip() for row in rows], ["pkg.a", "pkg.d", "pkg.c", "pkg.b"])
        self.assertIn("| 1 | pkg.a | flaky | 3 | 2/3 (0.6667) | 2 | 1.0000 | 1 |", md)

    def test_markdown_escapes_pipes(self):
        md = analyze_runs([_report(_case("a|b"))]).to_markdown()
        self.assertIn("pkg.a\\|b", md)


if __name__ == "__main__":
    unittest.main()
