"""Tests for repo_ready.junit_flakiness_d27o10c_245."""

from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET

from repo_ready import junit_flakiness_d27o10c_245 as mod
from repo_ready.junit_flakiness_d27o10c_245 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    RunResult,
    XMLSecurityError,
    aggregate_junit_documents,
    aggregate_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

ENTITY_DOC = (
    '<?xml version="1.0"?>'
    '<!DOCTYPE testsuite [<!ENTITY xxe "boom">]>'
    '<testsuite name="s"><testcase name="a">&xxe;</testcase></testsuite>'
)


def suite(*cases: str) -> str:
    return '<?xml version="1.0"?><testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def case(name: str, status: str = "passed", time: str = "1.0", classname: str = "t") -> str:
    body = {
        "passed": "",
        "failed": "<failure message='x'/>",
        "error": "<error message='x'/>",
        "skipped": "<skipped/>",
    }[status]
    return f'<testcase classname="{classname}" name="{name}" time="{time}">{body}</testcase>'


def run(*pairs: tuple[str, str, float]) -> RunResult:
    return RunResult(cases=tuple(CaseResult(i, s, d) for i, s, d in pairs))


def history(identifier: str, statuses: str) -> list[RunResult]:
    mapping = {"P": "passed", "F": "failed", "S": "skipped"}
    return [run((identifier, mapping[c], 1.0)) for c in statuses]


def classify(statuses: str) -> str:
    report = aggregate_runs(history("t.x", statuses))
    return report.tests[0].classification


class TestXmlEntityRejection(unittest.TestCase):
    def test_utf8_doctype_with_entity_is_rejected(self) -> None:
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(ENTITY_DOC.encode("utf-8"))

    def test_text_doctype_with_entity_is_rejected(self) -> None:
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(ENTITY_DOC)

    def test_doctype_without_internal_subset_is_rejected(self) -> None:
        with self.assertRaises(XMLSecurityError):
            parse_junit_run('<!DOCTYPE testsuite SYSTEM "file:///etc/passwd"><testsuite/>')

    def test_utf16_doctype_with_bom_is_rejected_as_bytes(self) -> None:
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(ENTITY_DOC.encode("utf-16"))

    def test_utf16_doctype_without_bom_is_rejected_as_bytes(self) -> None:
        # Expat detects UTF-16 from the byte pattern alone; no BOM is present.
        data = ENTITY_DOC.encode("utf-16-le")
        self.assertFalse(data.startswith(b"\xff\xfe"))
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(data)

    def test_utf16_doctype_with_bom_is_rejected_as_text(self) -> None:
        with self.assertRaises(XMLSecurityError):
            parse_junit_run("\ufeff" + ENTITY_DOC.replace("UTF-8", "UTF-16"))

    def test_utf16_declared_doctype_without_bom_is_rejected_as_text(self) -> None:
        text = ENTITY_DOC.replace('"1.0"?>', '"1.0" encoding="UTF-16"?>')
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(text)

    def test_utf16_declared_doctype_without_bom_is_rejected_as_bytes(self) -> None:
        text = ENTITY_DOC.replace('"1.0"?>', '"1.0" encoding="UTF-16"?>')
        with self.assertRaises(XMLSecurityError):
            parse_junit_run(text.encode("utf-16-le"))

    def test_rejection_is_done_by_parser_target(self) -> None:
        builder = mod._NoDoctypeTreeBuilder()
        self.assertIsInstance(builder, ET.TreeBuilder)
        with self.assertRaises(XMLSecurityError):
            builder.doctype("t", None, None)

    def test_entity_reference_without_doctype_is_not_expanded(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="a">&xxe;</testcase></testsuite>')

    def test_doctype_text_inside_cdata_is_not_a_declaration(self) -> None:
        document = suite(case("a")).replace(
            "</testsuite>", "<system-out><![CDATA[<!DOCTYPE x>]]></system-out></testsuite>"
        )
        self.assertEqual(len(parse_junit_run(document).cases), 1)


class TestParseJunitRun(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        result = parse_junit_run(
            suite(case("a", "passed", "0.5"), case("b", "failed", "2"), case("c", "error", "3"), case("d", "skipped", "0"))
        )
        self.assertEqual(
            [(c.identifier, c.status, c.duration_s) for c in result.cases],
            [("t.a", "passed", 0.5), ("t.b", "failed", 2.0), ("t.c", "failed", 3.0), ("t.d", "skipped", 0.0)],
        )

    def test_namespaced_testsuites_root_is_supported(self) -> None:
        document = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testcase classname="c" name="n" time="1"/></ns:testsuite></ns:testsuites>'
        )
        self.assertEqual([c.identifier for c in parse_junit_run(document).cases], ["c.n"])

    def test_empty_suite_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="e"/></testsuites>').cases, ())

    def test_whitespace_only_input_yields_empty_run(self) -> None:
        self.assertEqual(parse_junit_run("  \n").cases, ())
        self.assertEqual(parse_junit_run(b" \t\n").cases, ())

    def test_missing_time_defaults_to_zero(self) -> None:
        result = parse_junit_run('<testsuite><testcase classname="c" name="n"/></testsuite>')
        self.assertEqual(result.cases[0].duration_s, 0.0)

    def test_invalid_time_is_rejected_without_echo(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run('<testsuite><testcase name="SECRET" time="nan?"/></testsuite>')
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_negative_time_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuite><testcase name="n" time="-1"/></testsuite>')

    def test_malformed_xml_is_value_error_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuite><testcase name='SECRET'></testsuite>")
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_wrong_type_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        self.assertEqual(classify("PPP"), STABLE_PASS)

    def test_stable_fail(self) -> None:
        self.assertEqual(classify("FFF"), STABLE_FAIL)

    def test_single_failure_run_is_newly_regressed(self) -> None:
        self.assertEqual(classify("PF"), NEWLY_REGRESSED)

    def test_pass_then_persistent_failure_is_newly_regressed(self) -> None:
        self.assertEqual(classify("PPFF"), NEWLY_REGRESSED)

    def test_failure_then_recovery_is_flaky(self) -> None:
        self.assertEqual(classify("FP"), FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(classify("PFPF"), FLAKY)

    def test_pass_fail_pass_is_flaky_not_regressed(self) -> None:
        self.assertEqual(classify("PFP"), FLAKY)

    def test_recovery_after_regression_is_flaky(self) -> None:
        self.assertEqual(classify("PFFP"), FLAKY)

    def test_only_latest_failing_after_passes_is_regression_not_stable_fail(self) -> None:
        report = aggregate_runs(history("t.x", "PPPF"))
        self.assertEqual(report.tests[0].classification, NEWLY_REGRESSED)
        self.assertEqual(report.tests[0].pass_rate, 3 / 4)

    def test_new_test_appearing_late_uses_only_its_runs(self) -> None:
        runs = [run(("a", "passed", 1.0)), run(("a", "passed", 1.0), ("b", "failed", 1.0))]
        by_name = {t.identifier: t for t in aggregate_runs(runs).tests}
        self.assertEqual(by_name["b"].executed_runs, 1)
        self.assertEqual(by_name["b"].classification, STABLE_FAIL)

    def test_absent_run_is_not_an_execution(self) -> None:
        runs = [run(("a", "passed", 1.0)), run(("b", "passed", 1.0)), run(("a", "failed", 1.0))]
        (stats,) = [t for t in aggregate_runs(runs).tests if t.identifier == "a"]
        self.assertEqual(stats.executed_runs, 2)
        self.assertEqual(stats.classification, NEWLY_REGRESSED)

    def test_exact_pass_rate_and_flip_rate(self) -> None:
        (stats,) = aggregate_runs(history("t.x", "PFPF")).tests
        self.assertEqual(stats.pass_rate, 2 / 4)
        self.assertEqual(stats.flip_rate, 1.0)
        (stats,) = aggregate_runs(history("t.x", "PPPF")).tests
        self.assertEqual(stats.pass_rate, 3 / 4)
        self.assertEqual(stats.flip_rate, 1 / 3)

    def test_p95_is_nearest_rank(self) -> None:
        durations = [float(i) for i in range(1, 21)]  # 1..20
        runs = [run(("t.x", "passed", d)) for d in durations]
        (stats,) = aggregate_runs(runs).tests
        self.assertEqual(stats.p95_duration_s, 19.0)
        self.assertEqual(stats.total_duration_s, sum(durations))

    def test_p95_single_sample(self) -> None:
        (stats,) = aggregate_runs([run(("t.x", "passed", 7.5))]).tests
        self.assertEqual(stats.p95_duration_s, 7.5)

    def test_p95_excludes_skipped_runs(self) -> None:
        runs = [run(("t.x", "passed", 1.0)), run(("t.x", "skipped", 99.0))]
        (stats,) = aggregate_runs(runs).tests
        self.assertEqual(stats.p95_duration_s, 1.0)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_are_not_pass_or_fail(self) -> None:
        (stats,) = aggregate_runs(history("t.x", "PSS")).tests
        self.assertEqual(stats.executed_runs, 1)
        self.assertEqual(stats.skipped_runs, 2)
        self.assertEqual(stats.pass_rate, 1.0)
        self.assertEqual(stats.classification, STABLE_PASS)

    def test_skipped_between_failure_and_pass_does_not_flip(self) -> None:
        (stats,) = aggregate_runs(history("t.x", "FSP")).tests
        self.assertEqual(stats.flip_rate, 1.0)
        self.assertEqual(stats.classification, FLAKY)

    def test_test_skipped_in_every_run_is_listed_not_classified(self) -> None:
        report = aggregate_runs(history("t.only_skipped", "SS"))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("t.only_skipped",))
        self.assertEqual(report.counts, {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0})

    def test_empty_runs_list(self) -> None:
        report = aggregate_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_runs_with_empty_suites(self) -> None:
        report = aggregate_junit_documents(['<testsuite name="e"/>', "", "  "])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())

    def test_duplicate_identifier_in_one_run_takes_worst_status(self) -> None:
        document = suite(case("a", "passed", "1"), case("a", "failed", "2"))
        (stats,) = aggregate_junit_documents([document]).tests
        self.assertEqual(stats.failed_runs, 1)
        self.assertEqual(stats.total_duration_s, 3.0)


class TestRankingAndOutput(unittest.TestCase):
    def build(self):
        runs = [
            run(("stable.ok", "passed", 1.0), ("stable.bad", "failed", 1.0), ("flip", "passed", 1.0), ("reg", "passed", 1.0)),
            run(("stable.ok", "passed", 1.0), ("stable.bad", "failed", 1.0), ("flip", "failed", 1.0), ("reg", "failed", 1.0)),
            run(("stable.ok", "passed", 1.0), ("stable.bad", "failed", 1.0), ("flip", "passed", 1.0), ("reg", "failed", 1.0)),
        ]
        return aggregate_runs(runs)

    def test_ranking_by_flakiness_then_failures(self) -> None:
        names = [t.identifier for t in self.build().tests]
        self.assertEqual(names, ["flip", "reg", "stable.bad", "stable.ok"])

    def test_counts(self) -> None:
        self.assertEqual(
            dict(self.build().counts),
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )

    def test_json_is_deterministic_sorted_and_parseable(self) -> None:
        report = self.build()
        first = to_json(report)
        self.assertEqual(first, to_json(self.build()))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["tests"][0]["identifier"], "flip")
        self.assertEqual(data["tests"][0]["pass_rate"], 2 / 3)

    def test_markdown_table_ranked_and_deterministic(self) -> None:
        report = self.build()
        text = to_markdown(report)
        self.assertEqual(text, to_markdown(self.build()))
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertTrue(rows[0].startswith("| 1 | flip | flaky |"))
        self.assertTrue(rows[1].startswith("| 2 | reg | newly_regressed |"))

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = aggregate_runs([run(("a|b", "failed", 1.0))])
        self.assertIn("a\\|b", to_markdown(report))

    def test_markdown_empty_report(self) -> None:
        self.assertIn("no classified tests", to_markdown(aggregate_runs([])))


if __name__ == "__main__":
    unittest.main()
