import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_081 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
)

ENTITY_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY e "expanded">]>\n'
    '<testsuites><testsuite name="s">'
    '<testcase classname="c" name="t" time="0.1">&e;</testcase>'
    "</testsuite></testsuites>"
)


def suite(*cases: str) -> str:
    """Build a JUnit testsuites document from raw testcase snippets."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<testsuites><testsuite name=\"unit\">{''.join(cases)}</testsuite></testsuites>"
    )


def ok(name: str, time: str = "0.1") -> str:
    return f'<testcase classname="pkg.mod" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "0.1") -> str:
    return (
        f'<testcase classname="pkg.mod" name="{name}" time="{time}">'
        '<failure message="boom">secret-token-123</failure></testcase>'
    )


def skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}"><skipped/></testcase>'


def classes_of(report) -> dict:
    return {t.identifier: t.classification for t in report.tests}


class TestXmlEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_rejected_utf8_bytes(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC.encode("utf-8"))

    def test_doctype_rejected_utf16_with_bom(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC.encode("utf-16"))

    def test_doctype_rejected_utf16_without_bom(self) -> None:
        # The parser detects UTF-16 by itself; the rejection must not depend
        # on a byte-level or text-level search for "<!DOCTYPE".
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC.encode("utf-16-le"))

    def test_doctype_rejected_as_text(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC)

    def test_doctype_rejected_when_text_decoded_from_utf16(self) -> None:
        text = ENTITY_DOC.encode("utf-16-le").decode("utf-8", "replace")
        with self.assertRaises(ValueError):
            parse_junit_run(text)

    def test_doctype_without_entity_rejected(self) -> None:
        doc = '<!DOCTYPE testsuites><testsuites><testsuite/></testsuites>'
        with self.assertRaises(ValueError):
            parse_junit_run(doc)

    def test_entity_rejection_error_has_no_document_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(ENTITY_DOC)
        self.assertNotIn("expanded", str(ctx.exception))

    def test_malformed_xml_is_value_error(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase")
        self.assertIn("malformed", str(ctx.exception))

    def test_non_string_input_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(12)  # type: ignore[arg-type]

    def test_invalid_time_attribute_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(suite('<testcase name="t" time="nan"/>'))
        with self.assertRaises(ValueError):
            parse_junit_run(suite('<testcase name="t" time="-1"/>'))

    def test_namespaced_suite_is_parsed(self) -> None:
        doc = (
            '<testsuites xmlns="urn:x"><testsuite>'
            '<testcase classname="a" name="b"/></testsuite></testsuites>'
        )
        self.assertEqual(
            [r.identifier for r in parse_junit_run(doc)], ["a.b"]
        )


class TestEmptyAndSkippedInputs(unittest.TestCase):
    def test_empty_string_has_no_results(self) -> None:
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run(b""), ())

    def test_empty_suite_has_no_results(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(suite()), ())

    def test_empty_runs_produce_empty_report(self) -> None:
        report = analyze_runs([suite(), suite()])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())
        self.assertIn("No executed tests found.", report.to_markdown())

    def test_no_runs_at_all(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_skipped_case_is_not_executed(self) -> None:
        results = parse_junit_run(suite(skip("t"), ok("u")))
        self.assertEqual(
            {(r.identifier, r.status) for r in results},
            {("pkg.mod.t", "skipped"), ("pkg.mod.u", "passed")},
        )

    def test_skipped_runs_do_not_count_toward_pass_rate(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(skip("t")), suite(ok("t"))])
        (stats,) = report.tests
        self.assertEqual(stats.runs, 3)
        self.assertEqual(stats.executed, 2)
        self.assertEqual(stats.skipped, 1)
        self.assertEqual(stats.pass_rate, Fraction(1, 1))
        self.assertEqual(stats.classification, STABLE_PASS)

    def test_test_only_ever_skipped_is_listed_not_classified(self) -> None:
        report = analyze_runs([suite(skip("t")), suite(skip("t"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("pkg.mod.t",))

    def test_duplicate_identifier_in_one_run_failure_wins(self) -> None:
        results = parse_junit_run(suite(ok("t"), fail("t")))
        self.assertEqual([r.status for r in results], ["failed"])


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(ok("t")), suite(ok("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": STABLE_PASS})

    def test_stable_fail(self) -> None:
        report = analyze_runs([suite(fail("t")), suite(fail("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": STABLE_FAIL})

    def test_single_failing_run_is_stable_fail(self) -> None:
        report = analyze_runs([suite(fail("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": STABLE_FAIL})

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(ok("t")), suite(fail("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": NEWLY_REGRESSED})

    def test_pass_then_consecutive_failures_is_newly_regressed(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(fail("t")), suite(fail("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": NEWLY_REGRESSED})

    def test_skip_between_pass_and_fail_still_newly_regressed(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(skip("t")), suite(fail("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": NEWLY_REGRESSED})

    def test_fail_then_pass_is_flaky(self) -> None:
        report = analyze_runs([suite(fail("t")), suite(ok("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": FLAKY})

    def test_alternating_is_flaky(self) -> None:
        report = analyze_runs(
            [suite(ok("t")), suite(fail("t")), suite(ok("t")), suite(fail("t"))]
        )
        self.assertEqual(classes_of(report), {"pkg.mod.t": FLAKY})

    def test_pass_fail_pass_is_flaky_not_regressed(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(fail("t")), suite(ok("t"))])
        self.assertEqual(classes_of(report), {"pkg.mod.t": FLAKY})

    def test_exact_pass_rate_and_transitions(self) -> None:
        # pass, fail, pass: 2 of 3 passed; 2 transitions over 2 gaps = 1.
        report = analyze_runs([suite(ok("t")), suite(fail("t")), suite(ok("t"))])
        (stats,) = report.tests
        self.assertEqual(stats.pass_rate, Fraction(2, 3))
        self.assertEqual(stats.flakiness, Fraction(2, 2))
        self.assertEqual(stats.failed, 1)

    def test_transitions_are_relative_to_gaps(self) -> None:
        # pass, pass, fail, pass: one change over three gaps.
        report = analyze_runs(
            [suite(ok("t")), suite(ok("t")), suite(fail("t")), suite(ok("t"))]
        )
        (stats,) = report.tests
        self.assertEqual(stats.flakiness, Fraction(2, 3))
        self.assertEqual(stats.pass_rate, Fraction(3, 4))

    def test_missing_from_run_is_not_counted(self) -> None:
        report = analyze_runs([suite(ok("t")), suite(ok("other")), suite(ok("t"))])
        stats = {t.identifier: t for t in report.tests}
        self.assertEqual(stats["pkg.mod.t"].runs, 2)
        self.assertEqual(stats["pkg.mod.t"].classification, STABLE_PASS)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [suite(ok("t", str(i / 10))) for i in range(1, 21)]
        (stats,) = analyze_runs(runs).tests
        # 20 values: nearest rank ceil(0.95 * 20) = 19 -> 1.9 seconds.
        self.assertEqual(stats.duration_p95, 1.9)

    def test_duration_p95_uses_only_executed_runs(self) -> None:
        report = analyze_runs([suite(ok("t", "5.0")), suite(skip("t"))])
        (stats,) = report.tests
        self.assertEqual(stats.duration_p95, 5.0)


class TestTriageOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            suite(ok("stable"), fail("flip"), ok("broke"), fail("bad")),
            suite(ok("stable"), ok("flip"), ok("broke"), fail("bad")),
            suite(ok("stable"), fail("flip"), fail("broke"), fail("bad")),
        ]

    def test_ranking_by_flakiness_then_failures_then_identifier(self) -> None:
        report = analyze_runs(self.runs)
        order = [t.identifier for t in report.tests]
        self.assertEqual(order, ["pkg.mod.flip", "pkg.mod.broke", "pkg.mod.bad", "pkg.mod.stable"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = analyze_runs(self.runs).to_json()
        second = analyze_runs(list(self.runs)).to_json()
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(data["tests"][0]["pass_rate"], "1/3")
        self.assertEqual(data["tests"][0]["flakiness"], "1/1")

    def test_json_does_not_leak_failure_messages(self) -> None:
        self.assertNotIn("secret-token-123", analyze_runs(self.runs).to_json())
        self.assertNotIn("secret-token-123", analyze_runs(self.runs).to_markdown())

    def test_markdown_table_rows_follow_ranking(self) -> None:
        md = analyze_runs(self.runs).to_markdown()
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | pkg.mod.flip | flaky |", rows[0])
        self.assertIn("| 4 | pkg.mod.stable | stable_pass |", rows[3])
        self.assertIn("33.33% (1/3)", rows[0])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = analyze_runs([suite('<testcase classname="a|b" name="c"/>')])
        self.assertIn("a\\|b.c", report.to_markdown())

    def test_markdown_lists_skipped_only_tests(self) -> None:
        md = analyze_runs([suite(skip("gone"))]).to_markdown()
        self.assertIn("- pkg.mod.gone", md)

    def test_output_is_identical_for_identical_input(self) -> None:
        a = analyze_runs(self.runs)
        b = analyze_runs(self.runs)
        self.assertEqual(a.to_markdown(), b.to_markdown())


if __name__ == "__main__":
    unittest.main()
