import json
import unittest

from repo_ready.junit_flakiness_d27o10c_169 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    JUnitParseError,
    analyze_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

ENTITY_DOC = """\
<?xml version="1.0"?>
<!DOCTYPE r [<!ENTITY e "SECRET-EXPANDED">]>
<testsuites><testsuite name="s"><testcase classname="c" name="t">
<system-out>&e;</system-out></testcase></testsuite></testsuites>
"""


def suite(*cases: tuple[str, str, str | None]) -> str:
    """Build a JUnit report. Each case is (name, status, time) with status p/f/s."""
    parts = []
    for name, status, time in cases:
        attr = f' time="{time}"' if time is not None else ""
        if status == "p":
            parts.append(f'<testcase classname="pkg" name="{name}"{attr}/>')
        elif status == "f":
            parts.append(
                f'<testcase classname="pkg" name="{name}"{attr}><failure/></testcase>'
            )
        else:
            parts.append(
                f'<testcase classname="pkg" name="{name}"{attr}><skipped/></testcase>'
            )
    return "<testsuites><testsuite name=\"s\">" + "".join(parts) + "</testsuite></testsuites>"


def history(identifier_statuses: str, name: str = "t") -> list[str]:
    """One report per character: p=pass, f=fail, s=skipped for test ``name``."""
    return [suite((name, status, None)) for status in identifier_statuses]


def record_for(report, identifier: str):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestXmlEntityRejection(unittest.TestCase):
    def assertRejected(self, data) -> None:
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_run(data)
        self.assertIn("DOCTYPE", str(ctx.exception))
        self.assertNotIn("SECRET", str(ctx.exception))

    def test_doctype_with_entity_rejected_as_utf8_bytes(self) -> None:
        self.assertRejected(ENTITY_DOC.encode("utf-8"))

    def test_doctype_rejected_as_utf16_with_bom(self) -> None:
        self.assertRejected(ENTITY_DOC.encode("utf-16"))

    def test_doctype_rejected_as_utf16_without_bom(self) -> None:
        # Expat detects BOM-less UTF-16 itself; a byte-level search would miss it.
        data = ENTITY_DOC.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        self.assertRejected(data)

    def test_doctype_rejected_as_text(self) -> None:
        self.assertRejected(ENTITY_DOC)

    def test_doctype_rejected_after_comment_and_pi(self) -> None:
        self.assertRejected(
            "<!-- lead --><?pi x?><!DOCTYPE r [<!ENTITY e 'x'>]><r/>"
        )

    def test_doctype_without_internal_subset_rejected(self) -> None:
        self.assertRejected("<!DOCTYPE testsuites><testsuites/>")

    def test_undeclared_entity_reference_is_malformed(self) -> None:
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_run("<testsuites><testsuite><testcase name=\"a\">&nope;</testcase></testsuite></testsuites>")
        self.assertIn("malformed", str(ctx.exception))

    def test_malformed_xml_raises_without_content(self) -> None:
        with self.assertRaises(JUnitParseError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_non_string_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]


class TestParseRun(unittest.TestCase):
    def test_counts_nested_cases_and_ignores_namespaces(self) -> None:
        outcomes = parse_junit_run(
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testcase classname="a" name="p" time="0.5"/>'
            '<ns:testcase name="f"><ns:failure/></ns:testcase>'
            "</ns:testsuite></ns:testsuites>"
        )
        self.assertEqual(outcomes["a.p"].status, "passed")
        self.assertEqual(outcomes["a.p"].duration, 0.5)
        self.assertEqual(outcomes["f"].status, "failed")

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self) -> None:
        outcomes = parse_junit_run(suite(("t", "p", None), ("t", "f", None)))
        self.assertEqual(outcomes["pkg.t"].status, "failed")

    def test_duplicate_identifier_skipped_only_if_all_skipped(self) -> None:
        outcomes = parse_junit_run(suite(("t", "s", None), ("t", "s", None)))
        self.assertEqual(outcomes["pkg.t"].status, "skipped")

    def test_empty_inputs_yield_no_outcomes(self) -> None:
        self.assertEqual(parse_junit_run(""), {})
        self.assertEqual(parse_junit_run("   \n"), {})
        self.assertEqual(parse_junit_run("<testsuites/>"), {})
        self.assertEqual(parse_junit_run("<testsuites><testsuite name='e'/></testsuites>"), {})


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        record = record_for(analyze_runs(history("ppp")), "pkg.t")
        self.assertEqual(record.classification, STABLE_PASS)
        self.assertEqual((record.passed, record.failed, record.executed_runs), (3, 0, 3))
        self.assertEqual(record.pass_rate, 1.0)
        self.assertEqual(record.flip_rate, 0.0)

    def test_stable_fail(self) -> None:
        record = record_for(analyze_runs(history("fff")), "pkg.t")
        self.assertEqual(record.classification, STABLE_FAIL)
        self.assertEqual(record.pass_rate, 0.0)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        record = record_for(analyze_runs(history("ppff")), "pkg.t")
        self.assertEqual(record.classification, NEWLY_REGRESSED)
        self.assertEqual(record.pass_rate, 0.5)
        self.assertEqual(record.flip_rate, round(1 / 3, 4))

    def test_single_transition_pass_then_fail_is_regression_at_two_runs(self) -> None:
        record = record_for(analyze_runs(history("pf")), "pkg.t")
        self.assertEqual(record.classification, NEWLY_REGRESSED)

    def test_pass_fail_pass_is_flaky(self) -> None:
        record = record_for(analyze_runs(history("pfp")), "pkg.t")
        self.assertEqual(record.classification, FLAKY)
        self.assertEqual(record.pass_rate, 0.6667)
        self.assertEqual(record.flip_rate, 1.0)

    def test_fail_then_pass_is_flaky_not_regression(self) -> None:
        record = record_for(analyze_runs(history("fp")), "pkg.t")
        self.assertEqual(record.classification, FLAKY)

    def test_second_regression_after_recovery_is_flaky(self) -> None:
        record = record_for(analyze_runs(history("ppfpf")), "pkg.t")
        self.assertEqual(record.classification, FLAKY)
        self.assertEqual(record.flip_rate, 0.75)

    def test_exact_pass_rate_rounding(self) -> None:
        record = record_for(analyze_runs(history("ppppppf")), "pkg.t")
        self.assertEqual(record.pass_rate, round(6 / 7, 4))

    def test_missing_from_run_is_not_counted(self) -> None:
        runs = [suite(("a", "p", None)), suite(("b", "f", None)), suite(("a", "f", None))]
        report = analyze_runs(runs)
        a = record_for(report, "pkg.a")
        self.assertEqual((a.executed_runs, a.classification), (2, NEWLY_REGRESSED))
        self.assertEqual(record_for(report, "pkg.b").executed_runs, 1)
        self.assertEqual(report.run_count, 3)

    def test_skipped_runs_excluded_from_rate_and_classification(self) -> None:
        record = record_for(analyze_runs(history("psp")), "pkg.t")
        self.assertEqual(record.classification, STABLE_PASS)
        self.assertEqual((record.executed_runs, record.skipped), (2, 1))
        self.assertEqual(record.pass_rate, 1.0)

    def test_skipped_then_fail_is_stable_fail(self) -> None:
        record = record_for(analyze_runs(history("sf")), "pkg.t")
        self.assertEqual(record.classification, STABLE_FAIL)
        self.assertEqual(record.flip_rate, 0.0)

    def test_skipped_only_test_is_unclassified(self) -> None:
        report = analyze_runs(history("ss"))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ("pkg.t",))

    def test_empty_suites_and_no_runs(self) -> None:
        report = analyze_runs(["<testsuites/>", "", suite()])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified, ())
        empty = analyze_runs([])
        self.assertEqual((empty.run_count, empty.tests), (0, ()))

    def test_entity_document_in_any_run_aborts_analysis(self) -> None:
        with self.assertRaises(JUnitParseError):
            analyze_runs([suite(("t", "p", None)), ENTITY_DOC.encode("utf-16")])

    def test_p95_nearest_rank(self) -> None:
        durations = [str(i / 10) for i in range(1, 11)]  # 0.1 .. 1.0
        report = analyze_runs([suite(("t", "p", d)) for d in durations])
        self.assertEqual(record_for(report, "pkg.t").duration_p95, 1.0)

        durations = [str(i) for i in range(1, 21)]  # 1 .. 20 -> rank 19
        report = analyze_runs([suite(("t", "p", d)) for d in durations])
        self.assertEqual(record_for(report, "pkg.t").duration_p95, 19.0)

    def test_p95_ignores_skipped_and_missing_durations(self) -> None:
        report = analyze_runs([suite(("t", "p", "2.5")), suite(("t", "s", "99")), suite(("t", "p", None))])
        self.assertEqual(record_for(report, "pkg.t").duration_p95, 2.5)
        report = analyze_runs([suite(("t", "p", None))])
        self.assertIsNone(record_for(report, "pkg.t").duration_p95)


class TestDeterministicOutput(unittest.TestCase):
    RUNS = [
        suite(("alpha", "p", "1"), ("beta", "f", "2"), ("gamma", "p", "0.2"), ("delta", "s", None)),
        suite(("alpha", "f", "1"), ("beta", "f", "2"), ("gamma", "p", "0.3")),
        suite(("alpha", "p", "1.5"), ("beta", "f", "2"), ("gamma", "p", "0.4")),
    ]

    def test_ranking_by_flip_rate_then_failures(self) -> None:
        report = analyze_runs(self.RUNS)
        self.assertEqual([t.identifier for t in report.tests], ["pkg.alpha", "pkg.beta", "pkg.gamma"])
        self.assertEqual(report.unclassified, ("pkg.delta",))

    def test_json_is_sorted_and_repeatable(self) -> None:
        first = to_json(analyze_runs(self.RUNS))
        second = to_json(analyze_runs(list(self.RUNS)))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))
        self.assertEqual(data["tests"][0]["classification"], FLAKY)
        self.assertEqual(data["unclassified"], ["pkg.delta"])

    def test_markdown_table_ranked_and_escaped(self) -> None:
        runs = [suite(("a|b", "p", None)), suite(("a|b", "f", None))]
        text = to_markdown(analyze_runs(runs + [suite(("zz", "f", None))]))
        lines = text.splitlines()
        self.assertIn("| 1 | pkg.a\\|b | newly_regressed |", "\n".join(lines))
        self.assertIn("| 2 | pkg.zz | stable_fail |", "\n".join(lines))
        table = [l for l in lines if l.startswith("| ") and not l.startswith(("| Rank", "| ---"))]
        self.assertEqual(len(table), 2)

    def test_markdown_lists_unclassified(self) -> None:
        text = to_markdown(analyze_runs(self.RUNS))
        self.assertIn("- pkg.delta", text)
        self.assertEqual(text, to_markdown(analyze_runs(self.RUNS)))


if __name__ == "__main__":
    unittest.main()
