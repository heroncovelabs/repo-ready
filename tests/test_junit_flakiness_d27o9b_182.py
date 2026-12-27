import json
import unittest

from repo_ready.junit_flakiness_d27o9b_182 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    CaseResult,
    analyze_junit_documents,
    analyze_runs,
    parse_junit_document,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

DOCTYPE_DOC = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE r [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite><testcase name=\"t&e;\"/></testsuite></testsuites>\n"
)

SIMPLE_DOC = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="unit">
    <testcase classname="pkg.a" name="ok" time="0.5"/>
    <testcase classname="pkg.a" name="bad" time="1.25"><failure>secret=hunter2</failure></testcase>
    <testcase classname="pkg.a" name="err"><error type="E">boom</error></testcase>
    <testcase classname="pkg.a" name="skip"><skipped/></testcase>
  </testsuite>
</testsuites>
"""


def run(**outcomes: str) -> list[CaseResult]:
    """One CI run from ``name=status`` pairs, e.g. ``run(a=PASSED)``."""
    return [CaseResult(identifier=k, status=v, duration=1.0) for k, v in outcomes.items()]


def history(identifier: str, statuses: str) -> list[list[CaseResult]]:
    """Runs for one test; ``p`` pass, ``f`` fail, ``s`` skip."""
    mapping = {"p": PASSED, "f": FAILED, "s": SKIPPED}
    return [[CaseResult(identifier, mapping[c], 1.0)] for c in statuses]


def classify(identifier: str, statuses: str):
    report = analyze_runs(history(identifier, statuses))
    (test,) = report.tests
    return test


class TestXmlParsing(unittest.TestCase):
    """C1: stdlib parsing with DOCTYPE/ENTITY payloads refused by the parser."""

    def test_simple_document_outcomes(self) -> None:
        cases = parse_junit_document(SIMPLE_DOC)
        self.assertEqual(
            [(c.identifier, c.status) for c in cases],
            [
                ("pkg.a.ok", PASSED),
                ("pkg.a.bad", FAILED),
                ("pkg.a.err", FAILED),
                ("pkg.a.skip", SKIPPED),
            ],
        )
        self.assertEqual(cases[0].duration, 0.5)
        self.assertIsNone(cases[3].duration)

    def test_doctype_refused_utf8_bytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(DOCTYPE_DOC.encode("utf-8"))

    def test_doctype_refused_utf16_with_bom(self) -> None:
        data = DOCTYPE_DOC.encode("utf-16")  # encode() writes a BOM
        self.assertTrue(data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"))
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(data)

    def test_doctype_refused_utf16_without_bom(self) -> None:
        data = DOCTYPE_DOC.encode("utf-16-le")  # no byte order mark
        self.assertNotIn(b"<!DOCTYPE", data)  # bytes never contain it as ASCII
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(data)

    def test_doctype_refused_utf16_be_without_bom(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(DOCTYPE_DOC.encode("utf-16-be"))

    def test_doctype_refused_as_text(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(DOCTYPE_DOC)

    def test_doctype_refused_as_text_with_bom(self) -> None:
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(BOM + DOCTYPE_DOC)

    def test_doctype_refused_after_comment_in_prolog(self) -> None:
        doc = "<!-- hi --><!DOCTYPE r><testsuites/>"
        with self.assertRaisesRegex(ValueError, "DOCTYPE"):
            parse_junit_document(doc.encode("utf-8"))

    def test_undefined_entity_fails_closed(self) -> None:
        doc = '<testsuites><testsuite><testcase name="&xxe;"/></testsuite></testsuites>'
        with self.assertRaisesRegex(ValueError, "malformed"):
            parse_junit_document(doc)

    def test_malformed_xml_rejected_without_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_document("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_text_input_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_document(123)  # type: ignore[arg-type]


class TestTransitions(unittest.TestCase):
    """C2: classification over ordered CI runs."""

    def test_always_pass_is_stable_pass(self) -> None:
        self.assertEqual(classify("t", "ppp").classification, STABLE_PASS)

    def test_always_fail_is_stable_fail(self) -> None:
        self.assertEqual(classify("t", "fff").classification, STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        test = classify("t", "ppf")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flip_count, 1)

    def test_single_pass_then_fail_is_newly_regressed(self) -> None:
        self.assertEqual(classify("t", "pf").classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        self.assertEqual(classify("t", "fp").classification, FLAKY)

    def test_alternating_is_flaky(self) -> None:
        self.assertEqual(classify("t", "pfpf").classification, FLAKY)

    def test_regression_then_recovery_is_flaky(self) -> None:
        self.assertEqual(classify("t", "ppffp").classification, FLAKY)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        test = classify("t", "pfpp")
        self.assertEqual((test.passed, test.failed, test.executed), (3, 1, 4))
        self.assertEqual(test.pass_rate, 0.75)
        self.assertEqual(test.flip_count, 2)
        self.assertEqual(test.flakiness, 2 / 3)

    def test_pass_rate_is_exact_fraction(self) -> None:
        self.assertEqual(classify("t", "ppf").pass_rate, 2 / 3)

    def test_duration_p95_nearest_rank(self) -> None:
        runs = [
            [CaseResult("t", PASSED, float(d))] for d in range(1, 21)
        ]  # durations 1..20
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.duration_p95, 19.0)

    def test_duration_p95_single_value(self) -> None:
        (test,) = analyze_runs([[CaseResult("t", PASSED, 0.25)]]).tests
        self.assertEqual(test.duration_p95, 0.25)

    def test_test_absent_from_some_runs_is_not_counted(self) -> None:
        runs = [run(a=PASSED), run(b=FAILED), run(a=PASSED, b=FAILED)]
        report = analyze_runs(runs)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["a"].runs_seen, 2)
        self.assertEqual(by_name["a"].classification, STABLE_PASS)
        self.assertEqual(by_name["b"].runs_seen, 2)
        self.assertEqual(by_name["b"].classification, STABLE_FAIL)

    def test_duplicate_identifier_in_one_run_fails_if_any_copy_failed(self) -> None:
        runs = [
            [
                CaseResult("t", PASSED, 1.0),
                CaseResult("t", FAILED, 1.0),
            ]
        ]
        (test,) = analyze_runs(runs).tests
        self.assertEqual(test.failed, 1)
        self.assertEqual(test.passed, 0)

    def test_run_order_matters(self) -> None:
        self.assertEqual(classify("t", "fp").classification, FLAKY)
        self.assertEqual(classify("t", "pf").classification, NEWLY_REGRESSED)

    def test_analyze_junit_documents_end_to_end(self) -> None:
        report = analyze_junit_documents([SIMPLE_DOC, SIMPLE_DOC.encode("utf-8")])
        self.assertEqual(report.run_count, 2)
        by_name = {t.identifier: t for t in report.tests}
        self.assertEqual(by_name["pkg.a.bad"].classification, STABLE_FAIL)
        self.assertEqual(by_name["pkg.a.ok"].classification, STABLE_PASS)


class TestSkippedAndEmpty(unittest.TestCase):
    """C4: skipped tests and empty suites."""

    def test_skipped_outcomes_excluded_from_pass_rate(self) -> None:
        test = classify("t", "psp")
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.skipped, 1)
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skip_between_pass_and_fail_is_not_a_transition(self) -> None:
        test = classify("t", "psf")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flip_count, 1)

    def test_always_skipped_is_listed_not_classified(self) -> None:
        report = analyze_runs(history("t", "ss"))
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("t",))

    def test_skipped_only_test_does_not_contribute_to_counts(self) -> None:
        report = analyze_runs(history("t", "ss"))
        self.assertEqual(
            report.by_classification(),
            {STABLE_PASS: 0, STABLE_FAIL: 0, FLAKY: 0, NEWLY_REGRESSED: 0},
        )

    def test_empty_testsuites_document(self) -> None:
        self.assertEqual(parse_junit_document("<testsuites/>"), [])
        self.assertEqual(parse_junit_document("<testsuites><testsuite/></testsuites>"), [])

    def test_blank_document_is_empty(self) -> None:
        self.assertEqual(parse_junit_document(""), [])
        self.assertEqual(parse_junit_document(BOM + "  \n"), [])
        self.assertEqual(parse_junit_document(b"  \n"), [])

    def test_no_runs_yields_empty_report(self) -> None:
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())

    def test_runs_without_cases_yield_empty_report(self) -> None:
        report = analyze_runs([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())


class TestRendering(unittest.TestCase):
    """C3: deterministic JSON and Markdown ranked by flakiness then failures."""

    def setUp(self) -> None:
        self.runs = [
            [
                CaseResult("zeta.stable", PASSED, 0.1),
                CaseResult("alpha.flaky", PASSED, 0.2),
                CaseResult("beta.broken", FAILED, 0.3),
                CaseResult("gamma.regressed", PASSED, 0.4),
            ],
            [
                CaseResult("zeta.stable", PASSED, 0.1),
                CaseResult("alpha.flaky", FAILED, 0.2),
                CaseResult("beta.broken", FAILED, 0.3),
                CaseResult("gamma.regressed", FAILED, 0.4),
            ],
            [
                CaseResult("zeta.stable", PASSED, 0.1),
                CaseResult("alpha.flaky", PASSED, 0.2),
                CaseResult("beta.broken", FAILED, 0.3),
                CaseResult("gamma.regressed", FAILED, 0.4),
            ],
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        report = analyze_runs(self.runs)
        first = to_json(report)
        self.assertEqual(first, to_json(analyze_runs(self.runs)))
        self.assertTrue(first.endswith("\n"))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["classification_counts"][FLAKY], 1)

    def test_json_ranking_flakiness_then_failures(self) -> None:
        data = json.loads(to_json(analyze_runs(self.runs)))
        order = [t["identifier"] for t in data["tests"]]
        # alpha flakiness 1.0; gamma 0.5; beta and zeta 0 (beta has more failures).
        self.assertEqual(order[0], "alpha.flaky")
        self.assertEqual(order.index("gamma.regressed"), 1)
        self.assertEqual(order[-1], "zeta.stable")

    def test_json_carries_exact_pass_rate(self) -> None:
        data = json.loads(to_json(analyze_runs(self.runs)))
        by_name = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_name["alpha.flaky"]["pass_rate"], 2 / 3)
        self.assertEqual(by_name["alpha.flaky"]["classification"], FLAKY)
        self.assertEqual(by_name["gamma.regressed"]["classification"], NEWLY_REGRESSED)

    def test_markdown_table_is_ranked_and_deterministic(self) -> None:
        report = analyze_runs(self.runs)
        text = to_markdown(report)
        self.assertEqual(text, to_markdown(analyze_runs(self.runs)))
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | alpha.flaky | flaky |", rows[0])
        self.assertIn("| 4 | zeta.stable | stable_pass |", rows[3])

    def test_markdown_escapes_identifiers(self) -> None:
        report = analyze_runs([[CaseResult("a|b*c", PASSED, None)]])
        self.assertIn(r"a\|b\*c", to_markdown(report))

    def test_markdown_lists_skipped_only(self) -> None:
        report = analyze_runs(history("only.skipped", "s"))
        self.assertIn("- only.skipped", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
