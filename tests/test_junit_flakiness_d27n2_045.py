import json
import unittest
from decimal import Decimal
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_045 import (
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    DoctypeRejectedError,
    TestResult,
    analyze,
    analyze_junit_documents,
    parse_junit_run,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

ENTITY_DOC = """\
<?xml version="1.0"?>
<!DOCTYPE testsuites [
  <!ENTITY boom "x">
]>
<testsuites><testsuite name="s">
  <testcase classname="c" name="t" time="1">
    <system-out>&boom;</system-out>
  </testcase>
</testsuite></testsuites>
"""

SIMPLE_DOCTYPE_DOC = (
    '<?xml version="1.0"?><!DOCTYPE testsuites>'
    '<testsuites><testsuite name="s"/></testsuites>'
)


def _run(*pairs: tuple[str, str, str]) -> list[TestResult]:
    """Build a run from (identifier, status, duration) triples."""
    return [TestResult(i, s, Decimal(d)) for i, s, d in pairs]


def _case(identifier: str, status: str) -> TestResult:
    return TestResult(identifier, status, Decimal(1))


def _classification(report, identifier: str) -> str:
    matches = [t for t in report.tests if t.identifier == identifier]
    if len(matches) != 1:
        raise AssertionError(f"expected one triage row for {identifier!r}")
    return matches[0].classification


def _junit(*cases: str) -> str:
    body = "".join(cases)
    return f'<?xml version="1.0"?><testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def _ok(name: str, time: str = "1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def _bad(name: str, time: str = "1") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure/></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}"><skipped/></testcase>'


class TestXmlParsing(unittest.TestCase):
    def test_parses_statuses_and_durations(self) -> None:
        doc = _junit(_ok("a", "0.5"), _bad("b", "2"), _skip("c"))
        results = parse_junit_run(doc)
        self.assertEqual(
            results,
            (
                TestResult("pkg.a", PASSED, Decimal("0.5")),
                TestResult("pkg.b", FAILED, Decimal("2")),
                TestResult("pkg.c", SKIPPED, Decimal(0)),
            ),
        )

    def test_error_child_counts_as_failure(self) -> None:
        doc = _junit('<testcase classname="pkg" name="e"><error/></testcase>')
        self.assertEqual(parse_junit_run(doc)[0].status, FAILED)

    def test_duplicate_identifier_in_one_run_is_merged(self) -> None:
        doc = _junit(_ok("a", "1"), _bad("a", "2"))
        self.assertEqual(
            parse_junit_run(doc), (TestResult("pkg.a", FAILED, Decimal(3)),)
        )

    def test_rejects_doctype_with_entities_fail_closed(self) -> None:
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(ENTITY_DOC)
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC.encode("utf-8"))

    def test_rejects_doctype_without_entities(self) -> None:
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(SIMPLE_DOCTYPE_DOC)

    def test_rejects_utf16_doctype_with_bom_as_bytes(self) -> None:
        data = ENTITY_DOC.encode("utf-16")
        self.assertTrue(data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"))
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(data)

    def test_rejects_utf16_doctype_without_bom_as_bytes(self) -> None:
        data = ENTITY_DOC.encode("utf-16-le")
        self.assertFalse(data.startswith((b"\xff\xfe", b"\xfe\xff")))
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(data)

    def test_rejects_doctype_in_text_with_leading_bom_char(self) -> None:
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(BOM + SIMPLE_DOCTYPE_DOC)

    def test_rejects_utf16_without_bom_decoded_to_text(self) -> None:
        # Real UTF-16LE data without a BOM, decoded to str: the parser still
        # sees the DOCTYPE, so the text path must refuse it too.
        text = ENTITY_DOC.encode("utf-16-le").decode("utf-16-le")
        self.assertNotIn(BOM, text)
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(text)

    def test_rejects_utf16_with_bom_decoded_to_text(self) -> None:
        text = ENTITY_DOC.encode("utf-16").decode("utf-16")
        with self.assertRaises(DoctypeRejectedError):
            parse_junit_run(text)

    def test_undefined_entity_is_malformed_not_expanded(self) -> None:
        doc = _junit('<testcase classname="pkg" name="x"><system-out>&nope;</system-out></testcase>')
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(doc)
        self.assertNotIsInstance(ctx.exception, DoctypeRejectedError)

    def test_malformed_xml_message_has_no_content(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><secret-token-123")
        self.assertNotIn("secret-token-123", str(ctx.exception))

    def test_rejects_non_text_input(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]

    def test_rejects_invalid_time(self) -> None:
        doc = _junit('<testcase classname="pkg" name="x" time="fast"/>')
        with self.assertRaises(ValueError):
            parse_junit_run(doc)


class TestEmptySuites(unittest.TestCase):
    def test_empty_document_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run(b""), ())

    def test_suite_without_testcases_yields_no_results(self) -> None:
        self.assertEqual(parse_junit_run(_junit()), ())

    def test_no_runs_gives_empty_report(self) -> None:
        report = analyze([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted, ())

    def test_empty_runs_count_but_add_no_tests(self) -> None:
        report = analyze([[], []])
        self.assertEqual(report.run_count, 2)
        self.assertEqual(report.tests, ())
        self.assertIn('"tests": []', report.to_json())

    def test_test_absent_from_some_runs_is_not_counted_there(self) -> None:
        report = analyze(
            [
                _run(("a", PASSED, "1")),
                [],
                _run(("a", PASSED, "1")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.classification, STABLE_PASS)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_runs_do_not_count_toward_pass_rate(self) -> None:
        report = analyze(
            [
                _run(("a", PASSED, "1")),
                _run(("a", SKIPPED, "0")),
                _run(("a", FAILED, "1")),
                _run(("a", SKIPPED, "0")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_skip_between_pass_and_fail_is_ignored_for_transitions(self) -> None:
        report = analyze(
            [
                _run(("a", PASSED, "1")),
                _run(("a", SKIPPED, "0")),
                _run(("a", PASSED, "1")),
            ]
        )
        (test,) = report.tests
        self.assertEqual(test.transitions, 0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_only_test_is_unexecuted_not_classified(self) -> None:
        report = analyze(
            [_run(("a", SKIPPED, "0")), _run(("a", SKIPPED, "0"))]
        )
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unexecuted, ("a",))
        self.assertIn("Skipped in every run", report.to_markdown())

    def test_skipped_only_in_xml_is_unexecuted(self) -> None:
        report = analyze_junit_documents([_junit(_skip("z"))])
        self.assertEqual(report.unexecuted, ("pkg.z",))


class TestMultiRunTransitions(unittest.TestCase):
    def _classify(self, *outcomes: str):
        report = analyze([_run(("t", status, "1")) for status in outcomes])
        return report.tests[0] if report.tests else None

    def test_all_pass_is_stable_pass(self) -> None:
        test = self._classify(PASSED, PASSED, PASSED)
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.transitions, 0)

    def test_all_fail_is_stable_fail(self) -> None:
        test = self._classify(FAILED, FAILED)
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_pass_then_fail_is_newly_regressed(self) -> None:
        test = self._classify(PASSED, PASSED, FAILED)
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_pass_then_persistent_failure_is_newly_regressed(self) -> None:
        test = self._classify(PASSED, FAILED, FAILED, FAILED)
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_fail_then_pass_is_flaky(self) -> None:
        test = self._classify(FAILED, PASSED)
        self.assertEqual(test.classification, FLAKY)

    def test_pass_fail_pass_is_flaky(self) -> None:
        test = self._classify(PASSED, FAILED, PASSED)
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 2)

    def test_alternating_is_flaky_with_full_flakiness(self) -> None:
        test = self._classify(PASSED, FAILED, PASSED, FAILED)
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flakiness, Fraction(1))

    def test_fail_then_recovery_then_fail_is_flaky(self) -> None:
        test = self._classify(FAILED, PASSED, FAILED)
        self.assertEqual(test.classification, FLAKY)

    def test_exact_pass_rate_and_flakiness_fractions(self) -> None:
        test = self._classify(PASSED, FAILED, PASSED)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1, 1))
        test = self._classify(PASSED, PASSED, FAILED, PASSED, PASSED)
        self.assertEqual(test.pass_rate, Fraction(4, 5))
        self.assertEqual(test.flakiness, Fraction(2, 4))

    def test_duration_p95_nearest_rank(self) -> None:
        durations = [str(v) for v in range(1, 21)]  # 1..20 seconds
        report = analyze([_run(("t", PASSED, d)) for d in durations])
        self.assertEqual(report.tests[0].duration_p95, Decimal(19))

    def test_duration_p95_uses_only_executed_runs(self) -> None:
        report = analyze(
            [
                _run(("t", PASSED, "2")),
                _run(("t", SKIPPED, "900")),
            ]
        )
        self.assertEqual(report.tests[0].duration_p95, Decimal(2))

    def test_run_count_and_failure_counts(self) -> None:
        report = analyze(
            [
                _run(("a", PASSED, "1"), ("b", FAILED, "1")),
                _run(("a", FAILED, "1"), ("b", FAILED, "1")),
            ]
        )
        self.assertEqual(report.run_count, 2)
        by_id = {t.identifier: t for t in report.tests}
        self.assertEqual(by_id["a"].failed_runs, 1)
        self.assertEqual(by_id["b"].failed_runs, 2)

    def test_duplicate_identifier_in_run_object_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            analyze([_run(("a", PASSED, "1"), ("a", FAILED, "1"))])


class TestRankingAndOutput(unittest.TestCase):
    def _report(self):
        return analyze(
            [
                _run(("alpha", PASSED, "1"), ("beta", FAILED, "1"), ("gamma", PASSED, "1"), ("delta", PASSED, "1")),
                _run(("alpha", FAILED, "1"), ("beta", FAILED, "1"), ("gamma", FAILED, "1"), ("delta", PASSED, "1")),
                _run(("alpha", PASSED, "1"), ("beta", FAILED, "1"), ("gamma", FAILED, "1"), ("delta", PASSED, "1")),
            ]
        )

    def test_ranking_by_flakiness_then_failures(self) -> None:
        report = self._report()
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["alpha", "gamma", "beta", "delta"],
        )
        self.assertEqual(_classification(report, "alpha"), FLAKY)
        self.assertEqual(_classification(report, "gamma"), NEWLY_REGRESSED)
        self.assertEqual(_classification(report, "beta"), STABLE_FAIL)
        self.assertEqual(_classification(report, "delta"), STABLE_PASS)

    def test_json_is_sorted_and_deterministic(self) -> None:
        report = self._report()
        first = report.to_json()
        self.assertEqual(first, self._report().to_json())
        payload = json.loads(first)
        self.assertEqual(list(payload.keys()), sorted(payload.keys()))
        self.assertEqual(payload["run_count"], 3)
        alpha = payload["tests"][0]
        self.assertEqual(alpha["pass_rate"], "2/3")
        self.assertEqual(alpha["flakiness"], "1")
        self.assertEqual(alpha["duration_p95"], "1")
        self.assertEqual(list(alpha.keys()), sorted(alpha.keys()))

    def test_markdown_table_is_ranked(self) -> None:
        markdown = self._report().to_markdown()
        rows = [line for line in markdown.splitlines() if line.startswith("| ") and line[2:3].isdigit()]
        self.assertEqual(len(rows), 4)
        self.assertIn("| 1 | alpha | flaky | 3 | 2/3 | 1 |", rows[0])
        self.assertIn("| 2 | gamma | newly_regressed |", rows[1])
        self.assertEqual(markdown, self._report().to_markdown())

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        report = analyze([_run(("a|b", PASSED, "1"))])
        self.assertIn("a\\|b", report.to_markdown())

    def test_analyze_junit_documents_end_to_end(self) -> None:
        report = analyze_junit_documents(
            [
                _junit(_ok("x"), _bad("y")),
                _junit(_bad("x"), _bad("y")),
                _junit(_ok("x"), _bad("y")),
            ]
        )
        self.assertEqual(_classification(report, "pkg.x"), FLAKY)
        self.assertEqual(_classification(report, "pkg.y"), STABLE_FAIL)


if __name__ == "__main__":
    unittest.main()
