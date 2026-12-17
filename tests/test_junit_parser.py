import dataclasses
import textwrap
import unittest

from repo_ready.junit_parser import (
    TestCaseOutcome,
    TestRunSummary,
    parse_junit_xml,
    parse_tap,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"

JUNIT_REPORT = """\
<?xml version="1.0" encoding="UTF-8"?>
<testsuites>
  <testsuite name="unit" tests="5">
    <testcase classname="pkg.test_a" name="test_ok" time="0.01"/>
    <testcase classname="pkg.test_a" name="test_fail">
      <failure message="assert 1 == 2">Traceback: token=hunter2</failure>
    </testcase>
    <testcase classname="pkg.test_b" name="test_error">
      <error type="RuntimeError">boom</error>
    </testcase>
    <testcase classname="pkg.test_b" name="test_skip">
      <skipped message="not on linux"/>
    </testcase>
    <testcase classname="pkg.test_b" name="test_output">
      <system-out>hello</system-out>
    </testcase>
  </testsuite>
</testsuites>
"""


def tap(text: str) -> TestRunSummary:
    return parse_tap(textwrap.dedent(text).lstrip("\n"))


class TestDataclasses(unittest.TestCase):
    def test_outcome_and_summary_are_frozen(self) -> None:
        outcome = TestCaseOutcome("a", "passed")
        summary = TestRunSummary(1, 0, 0, (), (outcome,))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            outcome.status = "failed"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            summary.passed = 2  # type: ignore[misc]
        self.assertEqual(summary.total, 1)


class TestParseJunitXml(unittest.TestCase):
    def test_counts_and_failing_identifiers(self) -> None:
        summary = parse_junit_xml(JUNIT_REPORT)
        self.assertEqual(
            (summary.passed, summary.failed, summary.skipped, summary.total),
            (2, 2, 1, 5),
        )
        self.assertEqual(
            summary.failing_tests,
            ("pkg.test_a.test_fail", "pkg.test_b.test_error"),
        )
        self.assertEqual(
            summary.cases,
            (
                TestCaseOutcome("pkg.test_a.test_ok", "passed"),
                TestCaseOutcome("pkg.test_a.test_fail", "failed"),
                TestCaseOutcome("pkg.test_b.test_error", "failed"),
                TestCaseOutcome("pkg.test_b.test_skip", "skipped"),
                TestCaseOutcome("pkg.test_b.test_output", "passed"),
            ),
        )

    def test_failure_text_is_not_retained(self) -> None:
        summary = parse_junit_xml(JUNIT_REPORT)
        self.assertNotIn("hunter2", repr(summary))

    def test_single_testsuite_root_and_nested_suites(self) -> None:
        xml = """\
            <testsuite name="outer">
              <testsuite name="inner">
                <testcase name="deep"><failure/></testcase>
              </testsuite>
              <testcase name="shallow"/>
            </testsuite>
            """
        summary = parse_junit_xml(textwrap.dedent(xml))
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (1, 1, 0))
        self.assertEqual(summary.failing_tests, ("deep",))

    def test_namespaced_elements(self) -> None:
        xml = (
            '<t:testsuite xmlns:t="urn:x">'
            '<t:testcase classname="C" name="n"><t:failure/></t:testcase>'
            "</t:testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml).failing_tests, ("C.n",))

    def test_failure_wins_over_skipped_and_failures_are_deduplicated(self) -> None:
        xml = """\
            <testsuite>
              <testcase classname="C" name="z"><skipped/><failure/></testcase>
              <testcase classname="C" name="a"><error/></testcase>
              <testcase classname="C" name="z"><failure/></testcase>
            </testsuite>
            """
        summary = parse_junit_xml(textwrap.dedent(xml))
        self.assertEqual(summary.failed, 3)
        self.assertEqual(summary.failing_tests, ("C.a", "C.z"))

    def test_missing_names(self) -> None:
        xml = '<testsuite><testcase classname="OnlyClass"/><testcase/></testsuite>'
        summary = parse_junit_xml(xml)
        self.assertEqual(
            [case.identifier for case in summary.cases], ["OnlyClass", "<unnamed>"]
        )

    def test_empty_inputs(self) -> None:
        empty = TestRunSummary(0, 0, 0, (), ())
        for text in ("", "   \n\t", BOM):
            self.assertEqual(parse_junit_xml(text), empty)
        self.assertEqual(parse_junit_xml("<testsuites/>"), empty)

    def test_byte_order_mark_is_tolerated(self) -> None:
        summary = parse_junit_xml(BOM + "<testsuite><testcase name='a'/></testsuite>")
        self.assertEqual(summary.passed, 1)

    def test_malformed_xml_raises_value_error_without_content(self) -> None:
        for text in ("<testsuite>", "secret=hunter2", "<a><b></a>"):
            with self.assertRaises(ValueError) as ctx:
                parse_junit_xml(text)
            self.assertNotIn("hunter2", str(ctx.exception))
            self.assertIsNone(ctx.exception.__cause__)

    def test_doctype_and_entities_are_rejected(self) -> None:
        external = """\
            <?xml version="1.0"?>
            <!-- comment -->
            <!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>
            <testsuite><testcase name="&xxe;"/></testsuite>
            """
        laughs = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )
        for text in (textwrap.dedent(external), laughs):
            with self.assertRaisesRegex(ValueError, "DOCTYPE"):
                parse_junit_xml(text)

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        xml = (
            "<testsuite><testcase name='html'><system-out>"
            "<![CDATA[<!DOCTYPE html>]]></system-out></testcase></testsuite>"
        )
        self.assertEqual(parse_junit_xml(xml).passed, 1)

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_xml(b"<testsuite/>")  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        self.assertEqual(parse_junit_xml(JUNIT_REPORT), parse_junit_xml(JUNIT_REPORT))


class TestParseTap(unittest.TestCase):
    def test_counts_and_failing_identifiers(self) -> None:
        summary = tap(
            """
            TAP version 13
            1..6
            ok 1 - adds numbers
            not ok 2 - subtracts numbers
              ---
              message: 'token=hunter2'
              ...
            ok 3 - network test # SKIP no network
            not ok 4 - flaky thing # TODO fix later
            # a diagnostic comment
            not ok 5 divides
            ok 6
            """
        )
        self.assertEqual(
            (summary.passed, summary.failed, summary.skipped, summary.total),
            (2, 2, 2, 6),
        )
        self.assertEqual(summary.failing_tests, ("divides", "subtracts numbers"))
        self.assertEqual(
            [case.identifier for case in summary.cases],
            [
                "adds numbers",
                "subtracts numbers",
                "network test",
                "flaky thing",
                "divides",
                "6",
            ],
        )
        self.assertNotIn("hunter2", repr(summary))

    def test_directives_are_case_insensitive(self) -> None:
        summary = tap(
            """
            ok 1 - a # skip
            ok 2 - b # Skipped: reason
            not ok 3 - c #todo
            """
        )
        self.assertEqual((summary.passed, summary.failed, summary.skipped), (0, 0, 3))

    def test_non_directive_comment_and_escaped_hash(self) -> None:
        summary = tap(
            r"""
            not ok 1 - issue \#42 regression
            not ok 2 - plain # just a note
            """
        )
        self.assertEqual(summary.failing_tests, ("issue #42 regression", "plain"))

    def test_unnumbered_tests_use_position(self) -> None:
        summary = tap(
            """
            ok
            not ok
            not ok -
            """
        )
        self.assertEqual(summary.failing_tests, ("2", "3"))

    def test_indented_subtests_are_ignored(self) -> None:
        summary = tap(
            """
            # Subtest: group
                not ok 1 - inner
                1..1
            not ok 1 - group
            """
        )
        self.assertEqual(summary.total, 1)
        self.assertEqual(summary.failing_tests, ("group",))

    def test_bail_out_stops_parsing(self) -> None:
        summary = tap(
            """
            ok 1 - first
            Bail out! database unavailable
            not ok 2 - never seen
            """
        )
        self.assertEqual((summary.passed, summary.failed), (1, 0))

    def test_lookalike_lines_are_ignored(self) -> None:
        summary = tap(
            """
            okay then
            not okay
            1..0 # SKIP nothing to do
            """
        )
        self.assertEqual(summary, TestRunSummary(0, 0, 0, (), ()))

    def test_empty_inputs_and_crlf(self) -> None:
        self.assertEqual(parse_tap(""), TestRunSummary(0, 0, 0, (), ()))
        self.assertEqual(parse_tap("\n \n"), TestRunSummary(0, 0, 0, (), ()))
        summary = parse_tap("ok 1 - a\r\nnot ok 2 - b\r\n")
        self.assertEqual(summary.failing_tests, ("b",))

    def test_non_string_input_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_tap(None)  # type: ignore[arg-type]

    def test_deterministic(self) -> None:
        text = "not ok 2 - b\nnot ok 1 - a\nnot ok 3 - b\n"
        first = parse_tap(text)
        self.assertEqual(first, parse_tap(text))
        self.assertEqual(first.failing_tests, ("a", "b"))


if __name__ == "__main__":
    unittest.main()
