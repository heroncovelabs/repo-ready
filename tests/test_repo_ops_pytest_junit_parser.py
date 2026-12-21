import json
import unittest

from repo_ready.repo_ops_pytest_junit_parser import (
    ERROR,
    FAILED,
    PASSED,
    SKIPPED,
    PytestCaseResult,
    UnsafeXMLError,
    parse_pytest_junit_xml,
)

PUBLIC_REPO_REPORT = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" errors="1" failures="1" skipped="2" tests="6">
    <testcase classname="tests.test_public_repo" name="test_ok" time="0.01"/>
    <testcase classname="tests.test_public_repo" name="test_assert" time="0.02">
      <failure message="assert 1 == 2">hunter2 printed here</failure>
    </testcase>
    <testcase classname="tests.test_public_repo" name="test_setup" time="0.00">
      <error message="fixture failed">trace</error>
    </testcase>
    <testcase classname="tests.test_public_repo" name="test_skip" time="0.00">
      <skipped type="pytest.skip" message="not on linux"/>
    </testcase>
    <testcase classname="tests.test_public_repo" name="test_xfail" time="0.00">
      <skipped type="pytest.xfail" message="known bug"/>
    </testcase>
    <testcase classname="tests.test_public_repo" name="test_output" time="0.00">
      <system-out>captured</system-out>
    </testcase>
  </testsuite>
</testsuites>
"""


class TestParseCounts(unittest.TestCase):
    def test_counts_each_outcome(self) -> None:
        report = parse_pytest_junit_xml(PUBLIC_REPO_REPORT)
        self.assertEqual(
            (report.passed, report.failed, report.errors, report.skipped),
            (2, 1, 1, 2),
        )
        self.assertEqual(report.total, 6)
        self.assertFalse(report.ok)

    def test_cases_in_document_order(self) -> None:
        report = parse_pytest_junit_xml(PUBLIC_REPO_REPORT)
        self.assertEqual(
            report.cases[:3],
            (
                PytestCaseResult("tests.test_public_repo::test_ok", PASSED),
                PytestCaseResult("tests.test_public_repo::test_assert", FAILED),
                PytestCaseResult("tests.test_public_repo::test_setup", ERROR),
            ),
        )

    def test_bytes_input_matches_str_input(self) -> None:
        self.assertEqual(
            parse_pytest_junit_xml(PUBLIC_REPO_REPORT.encode("utf-8")),
            parse_pytest_junit_xml(PUBLIC_REPO_REPORT),
        )

    def test_single_testsuite_root(self) -> None:
        report = parse_pytest_junit_xml(
            '<testsuite name="pytest"><testcase name="test_a"/></testsuite>'
        )
        self.assertEqual(report.cases, (PytestCaseResult("test_a", PASSED),))
        self.assertTrue(report.ok)

    def test_empty_suite_has_zero_counts(self) -> None:
        report = parse_pytest_junit_xml("<testsuites/>")
        self.assertEqual(report.total, 0)
        self.assertTrue(report.ok)

    def test_error_takes_precedence_over_failure(self) -> None:
        report = parse_pytest_junit_xml(
            "<testsuite><testcase name='t'><failure/><error/></testcase></testsuite>"
        )
        self.assertEqual((report.failed, report.errors), (0, 1))

    def test_failure_takes_precedence_over_skip(self) -> None:
        report = parse_pytest_junit_xml(
            "<testsuite><testcase name='t'><skipped/><failure/></testcase></testsuite>"
        )
        self.assertEqual((report.failed, report.skipped), (1, 0))

    def test_namespaces_and_nested_suites(self) -> None:
        report = parse_pytest_junit_xml(
            '<j:testsuites xmlns:j="urn:private-repo">'
            "<j:testsuite><j:testsuite>"
            "<j:testcase name='inner'><j:skipped/></j:testcase>"
            "</j:testsuite></j:testsuite></j:testsuites>"
        )
        self.assertEqual(report.cases, (PytestCaseResult("inner", SKIPPED),))

    def test_suite_attributes_are_not_trusted(self) -> None:
        report = parse_pytest_junit_xml(
            '<testsuite tests="99" failures="42"><testcase name="t"/></testsuite>'
        )
        self.assertEqual((report.total, report.failed), (1, 0))

    def test_unnamed_case(self) -> None:
        report = parse_pytest_junit_xml("<testsuite><testcase/></testsuite>")
        self.assertEqual(report.cases[0].identifier, "<unnamed>")

    def test_deterministic(self) -> None:
        self.assertEqual(
            parse_pytest_junit_xml(PUBLIC_REPO_REPORT),
            parse_pytest_junit_xml(PUBLIC_REPO_REPORT),
        )


class TestReportHelpers(unittest.TestCase):
    def test_identifiers_sorted_and_deduplicated(self) -> None:
        report = parse_pytest_junit_xml(
            "<testsuite>"
            "<testcase classname='b' name='t'><failure/></testcase>"
            "<testcase classname='a' name='t'><failure/></testcase>"
            "<testcase classname='a' name='t'><failure/></testcase>"
            "</testsuite>"
        )
        self.assertEqual(report.failed, 3)
        self.assertEqual(report.identifiers(FAILED), ("a::t", "b::t"))

    def test_identifiers_rejects_unknown_outcome(self) -> None:
        report = parse_pytest_junit_xml("<testsuites/>")
        with self.assertRaises(ValueError):
            report.identifiers("flaky")

    def test_to_dict_is_json_serialisable_and_drops_messages(self) -> None:
        payload = parse_pytest_junit_xml(PUBLIC_REPO_REPORT).to_dict()
        self.assertEqual(
            payload,
            {
                "passed": 2,
                "failed": 1,
                "errors": 1,
                "skipped": 2,
                "total": 6,
                "ok": False,
                "failed_tests": ["tests.test_public_repo::test_assert"],
                "error_tests": ["tests.test_public_repo::test_setup"],
            },
        )
        self.assertNotIn("hunter2", json.dumps(payload))


class TestInvalidInput(unittest.TestCase):
    def test_non_text_input(self) -> None:
        for value in (None, 42, ["<testsuites/>"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_pytest_junit_xml(value)  # type: ignore[arg-type]

    def test_empty_input(self) -> None:
        for value in ("", "   \n", b""):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "empty"):
                    parse_pytest_junit_xml(value)

    def test_malformed_xml_hides_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML") as ctx:
            parse_pytest_junit_xml("<testsuite><testcase name='hunter2'>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_wrong_root_element(self) -> None:
        with self.assertRaisesRegex(ValueError, "root must be"):
            parse_pytest_junit_xml("<html><testcase name='t'/></html>")


class TestXXERejection(unittest.TestCase):
    def assert_rejected(self, xml: str) -> None:
        with self.assertRaises(UnsafeXMLError) as ctx:
            parse_pytest_junit_xml(xml)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertNotIn("passwd", str(ctx.exception))

    def test_external_entity(self) -> None:
        self.assert_rejected(
            '<?xml version="1.0"?>'
            '<!DOCTYPE testsuite [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            '<testsuite><testcase name="&xxe;"/></testsuite>'
        )

    def test_entity_expansion(self) -> None:
        self.assert_rejected(
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuite><testcase name='&b;'/></testsuite>"
        )

    def test_external_dtd_without_entities(self) -> None:
        self.assert_rejected(
            '<!DOCTYPE testsuite SYSTEM "http://example.invalid/passwd.dtd">'
            "<testsuite/>"
        )

    def test_doctype_after_comment_in_bytes(self) -> None:
        with self.assertRaises(UnsafeXMLError):
            parse_pytest_junit_xml(b"<!-- private repo --><!DOCTYPE x><testsuite/>")

    def test_doctype_text_inside_cdata_is_allowed(self) -> None:
        report = parse_pytest_junit_xml(
            "<testsuite><testcase name='t'>"
            "<system-out><![CDATA[<!DOCTYPE x>]]></system-out>"
            "</testcase></testsuite>"
        )
        self.assertEqual(report.passed, 1)


if __name__ == "__main__":
    unittest.main()
