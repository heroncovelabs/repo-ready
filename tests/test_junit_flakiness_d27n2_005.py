import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_005 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_testcases,
    to_json,
    to_markdown,
)

DOCTYPE_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE t [<!ENTITY a "x">]>\n'
    "<testsuites><testsuite><testcase name=\"t\">&a;</testcase></testsuite></testsuites>"
)


UTF16_DOCTYPE_DOC = (
    '<!DOCTYPE t [<!ENTITY a "x">]>\n'
    "<testsuites><testsuite><testcase name=\"&a;\"/></testsuite></testsuites>"
)
UTF16_DOCTYPE_DOC_DECLARED = UTF16_DOCTYPE_DOC.replace(
    "<!DOCTYPE", '<?xml version="1.0" encoding="UTF-16"?>\n<!DOCTYPE', 1
)


def suite(*cases: str, time_attr: str = "") -> str:
    """Build a JUnit document. Each case is 'name:P', 'name:F', 'name:E', 'name:S'
    or 'name:P@time'."""
    parts = []
    for spec in cases:
        name, _, rest = spec.partition(":")
        status, _, time = rest.partition("@")
        attr = f' time="{time}"' if time else ""
        if status == "P":
            parts.append(f'<testcase classname="c" name="{name}"{attr}/>')
        elif status == "F":
            parts.append(f'<testcase classname="c" name="{name}"{attr}><failure>x</failure></testcase>')
        elif status == "E":
            parts.append(f'<testcase classname="c" name="{name}"{attr}><error>x</error></testcase>')
        elif status == "S":
            parts.append(f'<testcase classname="c" name="{name}"{attr}><skipped/></testcase>')
        else:
            raise AssertionError(status)
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(parts)
        + "</testsuite></testsuites>"
    )


def by_name(report):
    return {t.identifier: t for t in report.tests}


class TestXmlParsingRejection(unittest.TestCase):
    def assert_rejected(self, document):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_testcases(document)
        self.assertIn("DOCTYPE", str(ctx.exception))

    def test_doctype_with_entity_rejected_utf8_bytes(self):
        self.assert_rejected(DOCTYPE_DOC.encode("utf-8"))

    def test_external_entity_doctype_rejected(self):
        doc = (
            b'<?xml version="1.0"?><!DOCTYPE t [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            b"<testsuites><testsuite><testcase name=\"&xxe;\"/></testsuite></testsuites>"
        )
        self.assert_rejected(doc)

    def test_nested_entity_expansion_payload_rejected(self):
        doc = (
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;&a;">]>'
            "<testsuites><testsuite><testcase name=\"&b;\"/></testsuite></testsuites>"
        )
        self.assert_rejected(doc.encode("utf-8"))

    def test_doctype_utf16_with_byte_order_mark_rejected(self):
        self.assert_rejected(UTF16_DOCTYPE_DOC.encode("utf-16"))
        self.assert_rejected(UTF16_DOCTYPE_DOC_DECLARED.encode("utf-16"))

    def test_doctype_utf16_without_byte_order_mark_rejected(self):
        # expat detects UTF-16 without a BOM by itself; the target still sees the DOCTYPE.
        self.assert_rejected(UTF16_DOCTYPE_DOC.encode("utf-16-le"))
        self.assert_rejected(UTF16_DOCTYPE_DOC.encode("utf-16-be"))
        self.assert_rejected(UTF16_DOCTYPE_DOC_DECLARED.encode("utf-16-le"))
        self.assert_rejected(UTF16_DOCTYPE_DOC_DECLARED.encode("utf-16-be"))

    def test_doctype_as_decoded_text_rejected(self):
        self.assert_rejected(DOCTYPE_DOC)
        self.assert_rejected(UTF16_DOCTYPE_DOC_DECLARED)

    def test_doctype_text_inside_cdata_is_allowed(self):
        doc = (
            '<testsuites><testsuite><testcase name="t">'
            "<system-out><![CDATA[<!DOCTYPE html>]]></system-out>"
            "</testcase></testsuite></testsuites>"
        )
        cases = parse_junit_testcases(doc.encode("utf-8"))
        self.assertEqual([c.identifier for c in cases], ["t"])

    def test_malformed_xml_error_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_testcases("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("malformed", str(ctx.exception))

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_testcases(123)
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_failure_child_text_is_not_retained(self):
        doc = '<testsuites><testsuite><testcase name="t"><failure>token=hunter2</failure></testcase></testsuite></testsuites>'
        (case,) = parse_junit_testcases(doc)
        self.assertNotIn("hunter2", repr(case))


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self):
        report = analyze_runs([suite("a:P"), suite("a:P"), suite("a:P")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.flakiness, Fraction(0))
        self.assertEqual(t.transitions, 0)

    def test_stable_fail_counts_error_as_failure(self):
        report = analyze_runs([suite("a:F"), suite("a:E")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual((t.passed, t.failed), (0, 2))
        self.assertEqual(t.pass_rate, Fraction(0))

    def test_flaky_pass_fail_pass(self):
        report = analyze_runs([suite("a:P"), suite("a:F"), suite("a:P")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.transitions, 2)
        self.assertEqual(t.flakiness, Fraction(1))
        self.assertEqual(t.pass_rate, Fraction(2, 3))

    def test_flaky_fail_then_pass_is_not_regression(self):
        report = analyze_runs([suite("a:F"), suite("a:P")])
        self.assertEqual(by_name(report)["c.a"].classification, FLAKY)

    def test_newly_regressed_pass_then_persistent_fail(self):
        report = analyze_runs([suite("a:P"), suite("a:P"), suite("a:F"), suite("a:F")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.transitions, 1)
        self.assertEqual(t.flakiness, Fraction(1, 3))

    def test_pass_fail_pass_fail_is_flaky_not_regressed(self):
        report = analyze_runs([suite("a:P"), suite("a:F"), suite("a:P"), suite("a:F")])
        self.assertEqual(by_name(report)["c.a"].classification, FLAKY)

    def test_single_run_has_zero_flakiness(self):
        t = by_name(analyze_runs([suite("a:F")]))["c.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.flakiness, Fraction(0))

    def test_test_absent_from_some_runs_only_counts_where_present(self):
        report = analyze_runs([suite("a:P"), suite("b:F"), suite("a:F")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.runs, 2)
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_order_of_runs_matters(self):
        forward = by_name(analyze_runs([suite("a:P"), suite("a:F")]))["c.a"]
        backward = by_name(analyze_runs([suite("a:F"), suite("a:P")]))["c.a"]
        self.assertEqual(forward.classification, NEWLY_REGRESSED)
        self.assertEqual(backward.classification, FLAKY)

    def test_exact_pass_rate_is_a_fraction(self):
        runs = [suite("a:P"), suite("a:P"), suite("a:F")]
        t = by_name(analyze_runs(runs))["c.a"]
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(float(t.pass_rate), 2 / 3)


class TestSkippedTests(unittest.TestCase):
    def test_skip_is_not_a_pass_or_failure(self):
        report = analyze_runs([suite("a:P"), suite("a:S"), suite("a:P")])
        t = by_name(report)["c.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 1)
        self.assertEqual(t.pass_rate, Fraction(1))
        self.assertEqual(t.transitions, 0)

    def test_skip_between_pass_and_fail_does_not_hide_transition(self):
        t = by_name(analyze_runs([suite("a:P"), suite("a:S"), suite("a:F")]))["c.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)
        self.assertEqual(t.executed, 2)

    def test_skip_only_tests_are_listed_not_classified(self):
        report = analyze_runs([suite("a:S", "b:P"), suite("a:S")])
        self.assertEqual(report.skipped_only, ("c.a",))
        self.assertNotIn("c.a", [t.identifier for t in report.tests])

    def test_skip_only_test_excluded_from_durations(self):
        report = analyze_runs([suite("a:S@9.0")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ("c.a",))


class TestEmptySuites(unittest.TestCase):
    def test_empty_runs_list(self):
        report = analyze_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_empty_document_and_whitespace_document(self):
        self.assertEqual(parse_junit_testcases(""), ())
        self.assertEqual(parse_junit_testcases(b"  \n"), ())

    def test_suite_without_testcases_counts_as_run_only(self):
        report = analyze_runs(["<testsuites><testsuite/></testsuites>", suite("a:P")])
        self.assertEqual(report.run_count, 2)
        t = by_name(report)["c.a"]
        self.assertEqual(t.runs, 1)
        self.assertEqual(t.classification, STABLE_PASS)


class TestDurationP95(unittest.TestCase):
    def test_nearest_rank_p95(self):
        # 20 samples 1..20: ceil(0.95 * 20) = 19th smallest = 19.0
        runs = [suite(f"a:P@{i}") for i in range(20, 0, -1)]
        t = by_name(analyze_runs(runs))["c.a"]
        self.assertEqual(t.duration_p95_s, 19.0)

    def test_p95_small_sample(self):
        t = by_name(analyze_runs([suite("a:P@0.5"), suite("a:F@2.0")]))["c.a"]
        self.assertEqual(t.duration_p95_s, 2.0)

    def test_invalid_times_are_ignored(self):
        doc = (
            '<testsuites><testsuite>'
            '<testcase classname="c" name="a" time="nan"/>'
            '<testcase classname="c" name="a" time="-1"/>'
            '<testcase classname="c" name="a" time="oops"/>'
            "</testsuite></testsuites>"
        )
        t = by_name(analyze_runs([doc]))["c.a"]
        self.assertIsNone(t.duration_p95_s)

    def test_missing_time_has_no_p95(self):
        t = by_name(analyze_runs([suite("a:P")]))["c.a"]
        self.assertIsNone(t.duration_p95_s)


class TestOutput(unittest.TestCase):
    def setUp(self):
        self.report = analyze_runs([
            suite("stable:P", "flip:P", "bad:F", "reg:P"),
            suite("stable:P", "flip:F", "bad:F", "reg:F"),
            suite("stable:P", "flip:P", "bad:F", "reg:F"),
        ])

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(self.report)
        self.assertEqual(first, to_json(analyze_runs([
            suite("stable:P", "flip:P", "bad:F", "reg:P"),
            suite("stable:P", "flip:F", "bad:F", "reg:F"),
            suite("stable:P", "flip:P", "bad:F", "reg:F"),
        ])))
        payload = json.loads(first)
        self.assertEqual(payload["run_count"], 3)
        self.assertEqual(
            [t["identifier"] for t in payload["tests"]],
            ["c.flip", "c.reg", "c.bad", "c.stable"],
        )
        self.assertEqual(payload["tests"][0]["flakiness"], 1.0)
        self.assertEqual(payload["tests"][2]["classification"], STABLE_FAIL)
        self.assertEqual(list(payload["tests"][0].keys()), sorted(payload["tests"][0].keys()))

    def test_markdown_ranked_by_flakiness_then_failures(self):
        md = to_markdown(self.report)
        rows = [line for line in md.splitlines() if line.startswith("| ") and line[2].isdigit()]
        names = [row.split("|")[2].strip() for row in rows]
        # flip (flakiness 1) > reg (1/2) > bad (0, 3 failures) > stable (0, 0 failures)
        self.assertEqual(names, ["c.flip", "c.reg", "c.bad", "c.stable"])
        self.assertIn("| newly_regressed |", md)
        self.assertIn("| flaky |", md)

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs([suite("a|b:P")])
        self.assertIn("c.a\\|b", to_markdown(report))

    def test_markdown_lists_skipped_only_tests(self):
        report = analyze_runs([suite("a:S")])
        self.assertIn("- c.a", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
