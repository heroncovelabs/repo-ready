import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_m23_b01 import (
    JUnitError,
    classify_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

EMPTY = "<testsuite/>"
PUBLIC_RUN_FUNCTIONS = (classify_runs, render_json, render_markdown)


def case(name: str, outcome: str = "", time: str | None = None) -> str:
    attr = "" if time is None else f' time="{time}"'
    child = f"<{outcome}/>" if outcome else ""
    return f'<testcase classname="c" name="{name}"{attr}>{child}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def history(*outcomes: str) -> list[str]:
    return [suite(case("t", outcome)) for outcome in outcomes]


class TestParse(unittest.TestCase):
    def test_outcomes(self) -> None:
        xml = suite(
            case("a"),
            case("b", "failure"),
            case("c", "error"),
            case("d", "skipped"),
            '<testcase name="e" status="notrun"/>',
        )
        self.assertEqual(
            {c.name: c.status for c in parse_junit_xml(xml)},
            {"a": "passed", "b": "failed", "c": "failed", "d": "skipped",
             "e": "skipped"},
        )

    def test_nesting_namespace_bytes_and_bom(self) -> None:
        xml = (
            '<testsuite xmlns="urn:x"><testsuite>'
            '<testcase name="é"/></testsuite></testsuite>'
        )
        for document in (xml, "\ufeff" + xml, xml.encode("utf-8"), xml.encode("utf-16")):
            self.assertEqual(parse_junit_xml(document)[0].name, "é")

    def test_empty_suites(self) -> None:
        for xml in (EMPTY, "<testsuites/>", suite()):
            self.assertEqual(parse_junit_xml(xml), ())

    def test_duplicates_merge(self) -> None:
        xml = suite(case("t", "failure", "1"), case("t", "", "2"))
        (result,) = parse_junit_xml(xml)
        self.assertEqual(
            (result.status, result.duration, result.retried_flaky),
            ("failed", 2.0, True),
        )

    def test_wrong_types(self) -> None:
        for value in (None, 1, bytearray(b"<testsuite/>"), [EMPTY]):
            with self.assertRaises(TypeError):
                parse_junit_xml(value)  # type: ignore[arg-type]

    def test_invalid_documents(self) -> None:
        bad = (
            "",
            "  \n",
            b"",
            "\ufeff",
            "<testsuite>",
            "not xml",
            "\ud800",
            b'<?xml version="1.0" encoding="nope"?><testsuite/>',
            "<html/>",
            '<testcase name="a"/>',
            '<testsuites><testcase name="a"/></testsuites>',
            "<testsuite><testsuites/></testsuite>",
            "<testsuite><properties><testsuite/></properties></testsuite>",
            "<testsuite><testcase/></testsuite>",
            '<testsuite><testcase name=" "/></testsuite>',
        )
        for document in bad:
            with self.subTest(document=document), self.assertRaises(JUnitError):
                parse_junit_xml(document)

    def test_doctype_and_entities_rejected(self) -> None:
        payloads = (
            "<!DOCTYPE testsuite><testsuite/>",
            '<!DOCTYPE testsuite [<!ENTITY a "aaaa">]>'
            '<testsuite><testcase name="&a;"/></testsuite>',
            '<?xml version="1.0"?><!-- c --><!DOCTYPE testsuite SYSTEM '
            '"file:///etc/passwd"><testsuite/>',
        )
        for payload in payloads:
            for document in (payload, payload.encode("utf-16")):
                with self.assertRaisesRegex(JUnitError, "DOCTYPE"):
                    parse_junit_xml(document)
        with self.assertRaises(JUnitError):
            parse_junit_xml('<!ENTITY a "b"><testsuite/>')

    def test_doctype_text_in_cdata_is_allowed(self) -> None:
        xml = suite(
            '<testcase name="a"><system-out><![CDATA[<!DOCTYPE html>]]>'
            "</system-out></testcase>"
        )
        self.assertEqual(len(parse_junit_xml(xml)), 1)

    def test_time_limits(self) -> None:
        for text, expected in (("0", 0.0), (".5", 0.5), ("1.", 1.0),
                               ("2e1", 20.0), ("1e308", 1e308)):
            self.assertEqual(
                parse_junit_xml(suite(case("a", time=text)))[0].duration, expected
            )
        for text in ("", "-0.001", "-0", "nan", "inf", "1e309", "1,5", "1_0", "x"):
            with self.subTest(text=text), self.assertRaises(JUnitError):
                parse_junit_xml(suite(case("a", time=text)))


class TestClassify(unittest.TestCase):
    def test_transitions(self) -> None:
        table = (
            (("", ""), "stable_pass", Fraction(0)),
            (("failure", "error"), "stable_fail", Fraction(0)),
            (("", "failure"), "newly_regressed", Fraction(0)),
            (("", "", "failure", "failure"), "newly_regressed", Fraction(0)),
            (("failure", ""), "flaky", Fraction(1, 2)),
            (("", "failure", ""), "flaky", Fraction(2, 3)),
            (("", "skipped", "failure"), "newly_regressed", Fraction(0)),
            (("flakyFailure",), "flaky", Fraction(1)),
            (("flakyError", ""), "flaky", Fraction(1, 2)),
        )
        for outcomes, category, flakiness in table:
            with self.subTest(outcomes=outcomes):
                (row,) = classify_runs(history(*outcomes)).tests
                self.assertEqual((row.category, row.flakiness), (category, flakiness))

    def test_counts_and_exact_pass_rate(self) -> None:
        (row,) = classify_runs(history("", "", "failure", "skipped")).tests
        self.assertEqual((row.passed, row.failed, row.skipped), (2, 1, 1))
        self.assertEqual(row.pass_rate, Fraction(2, 3))

    def test_p95_nearest_rank(self) -> None:
        for count, expected in ((1, 1.0), (19, 19.0), (20, 19.0), (21, 20.0)):
            runs = [suite(case("t", time=str(i))) for i in range(count, 0, -1)]
            self.assertEqual(classify_runs(runs).tests[0].duration_p95, expected)
        self.assertIsNone(classify_runs(history("")).tests[0].duration_p95)

    def test_skipped_only_and_empty_runs(self) -> None:
        report = classify_runs([suite(case("s", "skipped")), EMPTY])
        self.assertEqual((report.run_count, report.tests), (2, ()))
        self.assertEqual(report.skipped_only, (("c", "s"),))

    def test_ranking(self) -> None:
        outcomes = {
            "a": ("", "", ""),
            "b": ("failure", "failure", "failure"),
            "c": ("", "failure", ""),
            "d": ("", "", "failure"),
            "e": ("failure", "", ""),
            "f": ("", "", ""),
        }
        runs = [
            suite(*(case(n, o[i]) for n, o in reversed(outcomes.items())))
            for i in range(3)
        ]
        self.assertEqual(
            [t.name for t in classify_runs(runs).tests],
            ["c", "e", "b", "d", "a", "f"],
        )

    def test_invalid_runs(self) -> None:
        for function in PUBLIC_RUN_FUNCTIONS:
            for value in (None, EMPTY, b"x", {EMPTY}, iter([EMPTY])):
                with self.assertRaises(TypeError):
                    function(value)  # type: ignore[arg-type]
            with self.assertRaisesRegex(TypeError, "run 2"):
                function([EMPTY, None])  # type: ignore[list-item]
            for empty in ([], ()):
                with self.assertRaises(ValueError):
                    function(empty)
            with self.assertRaisesRegex(JUnitError, "run 2"):
                function((EMPTY, ""))


class TestRender(unittest.TestCase):
    def test_json(self) -> None:
        runs = [suite(case("t", time="1.5")), suite(case("t", "failure"))]
        text = render_json(runs)
        self.assertEqual(text, render_json(tuple(runs)))
        expected = {
            "run_count": 2,
            "skipped_only": [],
            "tests": [
                {
                    "rank": 1, "classname": "c", "name": "t",
                    "category": "newly_regressed", "passed": 1, "failed": 1,
                    "skipped": 0, "pass_rate": "1/2", "flakiness": "0/1",
                    "duration_p95": 1.5,
                }
            ],
        }
        self.assertEqual(text, json.dumps(expected, indent=2, sort_keys=True) + "\n")

    def test_markdown(self) -> None:
        text = render_markdown([suite(case("a|b&#10;_", time="2"), case("s", "skipped"))])
        self.assertIn(
            "| 1 | c | a\\|b\\\\n\\_ | stable_pass | 0/1 | 0 | 1 | 0 | 1/1 | 2.0 |\n",
            text,
        )
        self.assertTrue(text.endswith("## Skipped only\n\n| Class | Test |\n"
                                      "| --- | --- |\n| c | s |\n"))

    def test_empty_report(self) -> None:
        self.assertEqual(
            render_markdown([EMPTY]),
            "# Flaky test triage\n\nRuns analyzed: 1\n\nNo passed or failed tests.\n",
        )
        self.assertEqual(json.loads(render_json([EMPTY]))["tests"], [])


if __name__ == "__main__":
    unittest.main()
