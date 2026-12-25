import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o2_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    NOT_RUN,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    render_json,
    render_markdown,
)

CHILDREN = {"P": "", "F": "<failure message='token=hunter2'/>", "E": "<error/>", "S": "<skipped/>"}


def case(name: str, status: str, time: str = "1") -> str:
    return f"<testcase name='{name}' time='{time}'>{CHILDREN[status]}</testcase>"


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def history(statuses: str) -> list[str]:
    """One report per character; ``-`` leaves the test out of that run."""
    return [suite() if s == "-" else suite(case("t", s)) for s in statuses]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        table = (
            ("PPP", STABLE_PASS, Fraction(1), Fraction(0)),
            ("FEF", STABLE_FAIL, Fraction(0), Fraction(0)),
            ("PPF", NEWLY_REGRESSED, Fraction(2, 3), Fraction(0)),
            ("PFF", NEWLY_REGRESSED, Fraction(1, 3), Fraction(0)),
            ("PFP", FLAKY, Fraction(2, 3), Fraction(1)),
            ("PPFPF", FLAKY, Fraction(3, 5), Fraction(3, 4)),
            ("FFP", FLAKY, Fraction(1, 3), Fraction(1, 2)),
            ("PSF-", NEWLY_REGRESSED, Fraction(1, 2), Fraction(0)),
        )
        for statuses, classification, pass_rate, flakiness in table:
            with self.subTest(statuses=statuses):
                (test,) = analyze_junit_runs(history(statuses))
                self.assertEqual(
                    (test.classification, test.pass_rate, test.flakiness, test.history),
                    (classification, pass_rate, flakiness, statuses.replace("E", "F")),
                )

    def test_run_order_matters(self) -> None:
        (test,) = analyze_junit_runs(list(reversed(history("PFF"))))
        self.assertEqual(test.classification, FLAKY)

    def test_skipped_only_is_not_reported_as_passing(self) -> None:
        (test,) = analyze_junit_runs(history("SS"))
        self.assertEqual(test.classification, NOT_RUN)
        self.assertIsNone(test.pass_rate)
        self.assertIsNone(test.p95_s)
        self.assertEqual(test.skipped, 2)

    def test_retries_within_a_run_are_flaky(self) -> None:
        duplicate = suite(case("t", "F"), case("t", "P"))
        surefire = suite("<testcase name='t'><flakyFailure/></testcase>")
        for document in (duplicate, surefire):
            with self.subTest(document=document):
                (test,) = analyze_junit_runs([document])
                self.assertEqual(
                    (test.classification, test.history, test.failed, test.flakiness),
                    (FLAKY, "M", 1, Fraction(1)),
                )

    def test_empty_suites_and_no_runs(self) -> None:
        self.assertEqual(analyze_junit_runs([]), ())
        self.assertEqual(analyze_junit_runs(["<testsuites/>", "<testsuite/>"]), ())

    def test_p95_is_nearest_rank_and_ignores_skips(self) -> None:
        runs = [suite(case("t", "P", str(n))) for n in range(1, 21)]
        runs.append(suite(case("t", "S", "999")))
        (test,) = analyze_junit_runs(runs)
        self.assertEqual(test.p95_s, 19.0)


class TestParsing(unittest.TestCase):
    def test_identifier_and_bytes_with_bom(self) -> None:
        document = "<testsuite><testcase classname='pkg.C' name='n'/></testsuite>"
        for value in (document.encode("utf-8-sig"), document.encode("utf-16"), "\ufeff" + document):
            with self.subTest(value=value):
                (attempt,) = parse_junit_run(value)
                self.assertEqual(attempt.identifier, "pkg.C.n")
                self.assertIsNone(attempt.duration_s)

    def test_doctype_and_entities_are_rejected(self) -> None:
        payloads = (
            '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
            "<testsuite><testcase name='&x;'/></testsuite>",
            '<!DOCTYPE t [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><testsuite/>',
            "<!DOCTYPE testsuite><testsuite/>",
        )
        for payload in payloads:
            for value in (payload, payload.encode("utf-8"), payload.encode("utf-16")):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "run 2: .*DOCTYPE"):
                        analyze_junit_runs(["<testsuite/>", value])

    def test_doctype_text_in_cdata_is_allowed(self) -> None:
        document = suite(
            "<testcase name='t'><system-out><![CDATA[<!DOCTYPE html>]]></system-out></testcase>"
        )
        self.assertEqual(len(parse_junit_run(document)), 1)

    def test_invalid_reports_fail_closed(self) -> None:
        for document in ("", "<testsuite>", "<html/>", "&hunter2;", suite(case("t", "P", "nan")),
                         suite(case("t", "P", "-1")), suite(case("t", "P", "fast"))):
            with self.subTest(document=document):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(document)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_single_report_instead_of_sequence_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuite/>")


class TestReports(unittest.TestCase):
    def runs(self) -> list[str]:
        return [
            suite(case("steady", "P"), case("broken", "F"), case("wobbly", "P"), case("new", "P")),
            suite(case("steady", "P"), case("broken", "F"), case("wobbly", "F"), case("new", "P")),
            suite(case("steady", "P"), case("broken", "F"), case("wobbly", "P"), case("new", "F")),
        ]

    def test_ranked_by_flakiness_then_failures(self) -> None:
        names = [test.identifier for test in analyze_junit_runs(self.runs())]
        self.assertEqual(names, ["wobbly", "broken", "new", "steady"])

    def test_json_is_exact_and_independent_of_document_order(self) -> None:
        first = ["<testsuite>" + case("b", "P") + case("a", "P") + "</testsuite>"]
        second = ["<testsuite>" + case("a", "P") + case("b", "P") + "</testsuite>"]
        self.assertEqual(
            render_json(analyze_junit_runs(first)), render_json(analyze_junit_runs(second))
        )
        report = render_json(analyze_junit_runs(self.runs()))
        self.assertNotIn("hunter2", report)
        self.assertEqual(
            json.loads(report)["tests"][0],
            {
                "classification": FLAKY,
                "failed": 1,
                "flakiness": "1/1",
                "history": "PFP",
                "p95_s": 1.0,
                "pass_rate": "2/3",
                "passed": 2,
                "skipped": 0,
                "test": "wobbly",
            },
        )

    def test_markdown_table(self) -> None:
        lines = render_markdown(analyze_junit_runs(self.runs())).splitlines()
        self.assertEqual(len(lines), 6)
        self.assertEqual(
            lines[2], "| 1 | wobbly | flaky | 1/1 | 1 | 2/3 | 0 | 1.0 | `PFP` |"
        )

    def test_markdown_escapes_identifiers(self) -> None:
        document = suite("<testcase name='a|b&#10;&lt;img&gt; @team'/>")
        output = render_markdown(analyze_junit_runs([document]))
        self.assertEqual(len(output.splitlines()), 3)
        self.assertIn(r"a\|b &lt;img&gt; &#64;team", output)


if __name__ == "__main__":
    unittest.main()
