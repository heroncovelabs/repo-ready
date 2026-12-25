import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o6a_082 import (
    CaseFlakiness,
    CaseId,
    CaseResult,
    FlakinessReport,
    analyze_runs,
    classify_outcomes,
    parse_junit_xml,
    percentile_95,
    render_json,
    render_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
CHILDREN = {"P": "", "F": "<failure>token=hunter2</failure>", "E": "<error/>", "S": "<skipped/>"}
CODES = {"P": "passed", "F": "failed", "S": "skipped"}


def suite(*cases: str) -> str:
    return f'<testsuites><testsuite name="unit">{"".join(cases)}</testsuite></testsuites>'


def case(name: str, code: str = "P", time: str = "0.5") -> str:
    return f'<testcase classname="C" name="{name}" time="{time}">{CHILDREN[code]}</testcase>'


def analyze(**histories: str) -> FlakinessReport:
    """Analyze tests given one outcome code per run; ``-`` means not reported."""
    length = max(len(codes) for codes in histories.values())
    return analyze_runs(
        (
            f"run-{index}",
            suite(
                *(
                    case(name, codes[index])
                    for name, codes in histories.items()
                    if codes[index] != "-"
                )
            ),
        )
        for index in range(length)
    )


def only(report: FlakinessReport) -> CaseFlakiness:
    (test,) = report.tests
    return test


class TestParseJunitXml(unittest.TestCase):
    def test_outcomes_identities_and_durations(self) -> None:
        results = parse_junit_xml(
            suite(case("ok"), case("bad", "F", "1"), case("err", "E", "2e-1"), case("skip", "S"))
        )
        self.assertEqual(
            results,
            (
                CaseResult(CaseId("unit", "C", "ok"), "passed", 0.5),
                CaseResult(CaseId("unit", "C", "bad"), "failed", 1.0),
                CaseResult(CaseId("unit", "C", "err"), "failed", 0.2),
                CaseResult(CaseId("unit", "C", "skip"), "skipped", 0.5),
            ),
        )

    def test_nested_suites_keep_document_order_and_nearest_name(self) -> None:
        xml = (
            '<testsuite name="outer"><testcase name="a"/>'
            '<testsuite name="inner"><testcase name="b"/></testsuite>'
            '<testsuite><testcase name="c"/></testsuite></testsuite>'
        )
        self.assertEqual(
            [str(result.case_id) for result in parse_junit_xml(xml)],
            ["outer::a", "inner::b", "outer::c"],
        )

    def test_deeply_nested_suites(self) -> None:
        depth = 5000
        xml = "<testsuite>" * depth + '<testcase name="deep"/>' + "</testsuite>" * depth
        self.assertEqual(len(parse_junit_xml(xml)), 1)

    def test_namespaces_comments_and_failure_precedence(self) -> None:
        xml = (
            '<t:testsuite xmlns:t="urn:x"><!-- note --><t:properties/>'
            '<t:testcase name="n"><t:skipped/><t:failure/></t:testcase></t:testsuite>'
        )
        self.assertEqual(parse_junit_xml(xml), (CaseResult(CaseId("", "", "n"), "failed", None),))

    def test_empty_suites(self) -> None:
        for xml in ("<testsuites/>", "<testsuite/>", suite()):
            self.assertEqual(parse_junit_xml(xml), ())

    def test_bytes_byte_order_mark_and_unicode(self) -> None:
        xml = '<?xml version="1.0" encoding="UTF-8"?>' + suite(case("tést_日本"))
        expected = parse_junit_xml(xml)
        self.assertEqual(expected[0].case_id.name, "tést_日本")
        for document in (BOM + xml, xml.encode(), (BOM + xml).encode()):
            self.assertEqual(parse_junit_xml(document), expected)

    def test_duration_formats(self) -> None:
        for raw, expected in (
            ("", None), (" 2 ", 2.0), ("0", 0.0), (".5", 0.5), ("1,234,567.5", 1234567.5),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(parse_junit_xml(suite(case("a", "P", raw)))[0].duration, expected)

    def test_invalid_durations(self) -> None:
        for raw in ("-1", "nan", "inf", "1e999", "fast", "1_0", "1,2", ".", "e5"):
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "testcase time"):
                parse_junit_xml(suite(case("a", "P", raw)))

    def test_doctype_and_entity_declarations_are_rejected(self) -> None:
        body = '<testsuite><testcase name="&x;"/></testsuite>'
        payloads = {
            "external": '<!DOCTYPE t [<!ENTITY x SYSTEM "file:///etc/passwd">]>' + body,
            "laughs": '<!DOCTYPE t [<!ENTITY y "ha"><!ENTITY x "&y;&y;">]>' + body,
            "parameter": '<!DOCTYPE t [<!ENTITY % p SYSTEM "http://x.invalid/">%p;]>' + body,
            "no_subset": "<!DOCTYPE testsuite><testsuite/>",
            "prolog": '<?xml version="1.0"?>\n<!-- c -->\n<!DOCTYPE t><testsuite/>',
            "bom": BOM + "<!DOCTYPE t><testsuite/>",
            "lowercase": "<!doctype t><testsuite/>",
            "bare_entity": '<!ENTITY x "y"><testsuite/>',
            "inside_root": '<testsuite><!ENTITY x "y"></testsuite>',
        }
        for label, payload in payloads.items():
            for document in (payload, payload.encode()):
                with self.subTest(label=label), self.assertRaisesRegex(ValueError, "DOCTYPE"):
                    parse_junit_xml(document)

    def test_utf16_payload_cannot_bypass_the_check(self) -> None:
        payload = "<!DOCTYPE t><testsuite/>"
        for encoding, message in (("utf-16", "UTF-8"), ("utf-16-le", "NUL"), ("utf-16-be", "NUL")):
            with self.subTest(encoding=encoding), self.assertRaisesRegex(ValueError, message):
                parse_junit_xml(payload.encode(encoding))

    def test_quoted_declarations_are_inert(self) -> None:
        xml = (
            "<testsuite><!-- <!DOCTYPE a> --><?pi <!ENTITY b> ?><testcase name='a'><system-out>"
            "<![CDATA[<!DOCTYPE html>]]> &lt;!ENTITY c&gt;</system-out></testcase></testsuite>"
        )
        self.assertEqual(len(parse_junit_xml(xml)), 1)

    def test_malformed_documents_do_not_leak_content(self) -> None:
        for document in (
            "", "  ", "hunter2", "<testsuite>", "<testsuite><!-- hunter2",
            "<testsuite name='&hunter2;'/>", "<testsuite name='hunter2\ud800'/>",
        ):
            with self.subTest(document=document):
                with self.assertRaisesRegex(ValueError, "malformed JUnit XML") as ctx:
                    parse_junit_xml(document)
                self.assertNotIn("hunter2", str(ctx.exception))

    def test_other_invalid_documents(self) -> None:
        for document, message in (
            (b"\xff\xfe", "UTF-8"),
            ("<html/>", "root must be"),
            ("<testsuite><testcase classname='C'/></testsuite>", "without a name"),
            ("<testsuite><testcase name=' '/></testsuite>", "without a name"),
        ):
            with self.subTest(document=document), self.assertRaisesRegex(ValueError, message):
                parse_junit_xml(document)

    def test_wrong_type(self) -> None:
        with self.assertRaisesRegex(TypeError, "NoneType"):
            parse_junit_xml(None)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        for codes, expected in {
            "P": "stable_pass",
            "PPP": "stable_pass",
            "F": "stable_fail",
            "FFF": "stable_fail",
            "PF": "newly_regressed",
            "PPFF": "newly_regressed",
            "PSF": "newly_regressed",
            "FP": "flaky",
            "PFP": "flaky",
            "PFPF": "flaky",
            "FPF": "flaky",
            "SPS": "stable_pass",
            "SFS": "stable_fail",
            "SS": "skipped",
            "": "skipped",
        }.items():
            with self.subTest(codes=codes):
                self.assertEqual(classify_outcomes([[CODES[code]] for code in codes]), expected)

    def test_mixed_outcomes_within_a_run_are_flaky(self) -> None:
        self.assertEqual(classify_outcomes([["passed", "failed"]]), "flaky")
        self.assertEqual(classify_outcomes([["passed"], ["passed", "failed"]]), "flaky")
        self.assertEqual(classify_outcomes([["passed"], ["failed", "failed"]]), "newly_regressed")

    def test_unknown_outcome(self) -> None:
        with self.assertRaisesRegex(ValueError, "failed, passed, skipped"):
            classify_outcomes([["passed"], ["exploded"]])


class TestPercentile(unittest.TestCase):
    def test_nearest_rank(self) -> None:
        for values, expected in (
            ([], None),
            ([3.0], 3.0),
            ([2.0, 1.0], 2.0),
            ([4.0] * 5, 4.0),
            (range(19, 0, -1), 19),
            (range(20, 0, -1), 19),
            (range(1, 22), 20),
            (range(1, 101), 95),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(percentile_95(values), expected)


class TestAnalyzeRuns(unittest.TestCase):
    def test_counts_exact_rate_and_flakiness(self) -> None:
        test = only(analyze(a="PFSPE"))
        self.assertEqual((test.passed, test.failed, test.skipped, test.executed), (2, 2, 1, 4))
        self.assertEqual(test.classification, "flaky")
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.transitions, 3)
        self.assertEqual(test.flakiness, Fraction(1))

        self.assertEqual(only(analyze(a="PPF")).pass_rate, Fraction(2, 3))
        self.assertEqual(only(analyze(a="PPF")).flakiness, 0)

    def test_skipped_only_test_has_no_rate_or_duration(self) -> None:
        test = only(analyze(a="SS"))
        self.assertEqual((test.classification, test.skipped), ("skipped", 2))
        self.assertIsNone(test.pass_rate)
        self.assertIsNone(test.duration_p95)

    def test_p95_ignores_skipped_and_missing_durations(self) -> None:
        report = analyze_runs(
            [
                ("1", suite(case("a", "P", "0.25"))),
                ("2", suite(case("a", "F", "1.75"))),
                ("3", suite(case("a", "S", "99"))),
                ("4", suite(case("a", "P", ""))),
            ]
        )
        self.assertEqual(only(report).duration_p95, 1.75)

    def test_run_order_decides_between_regressed_and_flaky(self) -> None:
        good, bad = ("z-good", suite(case("a"))), ("a-bad", suite(case("a", "F")))
        self.assertEqual(only(analyze_runs([good, bad])).classification, "newly_regressed")
        self.assertEqual(only(analyze_runs([bad, good])).classification, "flaky")

    def test_unreported_runs_are_not_evidence(self) -> None:
        test = only(analyze(a="P-F"))
        self.assertEqual(test.executed, 2)
        self.assertEqual([run.run_id for run in test.history], ["run-0", "run-2"])

    def test_repeated_case_and_surefire_retry_count_as_attempts(self) -> None:
        repeated = suite(case("a", "F"), case("a", "P"))
        surefire = suite('<testcase classname="C" name="a"><flakyFailure/></testcase>')
        for xml in (repeated, surefire):
            test = only(analyze_runs([("1", xml)]))
            self.assertEqual(test.classification, "flaky")
            self.assertEqual(test.history[0].outcomes, ("failed", "passed"))
            self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_same_name_in_different_suites_stays_separate(self) -> None:
        xml = (
            '<testsuites><testsuite name="x"><testcase name="t"/></testsuite>'
            '<testsuite name="y"><testcase name="t"><failure/></testcase></testsuite></testsuites>'
        )
        report = analyze_runs([("1", xml)])
        self.assertEqual(
            [(str(test.case_id), test.classification) for test in report.tests],
            [("y::t", "stable_fail"), ("x::t", "stable_pass")],
        )

    def test_ranking(self) -> None:
        report = analyze(
            z_pass="PPPPP", a_pass="PPPPP", regressed="PPPFF", broken="FFFFF",
            mild="PPFFP", mild_more="FFPFF", severe="PFPFP",
        )
        self.assertEqual(
            [test.case_id.name for test in report.tests],
            ["severe", "mild_more", "mild", "broken", "regressed", "a_pass", "z_pass"],
        )

    def test_large_history(self) -> None:
        test = only(analyze(a="P" * 999 + "F"))
        self.assertEqual(test.pass_rate, Fraction(999, 1000))
        self.assertEqual(test.classification, "newly_regressed")

    def test_invalid_runs(self) -> None:
        xml = suite()
        for runs, error, message in (
            ([], ValueError, "at least one run"),
            ([(" ", xml)], ValueError, "blank"),
            ([("1", xml), ("1", xml)], ValueError, "duplicate run_id '1'"),
            ([("1", xml), ("2", "<oops")], ValueError, "run '2': malformed"),
            ([("1", xml), ("2", "<!DOCTYPE t><testsuite/>")], ValueError, "run '2': .*DOCTYPE"),
            ([(1, xml)], TypeError, "run_id must be str"),
            ([("1", None)], TypeError, "document must be str or bytes"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(error, message):
                analyze_runs(runs)


class TestRendering(unittest.TestCase):
    def test_json(self) -> None:
        text = render_json(analyze(ok="PPP", wobbly="PFP", never="SSS"))
        payload = json.loads(text)
        self.assertEqual(text, json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.assertEqual(payload["runs"], ["run-0", "run-1", "run-2"])
        self.assertEqual(
            payload["summary"],
            {"flaky": 1, "newly_regressed": 0, "skipped": 1, "stable_fail": 0, "stable_pass": 1},
        )
        self.assertEqual([test["name"] for test in payload["tests"]], ["wobbly", "never", "ok"])
        self.assertEqual(
            payload["tests"][0],
            {
                "classification": "flaky",
                "classname": "C",
                "duration_p95_seconds": 0.5,
                "executed": 3,
                "failed": 1,
                "flakiness": 1.0,
                "history": [
                    {"outcomes": ["passed"], "run_id": "run-0"},
                    {"outcomes": ["failed"], "run_id": "run-1"},
                    {"outcomes": ["passed"], "run_id": "run-2"},
                ],
                "id": "unit::C::wobbly",
                "name": "wobbly",
                "pass_rate": 2 / 3,
                "pass_rate_exact": "2/3",
                "passed": 2,
                "rank": 1,
                "skipped": 0,
                "suite": "unit",
                "transitions": 2,
            },
        )
        self.assertIsNone(payload["tests"][1]["pass_rate"])
        self.assertIsNone(payload["tests"][1]["pass_rate_exact"])

    def test_markdown(self) -> None:
        self.assertEqual(
            render_markdown(analyze(ok="PPP", wobbly="PFP", broken="FFF", new="PSF")),
            """\
# Test flakiness report

Runs analyzed: 3

| Classification | Tests |
| --- | ---: |
| flaky | 1 |
| newly_regressed | 1 |
| stable_fail | 1 |
| stable_pass | 1 |
| skipped | 0 |

## Triage

| Rank | Test | Classification | Flakiness | Failures | Pass rate | Skipped | p95 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `unit::C::wobbly` | flaky | 100.00% | 1 | 66.67% (2/3) | 0 | 0.500s |
| 2 | `unit::C::broken` | stable_fail | 0.00% | 3 | 0.00% (0/3) | 0 | 0.500s |
| 3 | `unit::C::new` | newly_regressed | 0.00% | 1 | 50.00% (1/2) | 1 | 0.500s |
""",
        )

    def test_empty_suites_render(self) -> None:
        report = analyze_runs([("1", "<testsuites/>"), ("2", suite())])
        self.assertEqual(report.tests, ())
        self.assertEqual(json.loads(render_json(report))["tests"], [])
        self.assertTrue(render_markdown(report).endswith("## Triage\n\nNo failing tests.\n"))

    def test_markdown_cells_cannot_be_broken_by_names(self) -> None:
        xml = '<testsuite><testcase name="a|b&#10;`c` &lt;i&gt;"><failure/></testcase></testsuite>'
        markdown = render_markdown(analyze_runs([("1", xml)]))
        self.assertIn(
            "| 1 | `` a\\|b `c` <i> `` | stable_fail | 0.00% | 1 | 0.00% (0/1) | 0 | n/a |\n",
            markdown,
        )

    def test_output_ignores_document_order_and_drops_failure_text(self) -> None:
        cases = [case("a", "F"), case("b"), case("c", "F")]
        forward = analyze_runs([("1", suite(*cases))])
        backward = analyze_runs([("1", suite(*reversed(cases)))])
        for render in (render_json, render_markdown):
            self.assertEqual(render(forward), render(backward))
            self.assertNotIn("hunter2", render(forward))


if __name__ == "__main__":
    unittest.main()
