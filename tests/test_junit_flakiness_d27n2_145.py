import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_145 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_run,
)

ENTITY_DOC = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY x "expanded">]>\n'
    "<testsuites><testsuite name=\"s\">"
    '<testcase classname="c" name="t">&x;</testcase>'
    "</testsuite></testsuites>\n"
)
# Same payload without an XML declaration, so no encoding mismatch can make
# the UTF-16 variants fail: a DOCTYPE is the only possible reason to reject.
ENTITY_BODY = ENTITY_DOC.split("?>\n", 1)[1]
PLAIN_DOC = (
    '<?xml version="1.0"?>\n<testsuites><testsuite name="s">'
    '<testcase classname="pkg" name="a" time="0.5"/>'
    "</testsuite></testsuites>"
)


def run_xml(**outcomes: str) -> str:
    """Build a one-suite JUnit report.

    Each keyword is a test name; the value is ``P`` (pass), ``F`` (fail),
    ``S`` (skip) or ``P:0.25`` style to set a duration.
    """
    cases = []
    for name, spec in outcomes.items():
        code, _, time = spec.partition(":")
        time_attr = f' time="{time}"' if time else ""
        if code == "P":
            cases.append(f'<testcase classname="pkg" name="{name}"{time_attr}/>')
        elif code == "F":
            cases.append(
                f'<testcase classname="pkg" name="{name}"{time_attr}>'
                '<failure message="m"/></testcase>'
            )
        elif code == "S":
            cases.append(
                f'<testcase classname="pkg" name="{name}"{time_attr}>'
                '<skipped/></testcase>'
            )
        else:
            raise AssertionError(code)
    body = "".join(cases)
    return f'<testsuites><testsuite name="s">{body}</testsuite></testsuites>'


def by_name(report, identifier):
    matches = [t for t in report.tests if t.identifier == identifier]
    assert len(matches) == 1, identifier
    return matches[0]


class TestXmlEntityRejection(unittest.TestCase):
    """C1: DOCTYPE/ENTITY payloads are refused by the parser itself."""

    def test_utf8_doctype_with_entity_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(ENTITY_DOC)
        self.assertNotIn("expanded", str(ctx.exception))

    def test_doctype_bytes_utf8_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_DOC.encode("utf-8"))

    def test_doctype_utf16_with_bom_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_BODY.encode("utf-16"))

    def test_doctype_utf16_without_bom_is_rejected(self):
        # Without a BOM the bytes contain no literal "<!DOCTYPE"; only the
        # parser's own encoding detection finds the declaration.
        data = ENTITY_BODY.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaises(ValueError):
            parse_junit_run(data)

    def test_doctype_utf16_big_endian_without_bom_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run(ENTITY_BODY.encode("utf-16-be"))

    def test_doctype_utf16_declared_in_text_is_rejected(self):
        # The text form: a str whose XML declaration names UTF-16.
        text = ENTITY_DOC.replace('encoding="UTF-8"', 'encoding="UTF-16"')
        self.assertIn('encoding="UTF-16"', text)
        with self.assertRaises(ValueError):
            parse_junit_run(text)

    def test_doctype_without_xml_declaration_is_rejected(self):
        text = '<!DOCTYPE r [<!ENTITY x "y">]><r>&x;</r>'
        with self.assertRaises(ValueError):
            parse_junit_run(text)

    def test_doctype_after_comment_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run("<!-- note --><!DOCTYPE r><r/>")

    def test_empty_doctype_without_entities_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run("<!DOCTYPE testsuites><testsuites/>")

    def test_entity_reference_without_doctype_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_junit_run(
                '<testsuites><testsuite><testcase name="a">&x;</testcase>'
                "</testsuite></testsuites>"
            )

    def test_rejection_stops_whole_analysis(self):
        with self.assertRaises(ValueError) as ctx:
            analyze_runs([PLAIN_DOC, ENTITY_DOC])
        self.assertIn("run 1", str(ctx.exception))

    def test_malformed_xml_is_rejected_without_echo(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))
        self.assertIn("line 1", str(ctx.exception))

    def test_plain_utf16_document_without_doctype_is_accepted(self):
        cases = parse_junit_run(PLAIN_DOC.encode("utf-16-le"))
        self.assertEqual([c.identifier for c in cases], ["pkg.a"])

    def test_non_document_type_is_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")

    def test_bad_time_attribute_is_rejected(self):
        for bad in ("nan", "inf", "-1", "1_0", "soon"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_junit_run(run_xml(t=f"P:{bad}"))


class TestRunParsing(unittest.TestCase):
    def test_outcomes_and_identifiers(self):
        xml = (
            "<testsuites>"
            '<testsuite name="a">'
            '<testcase classname="pkg.A" name="ok"/>'
            '<testcase classname="pkg.A" name="bad"><failure/></testcase>'
            '<testcase classname="pkg.A" name="err"><error/></testcase>'
            '<testcase classname="pkg.A" name="skip"><skipped/></testcase>'
            '<testcase name="bare"/>'
            "</testsuite></testsuites>"
        )
        results = {r.identifier: r.status for r in parse_junit_run(xml)}
        self.assertEqual(
            results,
            {
                "pkg.A.ok": "passed",
                "pkg.A.bad": "failed",
                "pkg.A.err": "failed",
                "pkg.A.skip": "skipped",
                "bare": "passed",
            },
        )

    def test_same_identifier_twice_in_one_run_merges_worst_status(self):
        xml = (
            "<testsuites>"
            '<testsuite><testcase classname="c" name="t" time="1.5"/>'
            '<testcase classname="c" name="t" time="0.5"><failure/></testcase>'
            "</testsuite></testsuites>"
        )
        (only,) = parse_junit_run(xml)
        self.assertEqual(only.status, "failed")
        self.assertEqual(only.duration_s, 2.0)

    def test_empty_suite_is_an_empty_run(self):
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(
            parse_junit_run('<testsuites><testsuite name="x"/></testsuites>'), ()
        )

    def test_whitespace_only_document_is_an_empty_run(self):
        self.assertEqual(parse_junit_run("  \n"), ())
        self.assertEqual(parse_junit_run(b"\n\t "), ())


class TestMultiRunClassification(unittest.TestCase):
    """C2: transitions across ordered runs, pass rates and duration p95."""

    def test_stable_pass(self):
        runs = [run_xml(t="P") for _ in range(3)]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual(test.flakiness_score, Fraction(0))

    def test_stable_fail(self):
        runs = [run_xml(t="F") for _ in range(3)]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, Fraction(0))
        self.assertEqual(test.failed_runs, 3)

    def test_newly_regressed_is_pass_then_persistent_fail(self):
        runs = [run_xml(t="P"), run_xml(t="P"), run_xml(t="F"), run_xml(t="F")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.history, "PPFF")
        self.assertEqual(test.pass_rate, Fraction(1, 2))
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.flakiness_score, Fraction(1, 3))

    def test_alternating_outcomes_are_flaky(self):
        runs = [run_xml(t="P"), run_xml(t="F"), run_xml(t="P"), run_xml(t="F")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 3)
        self.assertEqual(test.flakiness_score, Fraction(1))
        self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_fail_then_recovery_is_flaky_not_regression(self):
        runs = [run_xml(t="F"), run_xml(t="F"), run_xml(t="P")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(1, 3))

    def test_pass_fail_pass_is_flaky(self):
        runs = [run_xml(t="P"), run_xml(t="F"), run_xml(t="P")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        # two transitions over two adjacent pairs
        self.assertEqual(test.flakiness_score, Fraction(1))

    def test_skipped_runs_are_excluded_from_rate_and_transitions(self):
        runs = [run_xml(t="P"), run_xml(t="S"), run_xml(t="P"), run_xml(t="S")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.history, "PSPS")
        self.assertEqual(test.skipped_runs, 2)
        self.assertEqual(test.executed_runs, 2)
        self.assertEqual(test.pass_rate, Fraction(1))

    def test_skip_between_pass_and_fail_does_not_hide_transition(self):
        runs = [run_xml(t="P"), run_xml(t="S"), run_xml(t="F")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_skipped_only_test_is_unclassified(self):
        report = analyze_runs([run_xml(t="S"), run_xml(t="S")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified_tests, 1)

    def test_absent_runs_are_ignored(self):
        runs = [run_xml(t="P"), run_xml(other="F"), run_xml(t="P")]
        test = by_name(analyze_runs(runs), "pkg.t")
        self.assertEqual(test.history, "PP")
        self.assertEqual(test.classification, STABLE_PASS)

    def test_single_executed_run_has_zero_flakiness(self):
        test = by_name(analyze_runs([run_xml(t="F")]), "pkg.t")
        self.assertEqual(test.flakiness_score, Fraction(0))
        self.assertEqual(test.classification, STABLE_FAIL)

    def test_empty_suites_and_no_runs(self):
        report = analyze_runs(["<testsuites/>", "", b"  "])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.unclassified_tests, 0)
        self.assertEqual(analyze_runs([]).run_count, 0)

    def test_duration_p95_is_nearest_rank_over_executed_runs(self):
        durations = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 10.0]
        runs = [run_xml(t=f"P:{d}") for d in durations]
        runs.append(run_xml(t="S:99"))  # skipped durations are not sampled
        test = by_name(analyze_runs(runs), "pkg.t")
        # ceil(0.95 * 10) = 10th of 10 sorted values.
        self.assertEqual(test.duration_p95_s, 10.0)

    def test_duration_p95_with_twenty_samples(self):
        runs = [run_xml(t=f"P:{i}") for i in range(1, 21)]
        test = by_name(analyze_runs(runs), "pkg.t")
        # ceil(0.95 * 20) = 19th value.
        self.assertEqual(test.duration_p95_s, 19.0)

    def test_missing_time_counts_as_zero(self):
        test = by_name(analyze_runs([run_xml(t="P")]), "pkg.t")
        self.assertEqual(test.duration_p95_s, 0.0)


class TestEmptyAndRanking(unittest.TestCase):
    def test_ranking_flakiness_then_failures_then_name(self):
        runs = [
            run_xml(a="P", b="F", c="F", d="P", e="P"),
            run_xml(a="F", b="P", c="F", d="P", e="P"),
            run_xml(a="P", b="F", c="F", d="P", e="P"),
        ]
        report = analyze_runs(runs)
        # a (PFP) and b (FPF) are both flaky with score 1; b has more failed
        # runs so it ranks first.  c is stable_fail (3 failures) and ranks
        # above the stable_pass tests d and e, which tie on name after 0 failures.
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["pkg.b", "pkg.a", "pkg.c", "pkg.d", "pkg.e"],
        )


class TestDeterministicOutput(unittest.TestCase):
    """C3: sorted JSON and Markdown triage tables."""

    def sample_runs(self):
        return [
            run_xml(alpha="P:0.5", beta="F:1.0", gamma="P:2.0", delta="P:0.4"),
            run_xml(alpha="F:0.6", beta="F:1.5", gamma="P:2.5", delta="F:0.1"),
            run_xml(alpha="P:0.7", beta="F:1.0", gamma="P:2.0", delta="F:0.2"),
        ]

    def test_json_is_deterministic_and_sorted(self):
        first = analyze_runs(self.sample_runs()).to_json()
        second = analyze_runs(list(reversed(self.sample_runs()))).to_json()
        self.assertNotEqual(first, second)  # run order matters for history
        self.assertEqual(first, analyze_runs(self.sample_runs()).to_json())
        data = json.loads(first)
        self.assertEqual(data["run_count"], 3)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]],
            ["pkg.alpha", "pkg.delta", "pkg.beta", "pkg.gamma"],
        )
        # keys are emitted in sorted order
        self.assertEqual(list(data.keys()), sorted(data.keys()))
        self.assertEqual(list(data["tests"][0].keys()), sorted(data["tests"][0].keys()))

    def test_json_contains_exact_fractions_and_ranks(self):
        data = json.loads(analyze_runs(self.sample_runs()).to_json())
        by_id = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_id["pkg.beta"]["pass_rate"], "0/3")
        self.assertEqual(by_id["pkg.alpha"]["pass_rate"], "2/3")
        self.assertEqual(by_id["pkg.alpha"]["classification"], FLAKY)
        self.assertEqual(by_id["pkg.beta"]["classification"], STABLE_FAIL)
        self.assertEqual(by_id["pkg.gamma"]["classification"], STABLE_PASS)
        self.assertEqual(by_id["pkg.delta"]["classification"], NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.delta"]["history"], "PFF")
        self.assertEqual(by_id["pkg.delta"]["flakiness_score"], "1/2")
        self.assertEqual(by_id["pkg.delta"]["pass_rate"], "1/3")
        self.assertEqual(
            data["classification_counts"],
            {STABLE_PASS: 1, STABLE_FAIL: 1, FLAKY: 1, NEWLY_REGRESSED: 1},
        )
        self.assertEqual([t["rank"] for t in data["tests"]], [1, 2, 3, 4])

    def test_markdown_table_is_ranked_and_escaped(self):
        runs = [
            run_xml(**{"a|b": "P", "plain": "P"}),
            run_xml(**{"a|b": "F", "plain": "P"}),
        ]
        md = analyze_runs(runs).to_markdown()
        lines = md.splitlines()
        self.assertIn("| Rank | Test | Class |", md)
        self.assertIn("a\\|b", md)
        rows = [line for line in lines if line.startswith("| ") and "pkg." in line]
        self.assertEqual(len(rows), 2)
        self.assertIn("| 1 | pkg.a\\|b |", md)
        self.assertIn("| 2 | pkg.plain |", md)

    def test_markdown_for_empty_report(self):
        md = analyze_runs(["<testsuites/>"]).to_markdown()
        self.assertIn("Runs analysed: 1", md)
        self.assertIn("No classified tests.", md)
        self.assertNotIn("| Rank", md)

    def test_markdown_is_deterministic(self):
        self.assertEqual(
            analyze_runs(self.sample_runs()).to_markdown(),
            analyze_runs(self.sample_runs()).to_markdown(),
        )


if __name__ == "__main__":
    unittest.main()
