import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d25o1_011 import (
    ABSENT,
    FAILED,
    FLAKY,
    NEWLY_REGRESSED,
    PASSED,
    SKIPPED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_xml,
    render_json,
    render_markdown,
)

CHILDREN = {"P": "", "F": "<failure/>", "E": "<error/>", "S": "<skipped/>"}


def case(code: str, name: str = "t", time: str = "0.5") -> str:
    return f'<testcase classname="m" name="{name}" time="{time}">{CHILDREN[code]}</testcase>'


def suite(*cases: str) -> str:
    return f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>"


def only(codes: str):
    (test,) = analyze_runs([suite(case(code)) for code in codes]).tests
    return test


class TestClassification(unittest.TestCase):
    def test_multi_run_transitions(self) -> None:
        expected = {
            "P": STABLE_PASS,
            "PPP": STABLE_PASS,
            "F": STABLE_FAIL,
            "FE": STABLE_FAIL,
            "PF": NEWLY_REGRESSED,
            "PPFF": NEWLY_REGRESSED,
            "PSFSF": NEWLY_REGRESSED,
            "FP": FLAKY,
            "PFP": FLAKY,
            "PFPF": FLAKY,
        }
        for codes, classification in expected.items():
            with self.subTest(codes=codes):
                self.assertEqual(only(codes).classification, classification)

    def test_exact_pass_rate_and_flakiness(self) -> None:
        test = only("PFP")
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.flakiness, Fraction(1))
        self.assertEqual((test.passes, test.failures), (2, 1))
        self.assertEqual(only("PPFF").flakiness, 0)

    def test_retries_within_one_run_are_flaky(self) -> None:
        for document in (
            suite(case("F"), case("P")),
            suite('<testcase classname="m" name="t"><flakyFailure/></testcase>'),
        ):
            with self.subTest(document=document):
                (test,) = analyze_runs([document]).tests
                self.assertEqual(test.classification, FLAKY)
                self.assertEqual(test.history, (FLAKY,))
                self.assertEqual(test.pass_rate, Fraction(1, 2))

    def test_rerun_failures_count_as_failures(self) -> None:
        document = suite(
            '<testcase name="t"><failure/><rerunFailure/><rerunError/></testcase>'
        )
        (test,) = analyze_runs([document]).tests
        self.assertEqual((test.classification, test.failures), (STABLE_FAIL, 3))

    def test_skipped_and_absent_runs(self) -> None:
        report = analyze_runs(
            [suite(case("P"), case("S", "never")), suite(case("S")), suite()]
        )
        (test,) = report.tests
        self.assertEqual(test.history, (PASSED, SKIPPED, ABSENT))
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, 1)
        self.assertEqual(report.skipped_only, ("m.never",))

    def test_duration_p95_is_nearest_rank(self) -> None:
        runs = [suite(case("P", time=str(n))) for n in range(20, 0, -1)]
        self.assertEqual(analyze_runs(runs).tests[0].duration_p95, 19.0)
        self.assertEqual(analyze_runs(runs[:1]).tests[0].duration_p95, 20.0)

    def test_unusable_and_skipped_durations_are_ignored(self) -> None:
        runs = [suite(case("P", time=value)) for value in ("x", "nan", "-1", "inf")]
        runs.append(suite(case("S", time="9")))
        self.assertIsNone(analyze_runs(runs).tests[0].duration_p95)


class TestEmptyInput(unittest.TestCase):
    def test_empty_suites_and_documents(self) -> None:
        report = analyze_runs(["", "<testsuites/>", "<testsuite/>"])
        self.assertEqual((report.run_count, report.tests, report.skipped_only), (3, (), ()))
        self.assertIn("No executed tests.", render_markdown(report))

    def test_no_runs(self) -> None:
        report = analyze_runs([])
        self.assertEqual(json.loads(render_json(report))["tests"], [])


class TestRejection(unittest.TestCase):
    def test_doctype_and_entities_are_rejected(self) -> None:
        payloads = (
            '<!DOCTYPE a [<!ENTITY x "boom">]><testsuite>&x;</testsuite>',
            '<?xml version="1.0"?>\n<!-- c --><!DOCTYPE testsuite SYSTEM "file:///x">'
            "<testsuite/>",
            '\ufeff  <?pi ?> <!DOCTYPE testsuite><testsuite/>',
            '<!ENTITY x "boom"><testsuite/>',
        )
        for payload in payloads:
            for document in (payload, payload.encode("utf-8")):
                with self.subTest(document=document):
                    with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
                        parse_junit_xml(document)

    def test_non_utf8_bytes_are_rejected(self) -> None:
        document = "<!DOCTYPE testsuite><testsuite/>".encode("utf-16")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            parse_junit_xml(document)

    def test_doctype_text_in_output_is_allowed(self) -> None:
        document = suite(
            '<testcase name="t"><system-out><![CDATA[<!DOCTYPE html>]]></system-out>'
            "</testcase>"
        )
        self.assertEqual(parse_junit_xml(document)[0].attempts, (PASSED,))

    def test_malformed_report_names_the_run_without_content(self) -> None:
        with self.assertRaisesRegex(ValueError, "^run 1: malformed") as caught:
            analyze_runs(["<testsuite/>", "<testsuite>hunter2"])
        self.assertNotIn("hunter2", str(caught.exception))

    def test_wrong_root_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_xml("<html/>")

    def test_wrong_types(self) -> None:
        for value in ("<testsuite/>", [None]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    analyze_runs(value)  # type: ignore[arg-type]


class TestRendering(unittest.TestCase):
    def test_ranking_and_determinism(self) -> None:
        def run(codes: str, order: int) -> str:
            cases = [case(c, n) for c, n in zip(codes, ("ok", "broken", "flip", "new"))]
            return suite(*cases[::order])

        codes = ("PFPP", "PFFP", "PFPF")
        report = analyze_runs([run(c, 1) for c in codes])
        self.assertEqual(
            [(t.identifier, t.classification) for t in report.tests],
            [
                ("m.flip", FLAKY),
                ("m.broken", STABLE_FAIL),
                ("m.new", NEWLY_REGRESSED),
                ("m.ok", STABLE_PASS),
            ],
        )
        shuffled = analyze_runs([run(c, -1) for c in codes])
        self.assertEqual(render_json(report), render_json(shuffled))
        self.assertEqual(render_markdown(report), render_markdown(shuffled))
        first = json.loads(render_json(report))["tests"][0]
        self.assertEqual((first["rank"], first["pass_rate"]), (1, "2/3"))
        self.assertEqual(first["history"], [PASSED, FAILED, PASSED])
        self.assertIn(
            "| 1 | m.flip | flaky | 1/1 | 1 | 2/3 | 0.5 |", render_markdown(report)
        )

    def test_markdown_escapes_test_names(self) -> None:
        report = analyze_runs([suite(case("P", "a|b&#10;&lt;i&gt; @x"))])
        self.assertIn(r"m.a\|b &lt;i&gt; &#64;x", render_markdown(report))


if __name__ == "__main__":
    unittest.main()
