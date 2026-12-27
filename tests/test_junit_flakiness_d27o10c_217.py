import json
import unittest

from repo_ready.junit_flakiness_d27o10c_217 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_runs,
    parse_junit_outcomes,
    to_json,
    to_markdown,
)

DOCTYPE_MESSAGE = "DOCTYPE"


def _suite(*cases: str) -> str:
    body = "\n".join(cases)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<testsuites><testsuite>{body}</testsuite></testsuites>'


def _ok(name: str, time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="pkg.mod" name="{name}"{attr}/>'


def _fail(name: str, time: str | None = None) -> str:
    attr = f' time="{time}"' if time is not None else ""
    return f'<testcase classname="pkg.mod" name="{name}"{attr}><failure message="x">boom</failure></testcase>'


def _skip(name: str) -> str:
    return f'<testcase classname="pkg.mod" name="{name}"><skipped/></testcase>'


def _run(**statuses: str) -> str:
    """Build one run: keyword = test name, value = 'P', 'F' or 'S'."""
    cases = []
    for name, status in statuses.items():
        cases.append({"P": _ok, "F": _fail, "S": _skip}[status](name))
    return _suite(*cases)


def _by_name(report, name):
    matches = [t for t in report.tests if t.identifier == f"pkg.mod.{name}"]
    assert len(matches) == 1, matches
    return matches[0]


class TestXmlParsing(unittest.TestCase):
    """C1: stdlib ElementTree parsing with fail-closed DOCTYPE/ENTITY rejection."""

    def test_parses_testcase_outcomes_and_durations(self):
        outcomes = parse_junit_outcomes(
            _suite(_ok("a", "0.5"), _fail("b", "1.25"), _skip("c"))
        )
        self.assertEqual(
            [(o.identifier, o.status, o.duration) for o in outcomes],
            [
                ("pkg.mod.a", "passed", 0.5),
                ("pkg.mod.b", "failed", 1.25),
                ("pkg.mod.c", "skipped", None),
            ],
        )

    def test_rejects_doctype_with_entity_declaration_bytes(self):
        payload = (
            b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY e "x">]>'
            b"<r><testcase name=\"t\">&e;</testcase></r>"
        )
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(payload)

    def test_rejects_doctype_without_xml_declaration(self):
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes('<!DOCTYPE r><r><testcase name="t"/></r>')

    def test_rejects_doctype_after_comment(self):
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes("<!-- hi --><!DOCTYPE r><r/>")

    def test_rejects_utf16_doctype_with_byte_order_mark(self):
        doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(doc.encode("utf-16"))

    def test_rejects_utf16_le_doctype_without_byte_order_mark(self):
        doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(doc.encode("utf-16-le"))

    def test_rejects_utf16_be_doctype_without_byte_order_mark(self):
        doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(doc.encode("utf-16-be"))

    def test_rejects_utf16_doctype_without_declaration_or_bom(self):
        doc = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(doc.encode("utf-16-le"))

    def test_rejects_doctype_in_text_input(self):
        doc = '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(doc)

    def test_rejects_utf16_doctype_in_text_input(self):
        doc = '<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaises(ValueError):
            parse_junit_outcomes(doc)

    def test_rejects_billion_laughs_style_payload(self):
        payload = (
            '<!DOCTYPE lolz [<!ENTITY lol "lol">'
            '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">]>'
            "<lolz>&lol2;</lolz>"
        )
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            parse_junit_outcomes(payload)

    def test_malformed_xml_is_rejected_without_echoing_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_outcomes("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_attribute_is_rejected(self):
        for bad in ("abc", "-1", "nan", "inf"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_outcomes(_suite(_ok("a", bad)))

    def test_non_string_input_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_junit_outcomes(None)  # type: ignore[arg-type]

    def test_empty_and_whitespace_documents_have_no_outcomes(self):
        self.assertEqual(parse_junit_outcomes(""), ())
        self.assertEqual(parse_junit_outcomes(b"  \n"), ())
        self.assertEqual(parse_junit_outcomes("\N{ZERO WIDTH NO-BREAK SPACE}"), ())


class TestMultiRunClassification(unittest.TestCase):
    """C2: transitions across ordered runs, exact rates and p95 durations."""

    def test_always_passing_is_stable_pass(self):
        report = analyze_runs([_run(a="P"), _run(a="P"), _run(a="P")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.failed), (3, 3, 0))
        self.assertEqual(test.pass_rate, 1.0)

    def test_always_failing_is_stable_fail(self):
        report = analyze_runs([_run(a="F"), _run(a="F")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.pass_rate, 0.0)
        self.assertEqual(test.flips, 0)

    def test_passes_then_persistent_failure_is_newly_regressed(self):
        report = analyze_runs([_run(a="P"), _run(a="P"), _run(a="F"), _run(a="F")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.flips, 1)

    def test_single_failure_after_passes_is_newly_regressed(self):
        report = analyze_runs([_run(a="P"), _run(a="F")])
        self.assertEqual(_by_name(report, "a").classification, NEWLY_REGRESSED)

    def test_pass_fail_pass_is_flaky(self):
        report = analyze_runs([_run(a="P"), _run(a="F"), _run(a="P")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 2)
        self.assertEqual(test.flakiness, 1.0)

    def test_fail_then_recovery_is_flaky(self):
        report = analyze_runs([_run(a="F"), _run(a="P")])
        self.assertEqual(_by_name(report, "a").classification, FLAKY)

    def test_pass_fail_fail_pass_is_flaky_not_regression(self):
        report = analyze_runs([_run(a="P"), _run(a="F"), _run(a="F"), _run(a="P")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.flips, 2)
        self.assertAlmostEqual(test.flakiness, 2 / 3)

    def test_exact_pass_rate_is_fraction_of_executed_runs(self):
        report = analyze_runs([_run(a="P"), _run(a="F"), _run(a="F")])
        test = _by_name(report, "a")
        self.assertEqual(test.pass_rate, 1 / 3)
        self.assertEqual(test.passed / test.executed, test.pass_rate)

    def test_duration_p95_uses_nearest_rank(self):
        runs = [_suite(_ok("a", str(i))) for i in range(1, 21)]
        report = analyze_runs(runs)
        self.assertEqual(_by_name(report, "a").duration_p95, 19.0)

    def test_duration_p95_is_none_without_durations(self):
        report = analyze_runs([_run(a="P"), _run(a="P")])
        self.assertIsNone(_by_name(report, "a").duration_p95)

    def test_duplicate_identifier_in_one_run_counts_worst_status(self):
        run = _suite(_ok("a"), _fail("a"))
        report = analyze_runs([run, _run(a="P")])
        test = _by_name(report, "a")
        self.assertEqual((test.passed, test.failed), (1, 1))
        self.assertEqual(test.classification, FLAKY)

    def test_absent_runs_are_not_counted_as_executed(self):
        report = analyze_runs([_run(a="P"), _run(b="P"), _run(a="F")])
        test = _by_name(report, "a")
        self.assertEqual((test.runs, test.executed, test.skipped), (3, 2, 0))
        self.assertEqual(test.classification, NEWLY_REGRESSED)

    def test_report_counts_runs_and_ranks_by_flakiness(self):
        report = analyze_runs(
            [
                _run(steady="P", flip="P", regress="P"),
                _run(steady="P", flip="F", regress="F"),
                _run(steady="P", flip="P", regress="F"),
            ]
        )
        self.assertEqual(report.runs, 3)
        self.assertEqual(
            [t.identifier for t in report.tests],
            ["pkg.mod.flip", "pkg.mod.regress", "pkg.mod.steady"],
        )
        self.assertEqual(
            report.counts(),
            {STABLE_PASS: 1, STABLE_FAIL: 0, FLAKY: 1, NEWLY_REGRESSED: 1},
        )


class TestSkippedAndEmpty(unittest.TestCase):
    """C4: skipped tests and empty suites."""

    def test_skipped_run_is_excluded_from_rate_and_classification(self):
        report = analyze_runs([_run(a="P"), _run(a="S"), _run(a="P")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.skipped), (2, 2, 1))
        self.assertEqual(test.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_does_not_hide_regression(self):
        report = analyze_runs([_run(a="P"), _run(a="S"), _run(a="F")])
        self.assertEqual(_by_name(report, "a").classification, NEWLY_REGRESSED)

    def test_skip_does_not_create_a_transition(self):
        report = analyze_runs([_run(a="F"), _run(a="S"), _run(a="F")])
        test = _by_name(report, "a")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flips, 0)

    def test_skipped_duration_is_not_used_for_p95(self):
        report = analyze_runs(
            [_suite(_ok("a", "1.0")), _suite(_skip("a")), _suite(_ok("a", "3.0"))]
        )
        self.assertEqual(_by_name(report, "a").duration_p95, 3.0)

    def test_test_only_skipped_is_not_classified(self):
        report = analyze_runs([_run(a="S"), _run(a="S")])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, 1)

    def test_empty_suites_produce_empty_report(self):
        report = analyze_runs([_suite(), "", b"   "])
        self.assertEqual(report.runs, 3)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.never_executed, 0)
        self.assertEqual(json.loads(to_json(report))["tests"], [])

    def test_no_runs_produces_empty_report(self):
        report = analyze_runs([])
        self.assertEqual((report.runs, report.tests, report.never_executed), (0, (), 0))

    def test_rejects_doctype_in_any_run(self):
        bad = '<!DOCTYPE r [<!ENTITY e "x">]><r/>'
        with self.assertRaisesRegex(ValueError, DOCTYPE_MESSAGE):
            analyze_runs([_run(a="P"), bad])


class TestRendering(unittest.TestCase):
    """C3: deterministic sorted JSON and ranked Markdown."""

    def _report(self):
        return analyze_runs(
            [
                _suite(_ok("steady", "1"), _ok("flip", "2"), _fail("regress", "4")),
                _suite(_fail("steady"), _fail("flip"), _fail("regress")),
                _suite(_ok("steady"), _ok("flip"), _fail("regress")),
            ]
        )

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(self._report())
        second = to_json(self._report())
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["counts"][FLAKY], 2)
        self.assertEqual(
            [t["identifier"] for t in data["tests"]],
            ["pkg.mod.flip", "pkg.mod.steady", "pkg.mod.regress"],
        )
        self.assertEqual(data["tests"][0]["pass_rate"], 2 / 3)
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_json_contains_exact_p95(self):
        data = json.loads(to_json(self._report()))
        by_id = {t["identifier"]: t for t in data["tests"]}
        self.assertEqual(by_id["pkg.mod.flip"]["duration_p95"], 2.0)
        self.assertEqual(by_id["pkg.mod.regress"]["duration_p95"], 4.0)
        self.assertEqual(by_id["pkg.mod.steady"]["duration_p95"], 1.0)

    def test_markdown_table_is_ranked_and_deterministic(self):
        report = self._report()
        text = to_markdown(report)
        self.assertEqual(text, to_markdown(self._report()))
        rows = [line for line in text.splitlines() if line.startswith("| ") and "pkg.mod" in line]
        self.assertEqual(len(rows), 3)
        self.assertIn("| 1 | pkg.mod.flip | flaky |", rows[0])
        self.assertIn("| 2 | pkg.mod.steady | flaky |", rows[1])
        self.assertIn("| 3 | pkg.mod.regress | stable_fail |", rows[2])
        self.assertIn("2/3", rows[0])

    def test_markdown_escapes_pipes_in_identifiers(self):
        report = analyze_runs([_suite('<testcase classname="a|b" name="c"/>')])
        self.assertIn("a\\|b.c", to_markdown(report))


if __name__ == "__main__":
    unittest.main()
