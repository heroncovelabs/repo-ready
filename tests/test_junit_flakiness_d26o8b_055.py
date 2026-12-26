import json
import unittest

from repo_ready.junit_flakiness_d26o8b_055 import (
    CLASSIFICATIONS,
    FlakinessRecord,
    CaseResult,
    analyze_runs,
    build_report,
    parse_junit_run,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def case(name, status="pass", time="0.1", classname="pkg"):
    attrs = f'classname="{classname}" name="{name}" time="{time}"'
    inner = {
        "pass": "",
        "fail": '<failure message="x">secret=hunter2</failure>',
        "error": '<error type="E">boom</error>',
        "skip": "<skipped/>",
    }[status]
    if not inner:
        return f"<testcase {attrs}/>"
    return f"<testcase {attrs}>{inner}</testcase>"


def doc(*cases):
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(cases)
        + "</testsuite></testsuites>"
    )


def run_of(**statuses):
    """One run where each keyword is a test name with a status."""
    return doc(*(case(name, status) for name, status in statuses.items()))


def by_name(records):
    return {record.identifier: record for record in records}


class TestParseJunitRun(unittest.TestCase):
    def test_statuses_and_durations(self):
        xml = doc(
            case("ok", "pass", "0.25"),
            case("bad", "fail", "1.5"),
            case("err", "error", "2"),
            case("skip", "skip", "0"),
        )
        results = parse_junit_run(xml)
        self.assertEqual(
            results,
            (
                CaseResult("pkg.ok", "passed", 0.25),
                CaseResult("pkg.bad", "failed", 1.5),
                CaseResult("pkg.err", "failed", 2.0),
                CaseResult("pkg.skip", "skipped", 0.0),
            ),
        )

    def test_namespaces_and_nested_suites_are_counted(self):
        xml = (
            '<ns:testsuites xmlns:ns="urn:x"><ns:testsuite>'
            '<ns:testcase classname="a" name="b" time="1"/>'
            "<testsuite><testcase name=\"c\"/></testsuite>"
            "</ns:testsuite></ns:testsuites>"
        )
        self.assertEqual(
            [r.identifier for r in parse_junit_run(xml)], ["a.b", "c"]
        )

    def test_unnamed_case_and_missing_or_bad_time(self):
        xml = doc(
            '<testcase classname="" name=""/>',
            '<testcase name="no_time"/>',
            case("neg", time="-1"),
            case("nan", time="nan"),
            case("inf", time="inf"),
            case("text", time="soon"),
        )
        results = parse_junit_run(xml)
        self.assertEqual(results[0].identifier, "<unnamed>")
        self.assertIsNone(results[1].duration)
        for result in results[2:]:
            self.assertIsNone(result.duration, result.identifier)

    def test_empty_inputs_yield_no_cases(self):
        self.assertEqual(parse_junit_run(""), ())
        self.assertEqual(parse_junit_run("  \n\t"), ())
        self.assertEqual(parse_junit_run(BOM + "   "), ())
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run(doc()), ())

    def test_bom_is_stripped(self):
        self.assertEqual(len(parse_junit_run(BOM + doc(case("a")))), 1)

    def test_rejects_doctype_fail_closed(self):
        payloads = [
            '<!DOCTYPE testsuites><testsuites/>',
            '<?xml version="1.0"?>\n<!DOCTYPE testsuites SYSTEM "x.dtd">'
            "<testsuites/>",
            '<?xml version="1.0"?><!-- c --><!DOCTYPE t><t/>',
            "<testsuites><!DOCTYPE t><testcase name='a'/></testsuites>",
            "<!doctype testsuites><testsuites/>",
        ]
        for payload in payloads:
            with self.subTest(payload=payload[:40]):
                with self.assertRaises(ValueError) as ctx:
                    parse_junit_run(payload)
                self.assertNotIn("testsuites", str(ctx.exception))

    def test_rejects_entity_declarations(self):
        payload = (
            '<!DOCTYPE testsuites [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<testsuites>&xxe;</testsuites>"
        )
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(payload)
        with self.assertRaisesRegex(ValueError, "DOCTYPE or ENTITY"):
            parse_junit_run(
                '<testsuites><!ENTITY e "v"><testcase name="&e;"/></testsuites>'
            )

    def test_undeclared_entity_reference_is_malformed(self):
        xml = '<testsuites><testcase name="&nope;"/></testsuites>'
        with self.assertRaisesRegex(ValueError, "malformed JUnit XML"):
            parse_junit_run(xml)

    def test_malformed_xml_message_has_no_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'></testsuites>")
        self.assertRegex(str(ctx.exception), r"line \d+, column \d+")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_raises_type_error(self):
        for value in (None, b"<testsuites/>", 3):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    parse_junit_run(value)


class TestAnalyzeRuns(unittest.TestCase):
    def test_multi_run_transitions(self):
        runs = [
            run_of(stable="pass", always_bad="fail", flip="pass", reg="pass", fixed="fail"),
            run_of(stable="pass", always_bad="fail", flip="fail", reg="pass", fixed="pass"),
            run_of(stable="pass", always_bad="fail", flip="pass", reg="fail", fixed="pass"),
            run_of(stable="pass", always_bad="fail", flip="fail", reg="fail", fixed="pass"),
        ]
        records = by_name(analyze_runs(runs))
        self.assertEqual(records["pkg.stable"].classification, "stable_pass")
        self.assertEqual(records["pkg.always_bad"].classification, "stable_fail")
        self.assertEqual(records["pkg.flip"].classification, "flaky")
        self.assertEqual(records["pkg.reg"].classification, "newly_regressed")
        self.assertEqual(records["pkg.fixed"].classification, "flaky")
        self.assertEqual(records["pkg.reg"].pass_rate, 0.5)
        self.assertEqual(records["pkg.flip"].flip_rate, 1.0)
        self.assertEqual(records["pkg.stable"].flip_rate, 0.0)

    def test_fail_then_pass_is_flaky_not_regression(self):
        records = by_name(analyze_runs([run_of(t="fail"), run_of(t="pass")]))
        self.assertEqual(records["pkg.t"].classification, "flaky")

    def test_regression_persisting_over_several_runs(self):
        runs = [run_of(t="pass"), run_of(t="pass"), run_of(t="fail"), run_of(t="fail")]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.classification, "newly_regressed")
        self.assertEqual(record.pass_rate, 0.5)
        self.assertAlmostEqual(record.flip_rate, 1 / 3)

    def test_exact_pass_rate(self):
        runs = [run_of(t="pass"), run_of(t="pass"), run_of(t="fail")]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.pass_rate, 2 / 3)
        self.assertEqual((record.runs, record.executed, record.passed, record.failed), (3, 3, 2, 1))

    def test_skipped_runs_are_ignored_for_classification(self):
        runs = [run_of(t="pass"), run_of(t="skip"), run_of(t="pass")]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.classification, "stable_pass")
        self.assertEqual(record.runs, 3)
        self.assertEqual(record.executed, 2)
        self.assertEqual(record.skipped, 1)
        self.assertEqual(record.pass_rate, 1.0)

    def test_skip_between_pass_and_fail_still_regresses(self):
        runs = [run_of(t="pass"), run_of(t="skip"), run_of(t="fail")]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.classification, "newly_regressed")
        self.assertEqual(record.pass_rate, 0.5)

    def test_only_skipped_test(self):
        record = by_name(analyze_runs([run_of(t="skip"), run_of(t="skip")]))["pkg.t"]
        self.assertEqual(record.classification, "stable_pass")
        self.assertIsNone(record.pass_rate)
        self.assertEqual(record.executed, 0)
        self.assertEqual(record.skipped, 2)
        self.assertIsNone(record.duration_p95)

    def test_test_absent_from_some_runs(self):
        runs = [run_of(a="pass"), run_of(b="fail"), run_of(a="fail")]
        records = by_name(analyze_runs(runs))
        self.assertEqual(records["pkg.a"].runs, 2)
        self.assertEqual(records["pkg.a"].classification, "newly_regressed")
        self.assertEqual(records["pkg.b"].runs, 1)
        self.assertEqual(records["pkg.b"].classification, "stable_fail")

    def test_duplicate_case_in_one_run_fails_if_any_copy_failed(self):
        duplicated = doc(case("t", "fail"), case("t", "pass"))
        record = by_name(analyze_runs([duplicated]))["pkg.t"]
        self.assertEqual(record.classification, "stable_fail")
        self.assertEqual(record.passed, 0)
        self.assertEqual(record.failed, 1)

    def test_duplicate_pass_and_skip_counts_as_pass(self):
        mixed = doc(case("t", "pass"), case("t", "skip"))
        record = by_name(analyze_runs([mixed]))["pkg.t"]
        self.assertEqual(record.classification, "stable_pass")
        self.assertEqual(record.executed, 1)
        self.assertEqual(record.skipped, 0)

    def test_duration_p95_nearest_rank(self):
        runs = [doc(case("t", time=str(i))) for i in range(1, 21)]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.duration_p95, 19.0)

    def test_duration_p95_small_and_skipped_samples(self):
        runs = [
            doc(case("t", time="2.5")),
            doc(case("t", "skip", time="99")),
            doc(case("t", "fail", time="0.5")),
        ]
        record = by_name(analyze_runs(runs))["pkg.t"]
        self.assertEqual(record.duration_p95, 2.5)

    def test_duration_p95_none_without_valid_times(self):
        record = by_name(analyze_runs([doc(case("t", time="x"))]))["pkg.t"]
        self.assertIsNone(record.duration_p95)

    def test_empty_suites_and_no_runs(self):
        self.assertEqual(analyze_runs([]), [])
        self.assertEqual(analyze_runs([doc(), "", "<testsuites/>"]), [])

    def test_ranking_by_flakiness_then_failures_then_name(self):
        runs = [
            run_of(a_flaky="pass", b_flaky="fail", z_bad="fail", m_bad="fail", c_ok="pass"),
            run_of(a_flaky="fail", b_flaky="pass", z_bad="fail", m_bad="fail", c_ok="pass"),
            run_of(a_flaky="pass", b_flaky="pass", z_bad="fail", m_bad="fail", c_ok="pass"),
        ]
        order = [r.identifier for r in analyze_runs(runs)]
        self.assertEqual(
            order,
            ["pkg.a_flaky", "pkg.b_flaky", "pkg.m_bad", "pkg.z_bad", "pkg.c_ok"],
        )

    def test_rejects_string_and_bad_entries(self):
        with self.assertRaises(TypeError):
            analyze_runs("<testsuites/>")
        with self.assertRaises(TypeError):
            analyze_runs([None])
        with self.assertRaises(ValueError):
            analyze_runs(['<!DOCTYPE t><testsuites/>'])


class TestReports(unittest.TestCase):
    def runs(self):
        return [
            run_of(flip="pass", bad="fail", reg="pass"),
            run_of(flip="fail", bad="fail", reg="fail"),
            run_of(flip="pass", bad="fail", reg="fail"),
        ]

    def test_build_report_shape_and_summary(self):
        report = build_report(self.runs())
        self.assertEqual(report["runs"], 3)
        self.assertEqual(set(report["summary"]), set(CLASSIFICATIONS))
        self.assertEqual(report["summary"]["flaky"], 1)
        self.assertEqual(report["summary"]["stable_fail"], 1)
        self.assertEqual(report["summary"]["newly_regressed"], 1)
        self.assertEqual(sum(report["summary"].values()), 3)
        self.assertEqual(report["summary"]["stable_pass"], 0)
        self.assertEqual(report["tests"][0]["identifier"], "pkg.flip")

    def test_json_is_deterministic_and_sorted(self):
        first = to_json(build_report(self.runs()))
        second = to_json(build_report(self.runs()))
        self.assertEqual(first, second)
        self.assertTrue(first.endswith("\n"))
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(list(data["tests"][0]), sorted(data["tests"][0]))

    def test_markdown_table_ranked(self):
        text = to_markdown(build_report(self.runs()))
        rows = [line for line in text.splitlines() if line.startswith("| ") and line[2].isdigit()]
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0], "| 1 | pkg.flip | flaky | 3 | 3 | 0.6667 | 1 | 1.0000 | 0.1000 |")
        self.assertIn("| 2 | pkg.reg | newly_regressed |", rows[1])
        self.assertIn("| 3 | pkg.bad | stable_fail |", rows[2])
        self.assertIn("| Rank | Test |", text)

    def test_markdown_escapes_pipes_and_empty_report(self):
        report = {"runs": 0, "summary": {}, "tests": []}
        self.assertIn("Runs analysed: 0", to_markdown(report))
        report = {
            "runs": 1,
            "summary": {},
            "tests": [
                {
                    "identifier": "a|b",
                    "classification": "stable_pass",
                    "runs": 1,
                    "executed": 1,
                    "pass_rate": 1.0,
                    "failed": 0,
                    "flip_rate": 0.0,
                    "duration_p95": 0.5,
                }
            ],
        }
        self.assertIn("| 1 | a\\|b | stable_pass | 1 | 1 | 1.0000 | 0 | 0.0000 | 0.5000 |", to_markdown(report))


class TestDataclasses(unittest.TestCase):
    def test_record_is_frozen(self):
        record = FlakinessRecord("x", "flaky", 1, 1, 1, 0, 0, 1.0, 0.0, None)
        with self.assertRaises(Exception):
            record.failed = 3  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
