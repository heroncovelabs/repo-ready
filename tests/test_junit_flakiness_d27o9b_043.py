import json
import unittest

from repo_ready.junit_flakiness_d27o9b_043 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    analyze_junit_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

DOCTYPE_ENTITY = (
    '<?xml version="1.0"?>\n'
    '<!DOCTYPE testsuites [<!ENTITY e "expanded">]>\n'
    "<testsuites><testsuite name='s'>"
    "<testcase classname='c' name='t' time='1'>&e;</testcase>"
    "</testsuite></testsuites>"
)


def suite(*cases: str) -> str:
    """Build a JUnit document from ``(name, status, time)`` encoded strings."""
    body = []
    for case in cases:
        name, status, time = case.split(":")
        inner = {
            "pass": "",
            "fail": "<failure message='m'/>",
            "error": "<error message='m'/>",
            "skip": "<skipped/>",
        }[status]
        body.append(
            f"<testcase classname='pkg' name='{name}' time='{time}'>{inner}</testcase>"
        )
    return "<testsuites><testsuite name='s'>" + "".join(body) + "</testsuite></testsuites>"


def run_of(report, identifier):
    return next(test for test in report.tests if test.identifier == identifier)


class TestEntityRejection(unittest.TestCase):
    def test_doctype_with_entity_rejected_utf8_bytes(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(DOCTYPE_ENTITY.encode("utf-8"))

    def test_doctype_without_entity_rejected(self) -> None:
        doc = "<!DOCTYPE testsuites><testsuites/>"
        with self.assertRaises(ValueError):
            parse_junit_run(doc.encode())

    def test_doctype_after_prolog_comment_rejected(self) -> None:
        doc = "<?xml version='1.0'?><!-- c --><!DOCTYPE r><r/>"
        with self.assertRaises(ValueError):
            parse_junit_run(doc.encode())

    def test_doctype_utf16_with_bom_rejected(self) -> None:
        data = DOCTYPE_ENTITY.encode("utf-16")
        self.assertTrue(data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"))
        with self.assertRaises(ValueError):
            parse_junit_run(data)

    def test_doctype_utf16_without_bom_rejected(self) -> None:
        # Without a BOM, a UTF-8 search finds nothing; expat detects UTF-16 itself.
        data = DOCTYPE_ENTITY.encode("utf-16-le")
        self.assertNotIn(b"<!DOCTYPE", data)
        with self.assertRaises(ValueError):
            parse_junit_run(data)

    def test_doctype_utf16_big_endian_without_bom_rejected(self) -> None:
        data = "<!DOCTYPE r><r/>".encode("utf-16-be")
        with self.assertRaises(ValueError):
            parse_junit_run(data)

    def test_doctype_as_text_rejected(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run(DOCTYPE_ENTITY)

    def test_entity_reference_without_declaration_is_rejected(self) -> None:
        doc = "<testsuites><testcase name='t'>&undefined;</testcase></testsuites>"
        with self.assertRaises(ValueError):
            parse_junit_run(doc)

    def test_rejection_message_has_no_document_content(self) -> None:
        secret = "SECRET-TOKEN-123"
        doc = f"<!DOCTYPE r [<!ENTITY e '{secret}'>]><r>&e;</r>"
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(doc.encode())
        self.assertNotIn(secret, str(ctx.exception))

    def test_rejected_doctype_inside_analysis_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            analyze_junit_runs([suite("a:pass:1"), DOCTYPE_ENTITY.encode("utf-16")])

    def test_plain_utf16_document_without_doctype_is_accepted(self) -> None:
        data = suite("a:pass:1").encode("utf-16")
        self.assertEqual([c.identifier for c in parse_junit_run(data)], ["pkg.a"])

    def test_wrong_input_type_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(123)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            analyze_junit_runs("<testsuites/>")  # type: ignore[arg-type]


class TestMultiRunClassification(unittest.TestCase):
    def test_stable_pass(self) -> None:
        runs = [suite("a:pass:1"), suite("a:pass:1"), suite("a:pass:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual((test.executed, test.passed, test.failed), (3, 3, 0))
        self.assertEqual(test.pass_rate, 1.0)
        self.assertEqual(test.flakiness, 0.0)

    def test_stable_fail_counts_error_as_failure(self) -> None:
        runs = [suite("a:fail:1"), suite("a:error:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.failed, 2)
        self.assertEqual(test.pass_rate, 0.0)

    def test_flaky_alternating_outcomes(self) -> None:
        runs = [suite("a:pass:1"), suite("a:fail:1"), suite("a:pass:1"), suite("a:fail:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, FLAKY)
        self.assertEqual(test.transitions, 3)
        self.assertEqual(test.flakiness, 1.0)
        self.assertEqual(test.pass_rate, 0.5)

    def test_newly_regressed_pass_then_persistent_failure(self) -> None:
        runs = [suite("a:pass:1"), suite("a:pass:1"), suite("a:fail:1"), suite("a:fail:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)
        self.assertEqual(test.pass_rate, 0.5)

    def test_recovery_after_failure_is_flaky_not_regressed(self) -> None:
        runs = [suite("a:fail:1"), suite("a:pass:1"), suite("a:pass:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, FLAKY)

    def test_failure_then_flip_back_is_flaky_not_newly_regressed(self) -> None:
        runs = [suite("a:pass:1"), suite("a:fail:1"), suite("a:pass:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.classification, FLAKY)

    def test_single_run_fail_is_stable_fail(self) -> None:
        test = run_of(analyze_junit_runs([suite("a:fail:1")]), "pkg.a")
        self.assertEqual(test.classification, STABLE_FAIL)
        self.assertEqual(test.flakiness, 0.0)

    def test_test_absent_from_some_runs_uses_only_executed_runs(self) -> None:
        runs = [suite("a:pass:1"), suite("b:pass:1"), suite("a:fail:1")]
        report = analyze_junit_runs(runs)
        self.assertEqual(report.run_count, 3)
        self.assertEqual(run_of(report, "pkg.a").executed, 2)
        self.assertEqual(run_of(report, "pkg.a").classification, NEWLY_REGRESSED)
        self.assertEqual(run_of(report, "pkg.b").classification, STABLE_PASS)

    def test_run_order_matters(self) -> None:
        forward = analyze_junit_runs([suite("a:pass:1"), suite("a:fail:1")])
        backward = analyze_junit_runs([suite("a:fail:1"), suite("a:pass:1")])
        self.assertEqual(run_of(forward, "pkg.a").classification, NEWLY_REGRESSED)
        self.assertEqual(run_of(backward, "pkg.a").classification, FLAKY)

    def test_p95_nearest_rank_of_executed_durations(self) -> None:
        runs = [suite(f"a:pass:{t}") for t in range(1, 21)]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        # nearest rank: ceil(0.95 * 20) = 19th value of 1..20
        self.assertEqual(test.p95_duration_s, 19.0)

    def test_p95_ignores_invalid_durations_and_is_none_without_any(self) -> None:
        runs = [suite("a:pass:nan"), suite("a:pass:-1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertIsNone(test.p95_duration_s)

    def test_p95_uses_only_executed_attempts(self) -> None:
        runs = [suite("a:skip:100"), suite("a:pass:2")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.p95_duration_s, 2.0)


class TestSkippedTests(unittest.TestCase):
    def test_skipped_attempts_excluded_from_pass_rate(self) -> None:
        runs = [suite("a:pass:1"), suite("a:skip:1"), suite("a:fail:1"), suite("a:skip:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.skipped, 2)
        self.assertEqual(test.pass_rate, 0.5)

    def test_skips_do_not_create_transitions(self) -> None:
        runs = [suite("a:pass:1"), suite("a:skip:1"), suite("a:pass:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.transitions, 0)
        self.assertEqual(test.classification, STABLE_PASS)

    def test_skipped_only_test_is_not_classified(self) -> None:
        runs = [suite("a:skip:1", "b:pass:1"), suite("a:skip:1")]
        report = analyze_junit_runs(runs)
        self.assertEqual(report.skipped_only, ("pkg.a",))
        self.assertEqual([test.identifier for test in report.tests], ["pkg.b"])

    def test_skipped_only_listed_in_json_and_markdown(self) -> None:
        report = analyze_junit_runs([suite("a:skip:1")])
        self.assertEqual(json.loads(to_json(report))["skipped_only"], ["pkg.a"])
        self.assertIn("pkg.a", to_markdown(report))


class TestEmptySuites(unittest.TestCase):
    def test_empty_testsuites_document_has_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())

    def test_empty_testsuite_counts_as_run_without_tests(self) -> None:
        report = analyze_junit_runs(["<testsuites><testsuite name='x'/></testsuites>"])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only, ())

    def test_blank_document_is_empty_run(self) -> None:
        report = analyze_junit_runs(["", "  \n", b""])
        self.assertEqual(report.run_count, 3)
        self.assertEqual(report.tests, ())

    def test_no_runs_gives_empty_report(self) -> None:
        report = analyze_junit_runs([])
        self.assertEqual(report.run_count, 0)
        self.assertEqual(report.tests, ())
        self.assertIn("_No executed tests._", to_markdown(report))

    def test_empty_run_between_runs_does_not_break_transitions(self) -> None:
        runs = [suite("a:pass:1"), "<testsuites/>", suite("a:fail:1")]
        test = run_of(analyze_junit_runs(runs), "pkg.a")
        self.assertEqual(test.executed, 2)
        self.assertEqual(test.classification, NEWLY_REGRESSED)


class TestRendering(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            suite("steady:pass:1", "flip:pass:2", "broke:pass:1", "bad:fail:1"),
            suite("steady:pass:1", "flip:fail:2", "broke:fail:1", "bad:fail:1"),
            suite("steady:pass:1", "flip:pass:2", "broke:fail:1", "bad:fail:1"),
        ]

    def test_json_is_deterministic_and_sorted(self) -> None:
        first = to_json(analyze_junit_runs(self.runs))
        second = to_json(analyze_junit_runs(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        identifiers = [test["identifier"] for test in payload["tests"]]
        self.assertEqual(identifiers, sorted(identifiers))
        self.assertEqual(list(payload["tests"][0].keys()), sorted(payload["tests"][0].keys()))

    def test_json_contains_exact_rates_and_classifications(self) -> None:
        payload = json.loads(to_json(analyze_junit_runs(self.runs)))
        by_id = {test["identifier"]: test for test in payload["tests"]}
        self.assertEqual(by_id["pkg.flip"]["classification"], FLAKY)
        self.assertEqual(by_id["pkg.flip"]["pass_rate"], 2 / 3)
        self.assertEqual(by_id["pkg.broke"]["classification"], NEWLY_REGRESSED)
        self.assertEqual(by_id["pkg.steady"]["classification"], STABLE_PASS)
        self.assertEqual(by_id["pkg.bad"]["classification"], STABLE_FAIL)

    def test_markdown_ranks_by_flakiness_then_failures(self) -> None:
        lines = [
            line for line in to_markdown(analyze_junit_runs(self.runs)).splitlines()
            if line.startswith("| ") and not line.startswith("| Rank")
            and not line.startswith("| ---")
        ]
        order = [line.split("|")[2].strip() for line in lines]
        # flip: 2 transitions (flakiness 1.0); broke: 1 transition (0.5, 2 fails);
        # bad: 0 transitions, 3 fails; steady: 0 transitions, 0 fails
        self.assertEqual(order, ["pkg.flip", "pkg.broke", "pkg.bad", "pkg.steady"])

    def test_markdown_escapes_pipes_in_identifiers(self) -> None:
        doc = "<testsuites><testcase classname='x|y' name='z'/></testsuites>"
        markdown = to_markdown(analyze_junit_runs([doc]))
        self.assertIn("x\\|y.z", markdown)

    def test_markdown_is_deterministic(self) -> None:
        self.assertEqual(
            to_markdown(analyze_junit_runs(self.runs)),
            to_markdown(analyze_junit_runs(list(self.runs))),
        )


if __name__ == "__main__":
    unittest.main()
