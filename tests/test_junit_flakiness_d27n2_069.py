import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d27n2_069 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)

BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"


def suite(*cases: str) -> str:
    return '<?xml version="1.0" encoding="UTF-8"?>\n<testsuites><testsuite name="s">' + "".join(cases) + "</testsuite></testsuites>"


def ok(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"/>'


def fail(name: str, time: str = "1.0") -> str:
    return f'<testcase classname="pkg" name="{name}" time="{time}"><failure message="x">boom</failure></testcase>'


def skip(name: str) -> str:
    return f'<testcase classname="pkg" name="{name}" time="0"><skipped/></testcase>'


def classify(runs: list[str]) -> dict[str, str]:
    return {t.identifier: t.classification for t in aggregate_runs(runs).tests}


DOCTYPE_DOC = '<!DOCTYPE testsuites [<!ENTITY secret "hunter2">]><testsuites><testsuite name="s"><testcase name="a">&secret;</testcase></testsuite></testsuites>'
PLAIN_DOCTYPE_DOC = '<!DOCTYPE testsuites><testsuites/>'


class TestParsing(unittest.TestCase):
    def test_parses_plain_junit_outcomes_and_durations(self):
        run = parse_junit_run(suite(ok("a", "0.5"), fail("b", "2"), skip("c")))
        self.assertEqual(run["pkg.a"].status, "passed")
        self.assertEqual(run["pkg.a"].duration_s, 0.5)
        self.assertEqual(run["pkg.b"].status, "failed")
        self.assertEqual(run["pkg.c"].status, "skipped")

    def test_rejects_doctype_declaration(self):
        with self.assertRaises(ValueError):
            parse_junit_run(PLAIN_DOCTYPE_DOC)

    def test_rejects_entity_declaration_inside_doctype(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run(DOCTYPE_DOC)
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_rejects_doctype_in_utf8_bytes(self):
        with self.assertRaises(ValueError):
            parse_junit_run(PLAIN_DOCTYPE_DOC.encode("utf-8"))

    def test_rejects_doctype_in_utf16_with_bom(self):
        with self.assertRaises(ValueError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-16"))

    def test_rejects_doctype_in_utf16_without_bom_le(self):
        # Without a BOM a UTF-8 text search cannot see the DOCTYPE; the parser must.
        with self.assertRaises(ValueError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-16-le"))

    def test_rejects_doctype_in_utf16_without_bom_be(self):
        with self.assertRaises(ValueError):
            parse_junit_run(DOCTYPE_DOC.encode("utf-16-be"))

    def test_rejects_doctype_in_text_declaring_utf16(self):
        text = '<?xml version="1.0" encoding="UTF-16"?>' + PLAIN_DOCTYPE_DOC
        with self.assertRaises(ValueError):
            parse_junit_run(text)

    def test_rejects_doctype_in_text_with_bom(self):
        with self.assertRaises(ValueError):
            parse_junit_run(BOM + PLAIN_DOCTYPE_DOC)

    def test_doctype_rejection_fails_whole_aggregation(self):
        with self.assertRaises(ValueError):
            aggregate_runs([suite(ok("a")), DOCTYPE_DOC])

    def test_malformed_xml_is_rejected_without_content(self):
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase name='hunter2'")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_invalid_time_attribute_rejected(self):
        for bad in ("nan", "-1", "inf", "soon"):
            with self.subTest(time=bad), self.assertRaises(ValueError):
                parse_junit_run(suite(ok("a", bad)))

    def test_missing_time_counts_as_zero(self):
        run = parse_junit_run(suite('<testcase classname="pkg" name="a"/>'))
        self.assertEqual(run["pkg.a"].duration_s, 0.0)

    def test_rejects_non_text_input(self):
        with self.assertRaises(TypeError):
            parse_junit_run(None)  # type: ignore[arg-type]


class TestClassification(unittest.TestCase):
    def test_stable_pass(self):
        self.assertEqual(classify([suite(ok("a")), suite(ok("a"))]), {"pkg.a": STABLE_PASS})

    def test_stable_fail(self):
        self.assertEqual(classify([suite(fail("a")), suite(fail("a"))]), {"pkg.a": STABLE_FAIL})

    def test_flaky_alternating(self):
        self.assertEqual(classify([suite(ok("a")), suite(fail("a")), suite(ok("a"))]), {"pkg.a": FLAKY})

    def test_newly_regressed_pass_then_fail(self):
        runs = [suite(ok("a")), suite(ok("a")), suite(fail("a")), suite(fail("a"))]
        self.assertEqual(classify(runs), {"pkg.a": NEWLY_REGRESSED})

    def test_pass_then_fail_then_pass_is_flaky_not_regressed(self):
        runs = [suite(ok("a")), suite(fail("a")), suite(ok("a"))]
        self.assertEqual(classify(runs)["pkg.a"], FLAKY)

    def test_fail_then_pass_is_flaky_not_regressed(self):
        runs = [suite(fail("a")), suite(ok("a"))]
        self.assertEqual(classify(runs)["pkg.a"], FLAKY)

    def test_two_pass_fail_transitions_are_flaky(self):
        runs = [suite(ok("a")), suite(fail("a")), suite(ok("a")), suite(fail("a"))]
        self.assertEqual(classify(runs)["pkg.a"], FLAKY)

    def test_exact_pass_rate_and_transitions(self):
        runs = [suite(ok("a")), suite(fail("a")), suite(ok("a"))]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.pass_rate, Fraction(2, 3))
        self.assertEqual(test.transitions, 2)
        self.assertEqual(test.flake_rate, Fraction(2, 2))
        self.assertEqual((test.executed, test.passed, test.failed), (3, 2, 1))

    def test_p95_nearest_rank_is_exact(self):
        durations = [str(i) for i in range(1, 21)]  # 20 runs: rank ceil(19)=19
        runs = [suite(ok("a", d)) for d in durations]
        self.assertEqual(aggregate_runs(runs).tests[0].p95_s, 19.0)

    def test_p95_single_sample(self):
        self.assertEqual(aggregate_runs([suite(ok("a", "3.5"))]).tests[0].p95_s, 3.5)

    def test_run_count_and_missing_tests_per_run(self):
        runs = [suite(ok("a")), suite(ok("b")), suite(ok("a"))]
        report = aggregate_runs(runs)
        self.assertEqual(report.run_count, 3)
        test = next(t for t in report.tests if t.identifier == "pkg.a")
        self.assertEqual(test.runs, 2)


class TestSkippedAndEmpty(unittest.TestCase):
    def test_skipped_runs_excluded_from_pass_rate(self):
        runs = [suite(ok("a")), suite(skip("a")), suite(ok("a"))]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.classification, STABLE_PASS)
        self.assertEqual(test.pass_rate, Fraction(1))
        self.assertEqual((test.runs, test.executed, test.skipped), (3, 2, 1))

    def test_skip_does_not_break_transition_counting(self):
        runs = [suite(ok("a")), suite(skip("a")), suite(fail("a"))]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.classification, NEWLY_REGRESSED)
        self.assertEqual(test.transitions, 1)

    def test_skipped_only_test_is_listed_not_classified(self):
        report = aggregate_runs([suite(skip("a")), suite(skip("a"))])
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only_tests, ("pkg.a",))

    def test_skipped_only_test_excluded_from_durations(self):
        runs = [suite(skip("a")), suite(ok("a", "2"))]
        test = aggregate_runs(runs).tests[0]
        self.assertEqual(test.p95_s, 2.0)

    def test_empty_suite_yields_no_tests(self):
        report = aggregate_runs([suite()])
        self.assertEqual(report.run_count, 1)
        self.assertEqual(report.tests, ())
        self.assertEqual(report.skipped_only_tests, ())

    def test_empty_document_and_no_runs(self):
        self.assertEqual(aggregate_runs([]).tests, ())
        self.assertEqual(parse_junit_run(""), {})
        self.assertEqual(aggregate_runs([""]).run_count, 1)

    def test_duplicate_identifier_in_one_run_fails_if_any_fails(self):
        run = suite(ok("a"), fail("a"))
        self.assertEqual(classify([run])["pkg.a"], STABLE_FAIL)


class TestOutput(unittest.TestCase):
    def setUp(self):
        self.runs = [
            suite(ok("stable"), fail("broken"), ok("flip"), ok("reg")),
            suite(ok("stable"), fail("broken"), fail("flip"), ok("reg")),
            suite(ok("stable"), fail("broken"), ok("flip"), fail("reg")),
            suite(ok("stable"), fail("broken"), fail("flip"), fail("reg")),
        ]

    def test_ranking_orders_by_flake_rate_then_failures(self):
        report = aggregate_runs(self.runs)
        order = [t.identifier for t in report.tests]
        self.assertEqual(order, ["pkg.flip", "pkg.reg", "pkg.broken", "pkg.stable"])
        self.assertEqual([t.rank for t in report.tests], [1, 2, 3, 4])

    def test_json_is_sorted_and_deterministic(self):
        first = to_json(aggregate_runs(self.runs))
        second = to_json(aggregate_runs(list(self.runs)))
        self.assertEqual(first, second)
        payload = json.loads(first)
        self.assertEqual(list(payload), sorted(payload))
        self.assertEqual(payload["counts"][FLAKY], 1)
        self.assertEqual(payload["counts"][NEWLY_REGRESSED], 1)
        self.assertEqual(payload["tests"][0]["identifier"], "pkg.flip")
        self.assertEqual(payload["tests"][0]["failure_count"], 2)

    def test_markdown_table_ranked_and_escaped(self):
        runs = [suite(ok("a|b")), suite(fail("a|b")), suite(ok("a|b"))]
        md = to_markdown(aggregate_runs(runs))
        self.assertIn("| Rank | Test |", md)
        self.assertIn("| 1 | pkg.a\\|b | flaky | 3 | 2 | 1 | 2/3 | 1/1 | 2 |", md)

    def test_markdown_lists_skipped_only(self):
        md = to_markdown(aggregate_runs([suite(skip("z"))]))
        self.assertIn("- pkg.z", md)

    def test_markdown_is_deterministic(self):
        self.assertEqual(
            to_markdown(aggregate_runs(self.runs)),
            to_markdown(aggregate_runs(list(self.runs))),
        )


if __name__ == "__main__":
    unittest.main()
