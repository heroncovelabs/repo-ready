import json
import unittest
from fractions import Fraction

from repo_ready.junit_flakiness_d26o7b_107 import (
    FLAKY,
    NEWLY_REGRESSED,
    STABLE_FAIL,
    STABLE_PASS,
    aggregate_runs,
    parse_junit_run,
    to_json,
    to_markdown,
)


def _run(**cases: str) -> str:
    """Build a run; each value is 'pass', 'fail', 'skip' or 'pass:<time>'."""
    body = []
    for name, spec in cases.items():
        kind, _, time = spec.partition(":")
        attr = f' time="{time}"' if time else ""
        if kind == "fail":
            inner = '<failure message="boom">secret-token</failure>'
            body.append(f'<testcase classname="m" name="{name}"{attr}>{inner}</testcase>')
        elif kind == "skip":
            body.append(f'<testcase classname="m" name="{name}"{attr}><skipped/></testcase>')
        else:
            body.append(f'<testcase classname="m" name="{name}"{attr}/>')
    return (
        '<?xml version="1.0"?><testsuites><testsuite name="s">'
        + "".join(body)
        + "</testsuite></testsuites>"
    )


def _by_name(results):
    return {t.identifier: t for t in results}


class ParseRunTests(unittest.TestCase):
    def test_outcomes_and_durations(self) -> None:
        cases = parse_junit_run(_run(a="pass:0.5", b="fail:1.25", c="skip"))
        self.assertEqual(
            [(c.identifier, c.status, c.duration) for c in cases],
            [("m.a", "passed", 0.5), ("m.b", "failed", 1.25), ("m.c", "skipped", 0.0)],
        )

    def test_empty_suite_yields_no_cases(self) -> None:
        self.assertEqual(parse_junit_run("<testsuites/>"), ())
        self.assertEqual(parse_junit_run('<testsuites><testsuite name="x"/></testsuites>'), ())
        self.assertEqual(parse_junit_run("   \n"), ())

    def test_empty_suite_in_run_sequence_is_ignored(self) -> None:
        results = aggregate_runs(["<testsuites/>", _run(a="pass"), "<testsuites/>"])
        self.assertEqual([t.identifier for t in results], ["m.a"])
        self.assertEqual(results[0].executed, 1)

    def test_doctype_is_rejected(self) -> None:
        payload = '<!DOCTYPE testsuites [<!ENTITY x "y">]><testsuites/>'
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_entity_declaration_rejected_even_after_prolog(self) -> None:
        payload = (
            '<?xml version="1.0"?>\n<!-- c -->\n'
            '<!doctype testsuites [<!ENTITY lol "lol">]>\n<testsuites/>'
        )
        with self.assertRaises(ValueError):
            parse_junit_run(payload)

    def test_billion_laughs_style_payload_rejected(self) -> None:
        payload = (
            '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
            "<testsuites><testcase name=\"&lol2;\"/></testsuites>"
        )
        with self.assertRaises(ValueError) as ctx:
            aggregate_runs([_run(a="pass"), payload])
        self.assertNotIn("lol", str(ctx.exception))

    def test_entity_reference_without_declaration_is_not_expanded(self) -> None:
        with self.assertRaises(ValueError):
            parse_junit_run('<testsuites><testcase name="&undefined;"/></testsuites>')

    def test_malformed_xml_rejected_without_echo(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_junit_run("<testsuites><testcase token=hunter2>")
        self.assertNotIn("hunter2", str(ctx.exception))

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_junit_run(b"<testsuites/>")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            aggregate_runs("<testsuites/>")  # type: ignore[arg-type]


class TransitionTests(unittest.TestCase):
    def test_stable_pass(self) -> None:
        t = _by_name(aggregate_runs([_run(a="pass"), _run(a="pass")]))["m.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.pass_rate, Fraction(1))

    def test_stable_fail(self) -> None:
        t = _by_name(aggregate_runs([_run(a="fail"), _run(a="fail")]))["m.a"]
        self.assertEqual(t.classification, STABLE_FAIL)
        self.assertEqual(t.pass_rate, Fraction(0))

    def test_newly_regressed_single_pass_to_fail_transition(self) -> None:
        runs = [_run(a="pass"), _run(a="pass"), _run(a="fail")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_pass_fail_pass_is_flaky_not_regressed(self) -> None:
        runs = [_run(a="pass"), _run(a="fail"), _run(a="pass")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_fail_then_pass_is_flaky_not_regressed(self) -> None:
        runs = [_run(a="fail"), _run(a="pass")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, FLAKY)

    def test_repeated_pass_fail_alternation_is_flaky(self) -> None:
        runs = [_run(a="pass"), _run(a="fail"), _run(a="pass"), _run(a="fail")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, Fraction(3, 3))

    def test_pass_run_of_failures_then_recovery_is_flaky(self) -> None:
        runs = [_run(a="pass"), _run(a="fail"), _run(a="fail"), _run(a="pass")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, FLAKY)
        self.assertEqual(t.flakiness, Fraction(2, 3))


class SkippedAndPresenceTests(unittest.TestCase):
    def test_skipped_outcomes_excluded_from_pass_rate(self) -> None:
        runs = [_run(a="pass"), _run(a="skip"), _run(a="fail"), _run(a="skip")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.executed, 2)
        self.assertEqual(t.skipped, 2)
        self.assertEqual(t.pass_rate, Fraction(1, 2))
        self.assertEqual(t.pass_rate_text, "1/2")
        self.assertEqual(t.classification, NEWLY_REGRESSED)

    def test_skip_between_passes_does_not_create_transition(self) -> None:
        runs = [_run(a="pass"), _run(a="skip"), _run(a="pass")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.classification, STABLE_PASS)
        self.assertEqual(t.flakiness, Fraction(0))

    def test_skipped_only_test_is_not_classified(self) -> None:
        results = aggregate_runs([_run(a="skip"), _run(a="skip")])
        self.assertEqual(results, ())

    def test_absent_test_does_not_count_as_failure(self) -> None:
        runs = [_run(a="pass", b="fail"), _run(a="pass")]
        by = _by_name(aggregate_runs(runs))
        self.assertEqual(by["m.a"].executed, 2)
        self.assertEqual(by["m.b"].executed, 1)
        self.assertEqual(by["m.b"].classification, STABLE_FAIL)

    def test_duplicate_identifier_in_one_run_merges_failure_wins(self) -> None:
        run = _run(a="pass") .replace("</testsuite>", '<testcase classname="m" name="a"><error/></testcase></testsuite>')
        t = _by_name(aggregate_runs([run]))["m.a"]
        self.assertEqual((t.executed, t.failed, t.passed), (1, 1, 0))


class MetricTests(unittest.TestCase):
    def test_exact_pass_rate_is_fraction_not_rounded(self) -> None:
        runs = [_run(a="pass"), _run(a="pass"), _run(a="fail")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.pass_rate, Fraction(2, 3))
        self.assertEqual(t.pass_rate_text, "2/3")

    def test_duration_p95_nearest_rank(self) -> None:
        times = [f"pass:{i}" for i in range(1, 21)]  # 1..20 seconds
        runs = [_run(a=spec) for spec in times]
        t = _by_name(aggregate_runs(runs))["m.a"]
        # ceil(0.95 * 20) = 19th value of 1..20
        self.assertEqual(t.duration_p95, 19.0)

    def test_duration_p95_small_sample(self) -> None:
        runs = [_run(a="pass:0.2"), _run(a="pass:0.9"), _run(a="pass:0.4")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.duration_p95, 0.9)

    def test_duration_p95_ignores_skipped_runs(self) -> None:
        runs = [_run(a="pass:1.0"), _run(a="skip:99"), _run(a="pass:2.0")]
        t = _by_name(aggregate_runs(runs))["m.a"]
        self.assertEqual(t.duration_p95, 2.0)

    def test_missing_or_bad_time_is_zero(self) -> None:
        xml = '<testsuites><testcase classname="m" name="a" time="oops"/></testsuites>'
        t = _by_name(aggregate_runs([xml]))["m.a"]
        self.assertEqual(t.duration_p95, 0.0)


class RankingAndOutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.runs = [
            _run(stable="pass", flip="pass", broke="pass", bad="fail", alt="pass"),
            _run(stable="pass", flip="fail", broke="fail", bad="fail", alt="fail"),
            _run(stable="pass", flip="pass", broke="fail", bad="fail", alt="pass"),
        ]
        self.results = aggregate_runs(self.runs)

    def test_ranked_by_flakiness_then_failures_then_name(self) -> None:
        order = [t.identifier for t in self.results]
        # alt: 2 transitions/2 -> 1; flip: 2/2 -> 1; broke: 1/2; bad: 0 flips
        self.assertEqual(order[:2], ["m.alt", "m.flip"])
        self.assertEqual(order[2], "m.broke")
        self.assertEqual(order[3:], ["m.bad", "m.stable"])

    def test_json_is_sorted_and_deterministic(self) -> None:
        first = to_json(self.results, len(self.runs))
        second = to_json(aggregate_runs(self.runs), len(self.runs))
        self.assertEqual(first, second)
        data = json.loads(first)
        self.assertEqual(list(data), sorted(data))
        self.assertEqual(data["runs"], 3)
        self.assertEqual(data["summary"]["flaky"], 2)
        self.assertEqual(data["summary"]["newly_regressed"], 1)
        self.assertEqual(data["summary"]["stable_fail"], 1)
        self.assertEqual(data["summary"]["stable_pass"], 1)
        broke = next(t for t in data["tests"] if t["identifier"] == "m.broke")
        self.assertEqual(broke["pass_rate"], "1/3")
        self.assertEqual(broke["classification"], NEWLY_REGRESSED)

    def test_json_excludes_secret_failure_text(self) -> None:
        self.assertNotIn("secret-token", to_json(self.results, 3))
        self.assertNotIn("secret-token", to_markdown(self.results, 3))

    def test_markdown_table_ranked_and_deterministic(self) -> None:
        md = to_markdown(self.results, 3)
        self.assertEqual(md, to_markdown(aggregate_runs(self.runs), 3))
        rows = [line for line in md.splitlines() if line.startswith("| ") and "m." in line]
        self.assertEqual(len(rows), 5)
        self.assertIn("| 1 | m.alt |", rows[0])
        self.assertIn("| 2 | m.flip |", rows[1])
        self.assertIn("| 3 | m.broke | newly_regressed | 1/3 |", rows[2])

    def test_markdown_escapes_pipes_in_identifier(self) -> None:
        xml = '<testsuites><testcase classname="a|b" name="c"/></testsuites>'
        md = to_markdown(aggregate_runs([xml]), 1)
        self.assertIn("a\\|b.c", md)

    def test_empty_history_renders(self) -> None:
        data = json.loads(to_json((), 0))
        self.assertEqual(data["tests"], [])
        self.assertEqual(data["summary"]["flaky"], 0)
        self.assertIn("Runs analysed: 0", to_markdown((), 0))


if __name__ == "__main__":
    unittest.main()
