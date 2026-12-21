import json
import unittest

from repo_ready.harness_eval_contract_ambiguity_linter import (
    RULES,
    VAGUE_TERMS,
    AmbiguityReport,
    Criterion,
    lint_contract_criteria,
    render_markdown,
)

GOOD = "`pytest -q tests/test_smoke.py` passes with exit code 0 in the public repo"


def rules_for(report: AmbiguityReport, criterion_id: str) -> list[str]:
    return [f.rule for f in report.for_criterion(criterion_id)]


class TestConcreteCriteria(unittest.TestCase):
    def test_concrete_statement_is_clean(self) -> None:
        report = lint_contract_criteria([GOOD])
        self.assertTrue(report.clean)
        self.assertTrue(report.ok)
        self.assertEqual(report.criteria_checked, 1)

    def test_plain_path_with_known_extension_counts(self) -> None:
        report = lint_contract_criteria(["The private repo README.md contains a Usage heading"])
        self.assertTrue(report.clean)

    def test_bare_well_known_filename_counts(self) -> None:
        report = lint_contract_criteria(["The Makefile contains a test target for the build"])
        self.assertTrue(report.clean)

    def test_backticked_directory_counts(self) -> None:
        report = lint_contract_criteria(["Every module under `src/repo_ready/` exists and imports"])
        self.assertTrue(report.clean)

    def test_comparison_operator_is_verifiable(self) -> None:
        report = lint_contract_criteria(["Coverage of src/app.py is >= 90 percent overall"])
        self.assertTrue(report.clean)


class TestUntestableCriteria(unittest.TestCase):
    def test_missing_condition_and_path(self) -> None:
        report = lint_contract_criteria(["The new module is documented for the team"])
        self.assertEqual(
            rules_for(report, "#1"), ["missing_verifiable_condition", "missing_file_path"]
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.findings[0].severity, "error")
        self.assertEqual(report.findings[1].severity, "warning")

    def test_unquoted_slash_prose_is_not_a_path(self) -> None:
        report = lint_contract_criteria(["Read/write helpers pass for input and/or output"])
        self.assertEqual(rules_for(report, "#1"), ["missing_file_path"])

    def test_url_is_not_a_path(self) -> None:
        report = lint_contract_criteria(["The page `https://example.com/docs` returns 200 status"])
        self.assertEqual(rules_for(report, "#1"), ["missing_file_path"])

    def test_version_number_is_not_a_path(self) -> None:
        report = lint_contract_criteria(["The package version equals 0.4.0 after release"])
        self.assertEqual(rules_for(report, "#1"), ["missing_file_path"])

    def test_require_path_false_skips_path_rule(self) -> None:
        report = lint_contract_criteria(
            ["The package version equals 0.4.0 after release"], require_path=False
        )
        self.assertTrue(report.clean)

    def test_condition_words_inside_code_span_do_not_count(self) -> None:
        report = lint_contract_criteria(["The helper `passes_all()` lives in src/x.py today"])
        self.assertEqual(rules_for(report, "#1"), ["missing_verifiable_condition"])

    def test_empty_statement_reports_only_empty(self) -> None:
        report = lint_contract_criteria(["C1:   ", {"id": "C2", "statement": ""}])
        self.assertEqual(rules_for(report, "C1"), ["empty_statement"])
        self.assertEqual(rules_for(report, "C2"), ["empty_statement"])
        self.assertEqual(report.severity_totals["error"], 2)

    def test_too_short(self) -> None:
        report = lint_contract_criteria(["src/a.py passes"])
        self.assertEqual(rules_for(report, "#1"), ["too_short"])
        self.assertIn("2 word(s)", report.findings[0].message)

    def test_min_words_is_configurable(self) -> None:
        self.assertTrue(lint_contract_criteria(["src/a.py passes"], min_words=2).clean)


class TestVagueWording(unittest.TestCase):
    def test_vague_terms_reported_once_each_in_sorted_order(self) -> None:
        report = lint_contract_criteria(
            ["`pytest -q` passes and src/a.py is robust, clean and properly robust"]
        )
        vague = [f.term for f in report.findings if f.rule == "vague_term"]
        self.assertEqual(vague, ["clean", "properly", "robust"])

    def test_vague_term_matches_whole_words_case_insensitively(self) -> None:
        report = lint_contract_criteria(["src/a.py PROPERLY passes; goodness is not vague"])
        self.assertEqual([f.term for f in report.findings], ["properly"])

    def test_multi_word_terms_span_whitespace(self) -> None:
        report = lint_contract_criteria(["src/a.py passes where\n possible in the private repo"])
        self.assertEqual([f.term for f in report.findings], ["where possible"])

    def test_vague_term_inside_code_span_ignored(self) -> None:
        report = lint_contract_criteria(["`make clean` passes for the Makefile target"])
        self.assertTrue(report.clean)

    def test_weak_modal_is_info_and_keeps_ok(self) -> None:
        report = lint_contract_criteria(["src/a.py should pass the Graded check"])
        self.assertEqual(rules_for(report, "#1"), ["weak_modal"])
        self.assertEqual(report.findings[0].severity, "info")
        self.assertTrue(report.ok)
        self.assertFalse(report.clean)
        self.assertEqual(report.flagged_ids, ())

    def test_extra_vague_terms(self) -> None:
        report = lint_contract_criteria(
            ["src/a.py passes in a  Snappy   Way overall"], extra_vague_terms=["snappy way"]
        )
        self.assertEqual([f.term for f in report.findings], ["snappy way"])

    def test_vague_terms_are_lowercase(self) -> None:
        self.assertEqual(VAGUE_TERMS, tuple(sorted(t.lower() for t in VAGUE_TERMS)))


class TestIdentifiers(unittest.TestCase):
    def test_label_used_as_id_and_stripped(self) -> None:
        report = lint_contract_criteria(["C7: it is nice"])
        self.assertEqual(report.flagged_ids, ("C7",))
        self.assertTrue(all(f.message.startswith("C7: ") for f in report.findings))
        self.assertIn("too_short", rules_for(report, "C7"))

    def test_explicit_id_wins_over_label(self) -> None:
        report = lint_contract_criteria([{"id": "scope", "statement": "C1: tidy"}])
        self.assertEqual(report.flagged_ids, ("scope",))

    def test_positional_ids(self) -> None:
        report = lint_contract_criteria([GOOD, "works"])
        self.assertEqual(report.flagged_ids, ("#2",))

    def test_criterion_objects(self) -> None:
        report = lint_contract_criteria([Criterion(id="A", statement=GOOD)])
        self.assertTrue(report.clean)


class TestContractInput(unittest.TestCase):
    def test_contract_mapping_and_extra_keys(self) -> None:
        contract = {
            "policy_version": "graded-v0-shadow",
            "criteria": [
                {"id": "C1", "must": True, "statement": "C1: " + GOOD},
                {"id": "C2", "must": True, "statement": "C2: Code is clean and good."},
            ],
        }
        report = lint_contract_criteria(contract)
        self.assertEqual(report.criteria_checked, 2)
        self.assertEqual(report.flagged_ids, ("C2",))
        self.assertEqual(
            rules_for(report, "C2"),
            ["missing_verifiable_condition", "missing_file_path", "vague_term", "vague_term"],
        )

    def test_empty_criteria(self) -> None:
        report = lint_contract_criteria([])
        self.assertEqual(report.criteria_checked, 0)
        self.assertTrue(report.clean)

    def test_generator_input(self) -> None:
        report = lint_contract_criteria(s for s in [GOOD])
        self.assertTrue(report.clean)


class TestDeterminism(unittest.TestCase):
    STATEMENTS = ["C1: Things work properly etc.", "C2: " + GOOD, "C3: it may be fast"]

    def test_repeated_runs_identical(self) -> None:
        first = lint_contract_criteria(self.STATEMENTS).to_dict()
        second = lint_contract_criteria(list(self.STATEMENTS)).to_dict()
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_findings_follow_input_then_rule_order(self) -> None:
        report = lint_contract_criteria(self.STATEMENTS)
        keys = [(f.criterion_id, RULES.index(f.rule)) for f in report.findings]
        self.assertEqual(keys, sorted(keys))

    def test_to_dict_shape(self) -> None:
        data = lint_contract_criteria(self.STATEMENTS).to_dict()
        self.assertEqual(list(data["rule_totals"]), list(RULES))
        self.assertEqual(data["total_findings"], len(data["findings"]))
        self.assertEqual(data["flagged_ids"], ["C1", "C3"])
        self.assertFalse(data["ok"])
        json.dumps(data)


class TestInvalidInput(unittest.TestCase):
    def test_non_iterable_criteria(self) -> None:
        for bad in (None, 5, "C1: text", b"bytes"):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    lint_contract_criteria(bad)  # type: ignore[arg-type]

    def test_contract_without_criteria_key(self) -> None:
        with self.assertRaises(ValueError):
            lint_contract_criteria({"statement": "x"})

    def test_bad_item_type(self) -> None:
        with self.assertRaises(TypeError):
            lint_contract_criteria([42])  # type: ignore[list-item]

    def test_mapping_without_statement(self) -> None:
        with self.assertRaises(ValueError):
            lint_contract_criteria([{"id": "C1"}])

    def test_non_string_statement_or_id(self) -> None:
        with self.assertRaises(TypeError):
            lint_contract_criteria([{"statement": None}])
        with self.assertRaises(TypeError):
            lint_contract_criteria([{"id": 1, "statement": GOOD}])

    def test_blank_id(self) -> None:
        with self.assertRaises(ValueError):
            lint_contract_criteria([{"id": "  ", "statement": GOOD}])

    def test_duplicate_ids(self) -> None:
        with self.assertRaises(ValueError):
            lint_contract_criteria(["C1: " + GOOD, {"id": "C1", "statement": GOOD}])

    def test_min_words_validation(self) -> None:
        with self.assertRaises(TypeError):
            lint_contract_criteria([GOOD], min_words=True)
        with self.assertRaises(TypeError):
            lint_contract_criteria([GOOD], min_words=2.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            lint_contract_criteria([GOOD], min_words=0)

    def test_extra_vague_terms_validation(self) -> None:
        with self.assertRaises(TypeError):
            lint_contract_criteria([GOOD], extra_vague_terms="fast")
        with self.assertRaises(TypeError):
            lint_contract_criteria([GOOD], extra_vague_terms=[3])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            lint_contract_criteria([GOOD], extra_vague_terms=["  "])

    def test_render_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            render_markdown({})  # type: ignore[arg-type]


class TestRenderMarkdown(unittest.TestCase):
    def test_clean_report(self) -> None:
        text = render_markdown(lint_contract_criteria([GOOD]))
        self.assertIn("Criteria checked: 1. Findings: 0.", text)
        self.assertIn("No vague or untestable criteria found.", text)
        self.assertTrue(text.rstrip().endswith("The Ormas team"))

    def test_findings_table(self) -> None:
        text = render_markdown(lint_contract_criteria(["C1: the output is nice"]))
        self.assertIn("| C1 | error | missing_verifiable_condition |", text)
        self.assertIn("| C1 | warning | vague_term | vague term 'nice' cannot be checked |", text)
        self.assertTrue(text.rstrip().endswith("The Ormas team"))

    def test_render_is_deterministic(self) -> None:
        report = lint_contract_criteria(TestDeterminism.STATEMENTS)
        self.assertEqual(render_markdown(report), render_markdown(report))


if __name__ == "__main__":
    unittest.main()
