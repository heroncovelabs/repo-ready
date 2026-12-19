import unittest

from repo_ready.runbook_completeness_checker import (
    DEFAULT_MIN_WORDS,
    DEFAULT_REQUIRED,
    RunbookSection,
    check_runbook_completeness,
    render_runbook_report,
)

GOOD_RUNBOOK = """\
# Payments API Incident Runbook

## Impact

All checkout requests fail for customers in the EU region and the mobile
checkout flow is unavailable too right now. Revenue is lost while orders
cannot be placed and the support queue grows very quickly every minute.

## Detection

Alert `payments-5xx-rate` fires when the error rate exceeds five percent
and stays elevated for two minutes. PagerDuty pages the on-call engineer
automatically and the status page opens a public incident record.

## Mitigation

1. Scale the payments deployment to six replicas so each node handles less load.
2. Disable the feature flag `checkout_v2` to route traffic away from the broken path.
3. Notify the support team that degraded checkout responses are expected right now.

## Rollback

Run `kubectl rollout undo deployment/payments -n prod` and wait for all pods to
become ready again. Confirm the previous ReplicaSet is serving traffic and that
the canary traffic shift is fully reverted to the old build.

## Escalation

Page the payments platform on-call primary through PagerDuty immediately.
If there is no response after ten minutes, escalate to the engineering manager
and then to the payments director until the incident is acknowledged.

## Verification

Watch the error rate dashboard until five consecutive minutes stay below one
percent and the checkout success graph returns to normal. Place a test order
through the checkout form and confirm confirmation email delivery.
"""


def full_runbook(
    *,
    impact: str = "All checkout requests fail for EU customers right now.",
    detection: str = "Alert payments-5xx-rate fires above five percent error rate.",
    mitigation: str = "Scale the payments deployment up to six replicas now.",
    rollback: str = "Run kubectl rollout undo on the payments deployment now.",
    escalation: str = "Page the payments platform on-call primary via PagerDuty now.",
    verification: str = "Watch the error rate dashboard until it stays below one percent.",
) -> str:
    return (
        "# Runbook\n\n"
        f"## Impact\n\n{impact}\n\n"
        f"## Detection\n\n{detection}\n\n"
        f"## Mitigation\n\n{mitigation}\n\n"
        f"## Rollback\n\n{rollback}\n\n"
        f"## Escalation\n\n{escalation}\n\n"
        f"## Verification\n\n{verification}\n"
    )


class RunbookCompletenessHappyPathTests(unittest.TestCase):
    def test_good_runbook_is_ok(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["thin"], [])
        self.assertEqual(report["complete"], list(DEFAULT_REQUIRED))
        self.assertEqual(report["score"], 100.0)

    def test_sections_are_returned_in_required_order(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        self.assertEqual([s.name for s in report["sections"]], list(DEFAULT_REQUIRED))
        self.assertTrue(all(isinstance(s, RunbookSection) for s in report["sections"]))
        self.assertTrue(all(s.found and s.complete and not s.thin for s in report["sections"]))

    def test_section_heading_and_line_are_reported(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        by_name = {s.name: s for s in report["sections"]}
        self.assertEqual(by_name["impact"].heading, "Impact")
        self.assertEqual(by_name["impact"].line, 3)
        self.assertGreaterEqual(by_name["impact"].words, DEFAULT_MIN_WORDS)
        self.assertGreaterEqual(by_name["impact"].lines, 1)
        self.assertEqual(by_name["verification"].heading, "Verification")

    def test_summary_mentions_score_and_counts(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        self.assertIn(f"{report['score']:.1f}%", report["summary"])
        self.assertIn("6/6", report["summary"])

    def test_section_to_dict_round_trips_fields(self) -> None:
        section = check_runbook_completeness(GOOD_RUNBOOK)["sections"][0]
        data = section.to_dict()
        self.assertEqual(data["name"], "impact")
        self.assertEqual(data["status"], "complete")
        self.assertTrue(data["found"])
        self.assertTrue(data["complete"])
        self.assertFalse(data["thin"])
        self.assertEqual(data["heading"], "Impact")
        self.assertEqual(data["line"], 3)
        self.assertEqual(
            set(data), {"name", "found", "complete", "thin", "heading", "line", "words", "lines", "status"}
        )

    def test_custom_required_order_is_preserved(self) -> None:
        text = "# Doc\n\n## Verification\n\nWatch dashboards until healthy again.\n\n## Impact\n\nCheckout fails for EU customers right now.\n"
        report = check_runbook_completeness(text, required=("verification", "impact"))
        self.assertEqual([s.name for s in report["sections"]], ["verification", "impact"])
        self.assertTrue(report["ok"])

    def test_empty_required_scores_full_marks(self) -> None:
        report = check_runbook_completeness("# Empty\n", required=())
        self.assertTrue(report["ok"])
        self.assertEqual(report["score"], 100.0)
        self.assertEqual(report["sections"], [])
        self.assertIn("0/0", report["summary"])

    def test_min_words_zero_accepts_any_found_section(self) -> None:
        text = "# R\n## Impact\nx\n## Detection\ny\n## Mitigation\nz\n## Rollback\nw\n## Escalation\nv\n## Verification\nu\n"
        report = check_runbook_completeness(text, min_words=0)
        self.assertTrue(all(s.complete for s in report["sections"]), report)
        self.assertTrue(report["ok"])

    def test_min_words_override_changes_verdict(self) -> None:
        text = full_runbook()  # each body has 8-10 words
        strict = check_runbook_completeness(text, min_words=50)
        self.assertFalse(strict["ok"])
        self.assertEqual(strict["thin"], list(DEFAULT_REQUIRED))
        lenient = check_runbook_completeness(text, min_words=3)
        self.assertTrue(lenient["ok"])


class RunbookCompletenessMissingSectionTests(unittest.TestCase):
    def test_empty_document_reports_everything_missing(self) -> None:
        report = check_runbook_completeness("")
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing"], list(DEFAULT_REQUIRED))
        self.assertEqual(report["thin"], [])
        self.assertEqual(report["complete"], [])
        self.assertEqual(report["score"], 0.0)
        for section in report["sections"]:
            self.assertFalse(section.found)
            self.assertFalse(section.complete)
            self.assertFalse(section.thin)
            self.assertIsNone(section.heading)
            self.assertIsNone(section.line)
            self.assertEqual(section.words, 0)
            self.assertEqual(section.lines, 0)
            self.assertEqual(section.status, "missing")

    def test_missing_single_section(self) -> None:
        text = full_runbook().replace("## Rollback\n\nRun kubectl rollout undo on the payments deployment now.\n", "")
        report = check_runbook_completeness(text)
        self.assertFalse(report["ok"])
        self.assertEqual(report["missing"], ["rollback"])
        self.assertEqual(report["complete"], [n for n in DEFAULT_REQUIRED if n != "rollback"])

    def test_missing_section_scores_partial(self) -> None:
        text = full_runbook()
        # Remove every section except impact and detection.
        cut = text.split("## Mitigation")[0]
        report = check_runbook_completeness(cut)
        self.assertEqual(report["missing"], ["mitigation", "rollback", "escalation", "verification"])
        cap = DEFAULT_MIN_WORDS * 4
        expected = round(
            sum(min(s.words, cap) for s in report["sections"] if s.complete)
            / (cap * 6)
            * 100.0,
            1,
        )
        self.assertGreater(report["score"], 0.0)
        self.assertLess(report["score"], 100.0)
        self.assertEqual(report["score"], expected)

    def test_heading_inside_fenced_code_does_not_count(self) -> None:
        text = full_runbook().replace(
            "## Rollback\n\nRun kubectl rollout undo on the payments deployment now.\n",
            "```markdown\n## Rollback\n\nRun kubectl rollout undo on the payments deployment now.\n```\n",
        )
        report = check_runbook_completeness(text)
        self.assertIn("rollback", report["missing"])

    def test_indented_heading_inside_code_block_is_ignored(self) -> None:
        text = "## Impact\n\nCheckout is down for all EU customers today.\n\n    ## Detection\n    Alert fires when errors exceed five percent rate.\n"
        report = check_runbook_completeness(text, required=("impact", "detection"))
        self.assertEqual(report["missing"], ["detection"])

    def test_tilde_fenced_heading_is_ignored(self) -> None:
        text = "~~~\n## Impact\nAll checkout requests fail for EU customers.\n~~~\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["missing"], ["impact"])

    def test_prose_mention_without_heading_is_missing(self) -> None:
        text = "We talk about rollback and escalation a lot in this document, but never as headings.\n"
        report = check_runbook_completeness(text)
        self.assertEqual(report["missing"], list(DEFAULT_REQUIRED))


class RunbookCompletenessThinSectionTests(unittest.TestCase):
    def test_thin_section_is_reported(self) -> None:
        text = full_runbook(rollback="TBD")
        report = check_runbook_completeness(text)
        self.assertFalse(report["ok"])
        self.assertEqual(report["thin"], ["rollback"])
        self.assertEqual(report["missing"], [])
        by_name = {s.name: s for s in report["sections"]}
        rollback = by_name["rollback"]
        self.assertTrue(rollback.found)
        self.assertTrue(rollback.thin)
        self.assertFalse(rollback.complete)
        self.assertEqual(rollback.status, "thin")
        self.assertEqual(rollback.words, 1)
        self.assertEqual(rollback.heading, "Rollback")

    def test_empty_section_body_is_thin(self) -> None:
        text = full_runbook(mitigation="")
        report = check_runbook_completeness(text)
        self.assertEqual(report["thin"], ["mitigation"])
        by_name = {s.name: s for s in report["sections"]}
        self.assertEqual(by_name["mitigation"].words, 0)
        self.assertEqual(by_name["mitigation"].lines, 0)

    def test_boundary_min_words_is_thin_one_below_is_complete(self) -> None:
        body_short = "one two three four"  # 4 words
        body_ok = "one two three four five"  # 5 words
        short_report = check_runbook_completeness(
            f"## Impact\n{body_short}\n", required=("impact",)
        )
        self.assertEqual(short_report["thin"], ["impact"])
        ok_report = check_runbook_completeness(
            f"## Impact\n{body_ok}\n", required=("impact",)
        )
        self.assertEqual(ok_report["complete"], ["impact"])
        self.assertTrue(ok_report["ok"])

    def test_placeholder_section_is_thin(self) -> None:
        text = full_runbook(verification="TODO: verify")
        report = check_runbook_completeness(text)
        self.assertIn("verification", report["thin"])

    def test_markdown_syntax_does_not_inflate_word_count(self) -> None:
        # Lots of markup but only 3 real words.
        body = "- **Run** [`it`](https://example.com) [now](https://example.com)\n\n- []()\n"
        self.assertEqual(check_runbook_completeness(body, required=("impact",))["missing"], ["impact"])
        text = f"## Impact\n{body}"
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        self.assertEqual(section.words, 3, section)
        self.assertTrue(section.thin)

    def test_link_text_counts_but_url_does_not(self) -> None:
        body = "See [the payments dashboard](https://example.com/a/b/c/d/e/f/g) for live status now.\n"
        report = check_runbook_completeness(f"## Impact\n{body}", required=("impact",))
        section = report["sections"][0]
        # "See the payments dashboard for live status now" == 8 words
        self.assertEqual(section.words, 8, section)
        self.assertTrue(section.complete)

    def test_inline_code_words_are_counted(self) -> None:
        body = "Run `kubectl rollout undo deployment payments` now please.\n"
        report = check_runbook_completeness(f"## Impact\n{body}", required=("impact",))
        section = report["sections"][0]
        self.assertGreaterEqual(section.words, 5)
        self.assertTrue(section.complete)

    def test_code_block_inside_section_counts_as_substance(self) -> None:
        text = (
            "## Rollback\n\n"
            "```bash\n"
            "kubectl rollout undo deployment/payments -n prod\n"
            "kubectl rollout status deployment/payments -n prod\n"
            "```\n"
        )
        report = check_runbook_completeness(text, required=("rollback",))
        self.assertTrue(report["sections"][0].complete, report)
        # Fence marker lines themselves are not prose lines; the three code
        # lines with text are counted.
        self.assertEqual(report["sections"][0].lines, 3)
        self.assertGreaterEqual(report["sections"][0].words, 5)

    def test_fence_markers_do_not_add_words(self) -> None:
        text = "## Impact\n\n```\n```\n\n```\n\n```\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["sections"][0].words, 0)
        self.assertTrue(report["sections"][0].thin)

    def test_numeric_only_body_is_thin(self) -> None:
        text = "## Impact\n\n1. 2. 3. 4. 5. 6. 7. 8. 9.\n"
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        self.assertEqual(section.words, 0, section)
        self.assertTrue(section.thin)

    def test_table_separator_and_pipes_are_ignored(self) -> None:
        body = (
            "| Step | Owner |\n"
            "| --- | --- |\n"
            "| Scale to six replicas | on-call |\n"
            "| Disable flag | on-call |\n"
        )
        report = check_runbook_completeness(f"## Mitigation\n{body}", required=("mitigation",))
        section = report["sections"][0]
        # words: Step Owner Scale to six replicas on-call Disable flag on-call == 10
        self.assertEqual(section.words, 10, section)
        self.assertTrue(section.complete)

    def test_horizontal_rule_is_not_prose(self) -> None:
        text = "## Escalation\n\n---\n\n***\n\n___\n"
        report = check_runbook_completeness(text, required=("escalation",))
        self.assertEqual(report["sections"][0].words, 0)
        self.assertTrue(report["sections"][0].thin)


class RunbookCompletenessHeadingMatchTests(unittest.TestCase):
    def test_matching_is_case_insensitive(self) -> None:
        text = full_runbook().upper()
        # Note: .upper() also uppercases code; headings match case-insensitively.
        report = check_runbook_completeness(text)
        self.assertEqual(report["missing"], [])

    def test_numbered_headings_match(self) -> None:
        text = (
            "# Runbook\n\n"
            "## 1. Impact\n\nAll checkout requests fail for EU customers today.\n\n"
            "## 2) Detection\n\nAlert payments fivexx fires above five percent.\n\n"
            "### 3 - Mitigation\n\nScale the payments deployment up to six replicas.\n\n"
            "## Step 4: Rollback\n\nRun kubectl rollout undo on the payments deployment.\n"
        )
        # Only four required sections are present in this short document.
        report = check_runbook_completeness(
            text, required=("impact", "detection", "mitigation", "rollback")
        )
        self.assertEqual(report["missing"], [])
        self.assertEqual(report["complete"], ["impact", "detection", "mitigation", "rollback"])

    def test_synonyms_match(self) -> None:
        text = (
            "## Customer Impact\n\nAll checkout requests fail for EU customers today.\n\n"
            "## Monitoring\n\nThe alert fires when the error rate exceeds five percent.\n\n"
            "## Containment\n\nScale the payments deployment up to six replicas now.\n\n"
            "## Revert\n\nRun kubectl rollout undo on the payments deployment now.\n\n"
            "## On-call contacts\n\nPage the payments platform primary through PagerDuty today.\n\n"
            "## Post-checks\n\nWatch the error dashboard until it stays below one percent.\n"
        )
        report = check_runbook_completeness(text)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["complete"], list(DEFAULT_REQUIRED))
        self.assertGreater(report["score"], 0.0)

    def test_closing_hashes_and_emphasis_are_stripped(self) -> None:
        text = "## **Impact** ##\n\nAll checkout requests fail for EU customers today.\n"
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        self.assertTrue(section.found)
        self.assertEqual(section.heading, "**Impact**")
        self.assertTrue(section.complete)

    def test_heading_needs_word_boundary(self) -> None:
        # "Impacted" / "Detector" should not be treated as the bare keyword,
        # while "Root cause impact" should still match.
        text = "## Impacted systems\n\nAll checkout requests fail for EU customers today.\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["missing"], ["impact"])
        text = "## Root cause impact\n\nAll checkout requests fail for EU customers today.\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["complete"], ["impact"])

    def test_deeper_subheading_is_fallback_for_unnamed_parent(self) -> None:
        text = (
            "# Runbook\n\n"
            "## Response steps\n\n"
            "### Mitigation\n\nScale the payments deployment up to six replicas now.\n\n"
            "### Rollback\n\nRun kubectl rollout undo on the payments deployment now.\n"
        )
        report = check_runbook_completeness(text, required=("mitigation", "rollback"))
        self.assertTrue(report["ok"], report)
        self.assertEqual([s.heading for s in report["sections"]], ["Mitigation", "Rollback"])

    def test_first_matching_heading_wins(self) -> None:
        text = (
            "## Impact\n\nAll checkout requests fail for EU customers today.\n\n"
            "## Impact\n\nShort.\n"
        )
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        self.assertEqual(section.line, 1)
        self.assertTrue(section.complete)

    def test_bold_pseudo_heading_without_hash_is_not_a_heading(self) -> None:
        text = "**Impact**\n\nAll checkout requests fail for EU customers today.\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["missing"], ["impact"])

    def test_subheading_in_section_stays_with_parent_body(self) -> None:
        text = (
            "## Impact\n\n"
            "### Affected customers\n\n"
            "All checkout requests fail for EU customers today.\n"
        )
        report = check_runbook_completeness(text, required=("impact",))
        self.assertTrue(report["sections"][0].complete, report)

    def test_body_stops_at_next_same_level_heading(self) -> None:
        text = (
            "## Impact\n\n"
            "One two three.\n\n"
            "## Appendix\n\n"
            "Extra words that should never be counted for impact at all.\n"
        )
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        self.assertEqual(section.words, 3, section)
        self.assertTrue(section.thin)

    def test_body_stops_at_higher_level_heading(self) -> None:
        text = (
            "# Impact\n\n"
            "One two three.\n\n"
            "# Detection\n\n"
            "Extra words that should never be counted for impact at all.\n"
        )
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["sections"][0].words, 3)

    def test_body_continues_through_deeper_headings_until_peer(self) -> None:
        text = (
            "## Impact\n\n"
            "Only two.\n\n"
            "### Details\n\n"
            "Three four five six seven.\n\n"
            "## Detection\n\n"
            "Unrelated words here that must not count toward impact size.\n"
        )
        report = check_runbook_completeness(text, required=("impact",))
        section = report["sections"][0]
        # "Details" + "Three four five six seven" => 8 words
        self.assertEqual(section.words, 8, section)
        self.assertTrue(section.complete)

    def test_duplicate_required_names_collapse(self) -> None:
        text = full_runbook()
        report = check_runbook_completeness(text, required=("impact", "impact", "detection"))
        self.assertEqual([s.name for s in report["sections"]], ["impact", "detection"])
        cap = DEFAULT_MIN_WORDS * 4
        expected = round(
            sum(min(s.words, cap) for s in report["sections"]) / (cap * 2) * 100.0, 1
        )
        self.assertEqual(report["score"], expected)

    def test_custom_section_name_uses_plural_forms(self) -> None:
        text = "## Communications\n\nNotify customers through the status page today always.\n"
        report = check_runbook_completeness(text, required=("communication",))
        self.assertEqual(report["complete"], ["communication"])

    def test_h1_only_document_matches_when_title_names_section(self) -> None:
        text = "# Impact assessment\n\nAll checkout requests fail for EU customers today.\n"
        report = check_runbook_completeness(text, required=("impact",))
        self.assertTrue(report["ok"], report)


class RunbookCompletenessScoreTests(unittest.TestCase):
    def test_all_complete_scores_high(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        self.assertTrue(report["ok"])
        self.assertGreaterEqual(report["score"], 90.0)
        self.assertLessEqual(report["score"], 100.0)

    def test_all_missing_scores_0(self) -> None:
        report = check_runbook_completeness("# Nothing here\n")
        self.assertEqual(report["score"], 0.0)

    def test_only_thin_sections_score_0(self) -> None:
        text = (
            "## Impact\nTBD\n\n## Detection\nTBD\n\n## Mitigation\nTBD\n\n"
            "## Rollback\nTBD\n\n## Escalation\nTBD\n\n## Verification\nTBD\n"
        )
        report = check_runbook_completeness(text)
        self.assertEqual(report["score"], 0.0)
        self.assertFalse(report["ok"])

    def test_half_sections_complete_scores_50(self) -> None:
        text = full_runbook(
            mitigation="TBD",
            rollback="",
            verification="short",
        )
        report = check_runbook_completeness(text)
        self.assertEqual(report["complete"], ["impact", "detection", "escalation"])
        # Each complete body is 8-9 words and reaches the 20-word cap ceiling
        # only partially; compute expectation from the section words.
        cap = DEFAULT_MIN_WORDS * 4
        expected = round(sum(min(s.words, cap) / cap for s in report["sections"] if s.complete) / 6 * 100.0, 1)
        self.assertEqual(report["score"], expected)

    def test_long_section_is_capped_at_four_times_min_words(self) -> None:
        long_body = " ".join(["word"] * 200)
        text = full_runbook(impact=long_body)
        report = check_runbook_completeness(text, required=("impact",))
        self.assertEqual(report["score"], 100.0)
        self.assertEqual(report["sections"][0].words, 200)

    def test_score_is_rounded_to_one_decimal(self) -> None:
        text = "## Impact\n\nOne two three four five six.\n"
        report = check_runbook_completeness(
            text, required=("impact", "detection", "mitigation")
        )
        # impact: 6 words / cap 20 => 0.3 ; /3 => 0.1 => 10.0
        self.assertEqual(report["score"], 10.0)

    def test_thin_section_scores_zero_even_with_many_markup_tokens(self) -> None:
        text = full_runbook(rollback="**TBD** [link](https://example.com) `x`")
        report = check_runbook_completeness(text)
        self.assertIn("rollback", report["thin"])
        self.assertLess(report["score"], 100.0)


class RunbookCompletenessValidationTests(unittest.TestCase):
    def test_non_string_text_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_runbook_completeness(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            check_runbook_completeness(123)  # type: ignore[arg-type]

    def test_negative_min_words_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            check_runbook_completeness(GOOD_RUNBOOK, min_words=-1)

    def test_bool_min_words_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            check_runbook_completeness(GOOD_RUNBOOK, min_words=True)

    def test_non_string_required_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            check_runbook_completeness(GOOD_RUNBOOK, required=("impact", 3))  # type: ignore[arg-type]

    def test_windows_newlines_are_handled(self) -> None:
        text = GOOD_RUNBOOK.replace("\n", "\r\n")
        report = check_runbook_completeness(text)
        self.assertTrue(report["ok"], report)

    def test_missing_trailing_newline_is_handled(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK.rstrip("\n"))
        self.assertTrue(report["ok"], report)

    def test_repeated_calls_are_deterministic(self) -> None:
        first = check_runbook_completeness(GOOD_RUNBOOK)
        second = check_runbook_completeness(GOOD_RUNBOOK)
        self.assertEqual(first, second)


class RenderRunbookReportTests(unittest.TestCase):
    def test_report_renders_score_and_sections(self) -> None:
        report = check_runbook_completeness(full_runbook(rollback="TBD"))
        rendered = render_runbook_report(report)
        self.assertIn("Runbook completeness:", rendered)
        self.assertIn("[OK] impact", rendered)
        self.assertIn("[THIN] rollback", rendered)
        self.assertIn("Thin: rollback", rendered)
        self.assertNotIn("Missing:", rendered)

    def test_summary_has_percentage(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        rendered = render_runbook_report(report)
        self.assertIn(f"{report['score']:.1f}%", rendered)
        self.assertIn(report["summary"], rendered)

    def test_summary_has_no_trailing_blank_lines(self) -> None:
        report = check_runbook_completeness(GOOD_RUNBOOK)
        rendered = render_runbook_report(report)
        self.assertEqual(rendered, rendered.rstrip("\n"))

    def test_missing_sections_render_missing_line(self) -> None:
        report = check_runbook_completeness("# Runbook\n\n## Impact\n\nCheckout is down for EU customers today.\n")
        rendered = render_runbook_report(report)
        self.assertIn("[MISSING] rollback: no heading found", rendered)
        self.assertIn("Missing: detection, mitigation, rollback, escalation, verification", rendered)

    def test_render_rejects_invalid_report(self) -> None:
        with self.assertRaises(ValueError):
            render_runbook_report({})
        with self.assertRaises(ValueError):
            render_runbook_report({"sections": ["not a section"]})


if __name__ == "__main__":
    unittest.main()
