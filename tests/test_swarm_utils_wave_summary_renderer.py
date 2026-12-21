import itertools
import re
import unittest

from repo_ready.swarm_utils_wave_summary_renderer import (
    SIGNATURE,
    WaveCard,
    WaveSummaryError,
    render_wave_summary,
)


def card(card_id, status="accepted", *, title="Pin CI actions", visibility="public", note=""):
    return WaveCard(
        card_id=card_id, title=title, status=status, visibility=visibility, note=note
    )


SAMPLE = (
    card("c-1", "accepted", title="Pin CI actions"),
    card("c-2", "rejected", title="Add lockfile", visibility="private", note="tests failed"),
    card("c-3", "pending", title="Refresh README"),
    card("c-4", "accepted", title="Add SECURITY.md", visibility="private"),
)


class TestWaveCard(unittest.TestCase):
    def test_normalizes_fields(self) -> None:
        item = card("c-1", " Accepted ", title="  Pin \n CI   actions ", visibility="PUBLIC")
        self.assertEqual(item.status, "accepted")
        self.assertEqual(item.visibility, "public")
        self.assertEqual(item.title, "Pin CI actions")
        self.assertEqual(item.note, "")

    def test_rejects_invalid_card_id(self) -> None:
        for bad in ("", " c-1", "-c", "c 1", "c`1", 7, None):
            with self.subTest(card_id=bad), self.assertRaises(WaveSummaryError):
                card(bad)

    def test_rejects_empty_or_non_string_title(self) -> None:
        for bad in ("", "   \n", None, 3):
            with self.subTest(title=bad), self.assertRaises(WaveSummaryError):
                card("c-1", title=bad)

    def test_rejects_non_string_note(self) -> None:
        with self.assertRaises(WaveSummaryError):
            card("c-1", note=None)

    def test_rejects_unknown_status(self) -> None:
        for bad in ("merged", "", None, 1):
            with self.subTest(status=bad), self.assertRaises(WaveSummaryError):
                card("c-1", bad)

    def test_rejects_unknown_visibility(self) -> None:
        for bad in ("internal", "", None):
            with self.subTest(visibility=bad), self.assertRaises(WaveSummaryError):
                card("c-1", visibility=bad)

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(WaveSummaryError, ValueError))


class TestRenderWaveSummary(unittest.TestCase):
    def test_full_summary(self) -> None:
        expected = "\n".join(
            [
                "# Wave 2 summary",
                "",
                "**4 Graded cards:** 2 accepted, 1 rejected, 1 pending.",
                "",
                "- Acceptance rate: 67% (2 of 3 decided)",
                "- Scope: 2 public repo cards, 2 private repo cards",
                "",
                "## Accepted (2)",
                "",
                "- `c-1` Pin CI actions (public repo)",
                "- `c-4` Add SECURITY.md (private repo)",
                "",
                "## Rejected (1)",
                "",
                "- `c-2` Add lockfile (private repo): tests failed",
                "",
                "## Pending (1)",
                "",
                "- `c-3` Refresh README (public repo)",
                "",
                "-- The Ormas team",
                "",
            ]
        )
        self.assertEqual(render_wave_summary(2, SAMPLE), expected)

    def test_deterministic_regardless_of_input_order(self) -> None:
        baseline = render_wave_summary(1, SAMPLE)
        for perm in itertools.permutations(SAMPLE):
            self.assertEqual(render_wave_summary(1, perm), baseline)

    def test_accepts_generator(self) -> None:
        self.assertEqual(
            render_wave_summary(1, (item for item in SAMPLE)),
            render_wave_summary(1, SAMPLE),
        )

    def test_empty_sections_say_none(self) -> None:
        text = render_wave_summary(0, [card("only")])
        self.assertIn("## Rejected (0)\n\n_None._", text)
        self.assertIn("## Pending (0)\n\n_None._", text)
        self.assertIn("- Scope: 1 public repo card, 0 private repo cards", text)
        self.assertIn("**1 Graded card:**", text)

    def test_acceptance_rate_without_decided_cards(self) -> None:
        text = render_wave_summary(0, [card("p-1", "pending")])
        self.assertIn("- Acceptance rate: n/a (no decided cards)", text)

    def test_acceptance_rate_rounds_half_up(self) -> None:
        cards = [card("a", "accepted"), card("r-1", "rejected"), card("r-2", "rejected")]
        self.assertIn("33% (1 of 3 decided)", render_wave_summary(0, cards))
        cards = [card("a", "accepted")] + [card(f"r-{i}", "rejected") for i in range(7)]
        self.assertIn("13% (1 of 8 decided)", render_wave_summary(0, cards))  # 12.5 -> 13

    def test_truncates_long_sections(self) -> None:
        cards = [card(f"c-{i:02d}") for i in range(5)]
        text = render_wave_summary(0, cards, max_items_per_section=2)
        self.assertIn("## Accepted (5)", text)
        self.assertIn("`c-00`", text)
        self.assertIn("`c-01`", text)
        self.assertNotIn("`c-02`", text)
        self.assertIn("- _...and 3 more_", text)

    def test_no_truncation_marker_at_exact_limit(self) -> None:
        cards = [card(f"c-{i}") for i in range(3)]
        self.assertNotIn("more_", render_wave_summary(0, cards, max_items_per_section=3))

    def test_escapes_markdown_in_title_and_note(self) -> None:
        item = card("c-1", "rejected", title="Fix *bold* [link](x) <b>", note="use `a|b` #1")
        line = next(
            line for line in render_wave_summary(0, [item]).splitlines() if "`c-1`" in line
        )
        self.assertEqual(
            line,
            r"- `c-1` Fix \*bold\* \[link\](x) \<b\> (public repo): use \`a\|b\` \#1",
        )

    def test_signed_by_team(self) -> None:
        text = render_wave_summary(0, SAMPLE)
        self.assertEqual(SIGNATURE, "The Ormas team")
        self.assertTrue(text.endswith("-- The Ormas team\n"))

    def test_uses_repo_terminology_only(self) -> None:
        text = render_wave_summary(0, SAMPLE)
        self.assertIn("public repo", text)
        self.assertIn("private repo", text)
        self.assertIn("Graded", text)
        self.assertIsNone(re.search(r"\b(margin|reserve)\b", text, re.IGNORECASE))

    def test_rejects_invalid_wave(self) -> None:
        for bad in (-1, 1.0, "1", True, None):
            with self.subTest(wave=bad), self.assertRaises(WaveSummaryError):
                render_wave_summary(bad, SAMPLE)

    def test_rejects_invalid_max_items(self) -> None:
        for bad in (0, -3, 2.5, True, None):
            with self.subTest(max_items=bad), self.assertRaises(WaveSummaryError):
                render_wave_summary(0, SAMPLE, max_items_per_section=bad)

    def test_rejects_empty_wave(self) -> None:
        with self.assertRaises(WaveSummaryError):
            render_wave_summary(0, [])

    def test_rejects_duplicate_card_ids(self) -> None:
        with self.assertRaisesRegex(WaveSummaryError, "duplicate card id"):
            render_wave_summary(0, [card("c-1"), card("c-1", "pending")])

    def test_rejects_non_card_items(self) -> None:
        with self.assertRaisesRegex(WaveSummaryError, "expected WaveCard"):
            render_wave_summary(0, [card("c-1"), {"card_id": "c-2"}])


if __name__ == "__main__":
    unittest.main()
