import unittest

from repo_ready.backlog_priority_triage_matrix import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    SIGNATURE,
    BacklogCard,
    TriageError,
    card_from_dict,
    rank_backlog,
    render_markdown,
)

MILESTONES = ("m1-foundation", "m2-hardening")


def card(
    card_id: str,
    milestone: str = "m1-foundation",
    impact: int = 3,
    verification: str = "deterministic",
    files: tuple[str, ...] = ("src/a.py",),
    visibility: str = PUBLIC_REPO,
) -> BacklogCard:
    return BacklogCard(
        card_id=card_id,
        title=f"Card {card_id}",
        milestone=milestone,
        impact=impact,
        verification=verification,
        files=files,
        visibility=visibility,
    )


class TestScoring(unittest.TestCase):
    def test_axis_scores_and_weighted_total(self) -> None:
        (ranked,) = rank_backlog([card("C-1", impact=5)], MILESTONES)
        self.assertEqual(ranked.rank, 1)
        self.assertEqual(ranked.impact_score, 1.0)
        self.assertEqual(ranked.determinism_score, 1.0)
        self.assertEqual(ranked.independence_score, 1.0)
        self.assertEqual(ranked.score, 100.0)
        self.assertTrue(ranked.graded_ready)

    def test_minimum_scores(self) -> None:
        cards = [
            card("C-1", impact=1, verification="manual", files=("src/x.py",)),
            card("C-2", impact=1, verification="manual", files=("src/x.py",)),
        ]
        for ranked in rank_backlog(cards, MILESTONES):
            self.assertEqual(ranked.score, 0.0)
            self.assertEqual(ranked.shared_files, ("src/x.py",))
            self.assertFalse(ranked.graded_ready)

    def test_partial_verification_and_partial_overlap(self) -> None:
        cards = [
            card("C-1", impact=3, verification="partial", files=("src/a.py", "src/b.py")),
            card("C-2", impact=3, files=("src/b.py", "src/c.py", "src/d.py", "src/e.py")),
        ]
        first, second = rank_backlog(cards, MILESTONES)
        self.assertEqual(first.card.card_id, "C-2")
        self.assertEqual(first.independence_score, 0.75)
        self.assertEqual(first.score, 25.0 + 30.0 + 15.0)
        self.assertEqual(second.card.card_id, "C-1")
        self.assertEqual(second.determinism_score, 0.5)
        self.assertEqual(second.independence_score, 0.5)
        self.assertEqual(second.score, 25.0 + 15.0 + 10.0)

    def test_overlap_only_counts_within_milestone(self) -> None:
        cards = [
            card("C-1", milestone="m1-foundation", files=("src/a.py",)),
            card("C-2", milestone="m2-hardening", files=("src/a.py",)),
        ]
        for ranked in rank_backlog(cards, MILESTONES):
            self.assertEqual(ranked.shared_files, ())
            self.assertEqual(ranked.independence_score, 1.0)

    def test_paths_are_normalised_before_overlap(self) -> None:
        cards = [
            card("C-1", files=("./src\\a.py",)),
            card("C-2", files=(" src/a.py ", "src/a.py")),
        ]
        first, second = rank_backlog(cards, MILESTONES)
        self.assertEqual(first.card.files, ("src/a.py",))
        self.assertEqual(second.card.files, ("src/a.py",))
        self.assertEqual(first.shared_files, ("src/a.py",))


class TestOrdering(unittest.TestCase):
    def test_milestone_order_beats_score(self) -> None:
        cards = [
            card("C-late", milestone="m2-hardening", impact=5, files=("src/z.py",)),
            card("C-early", milestone="m1-foundation", impact=1, verification="manual"),
        ]
        ranked = rank_backlog(cards, MILESTONES)
        self.assertEqual([r.card.card_id for r in ranked], ["C-early", "C-late"])
        self.assertEqual([r.rank for r in ranked], [1, 2])

    def test_ties_break_by_card_id(self) -> None:
        cards = [
            card("C-3", files=("src/c.py",)),
            card("C-1", files=("src/a.py",)),
            card("C-2", files=("src/b.py",)),
        ]
        ranked = rank_backlog(cards, MILESTONES)
        self.assertEqual([r.card.card_id for r in ranked], ["C-1", "C-2", "C-3"])

    def test_input_order_does_not_change_result(self) -> None:
        cards = [
            card("C-1", impact=2, files=("src/a.py", "src/b.py")),
            card("C-2", impact=4, verification="partial", files=("src/b.py",)),
            card("C-3", milestone="m2-hardening", impact=5, files=("src/c.py",)),
        ]
        self.assertEqual(
            rank_backlog(cards, MILESTONES), rank_backlog(reversed(cards), MILESTONES)
        )

    def test_empty_backlog(self) -> None:
        self.assertEqual(rank_backlog([], MILESTONES), ())


class TestInvalidInput(unittest.TestCase):
    def test_card_field_validation(self) -> None:
        bad_cases = [
            {"card_id": ""},
            {"milestone": "  "},
            {"impact": 0},
            {"impact": 6},
            {"impact": True},
            {"impact": 2.5},
            {"verification": "flaky"},
            {"visibility": "internal"},
            {"files": ()},
            {"files": ["src/a.py"]},
            {"files": ("",)},
            {"files": ("/etc/passwd",)},
            {"files": ("src/../secret.py",)},
            {"files": ("./",)},
        ]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides):
                fields = {
                    "card_id": "C-1",
                    "title": "Title",
                    "milestone": "m1-foundation",
                    "impact": 3,
                    "verification": "deterministic",
                    "files": ("src/a.py",),
                }
                fields.update(overrides)
                with self.assertRaises(TriageError):
                    BacklogCard(**fields)  # type: ignore[arg-type]

    def test_milestone_validation(self) -> None:
        for milestones in ([], "m1-foundation", ["m1", "m1"]):
            with self.subTest(milestones=milestones):
                with self.assertRaises(TriageError):
                    rank_backlog([card("C-1")], milestones)

    def test_unknown_milestone(self) -> None:
        with self.assertRaisesRegex(TriageError, "unknown milestone"):
            rank_backlog([card("C-1", milestone="m9")], MILESTONES)

    def test_duplicate_card_id(self) -> None:
        with self.assertRaisesRegex(TriageError, "duplicate card id"):
            rank_backlog([card("C-1"), card("C-1", files=("src/b.py",))], MILESTONES)

    def test_triage_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(TriageError, ValueError))


class TestCardFromDict(unittest.TestCase):
    def test_parses_record_with_default_visibility(self) -> None:
        parsed = card_from_dict(
            {
                "id": "C-1",
                "title": "Pin CI actions",
                "milestone": "m1-foundation",
                "impact": 4,
                "verification": "deterministic",
                "files": [".github/workflows/ci.yml"],
            }
        )
        self.assertEqual(parsed.card_id, "C-1")
        self.assertEqual(parsed.files, (".github/workflows/ci.yml",))
        self.assertEqual(parsed.visibility, PUBLIC_REPO)

    def test_parses_private_repo_visibility(self) -> None:
        parsed = card_from_dict(
            {
                "id": "C-2",
                "title": "Add lockfile",
                "milestone": "m2-hardening",
                "impact": 2,
                "verification": "partial",
                "files": ["requirements.lock"],
                "visibility": PRIVATE_REPO,
            }
        )
        self.assertEqual(parsed.visibility, PRIVATE_REPO)

    def test_rejects_bad_records(self) -> None:
        base = {
            "id": "C-1",
            "title": "Title",
            "milestone": "m1-foundation",
            "impact": 3,
            "verification": "deterministic",
            "files": ["src/a.py"],
        }
        missing = {k: v for k, v in base.items() if k != "files"}
        string_files = {**base, "files": "src/a.py"}
        numeric_title = {**base, "title": 7}
        for record in (missing, string_files, numeric_title, ["not", "a", "mapping"]):
            with self.subTest(record=record):
                with self.assertRaises(TriageError):
                    card_from_dict(record)  # type: ignore[arg-type]


class TestOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.ranked = rank_backlog(
            [
                card("C-1", impact=5, files=("src/a.py",)),
                card(
                    "C-2",
                    impact=2,
                    verification="partial",
                    files=("src/b.py",),
                    visibility=PRIVATE_REPO,
                ),
            ],
            MILESTONES,
        )

    def test_to_dict(self) -> None:
        self.assertEqual(
            self.ranked[1].to_dict(),
            {
                "rank": 2,
                "card_id": "C-2",
                "title": "Card C-2",
                "milestone": "m1-foundation",
                "visibility": PRIVATE_REPO,
                "impact_score": 0.25,
                "determinism_score": 0.5,
                "independence_score": 1.0,
                "score": 47.5,
                "shared_files": [],
                "graded_ready": False,
            },
        )

    def test_render_markdown(self) -> None:
        text = render_markdown(self.ranked)
        lines = text.splitlines()
        self.assertIn("Graded-ready", lines[0])
        self.assertEqual(
            lines[2],
            "| 1 | C-1: Card C-1 | m1-foundation | public repo | 1.00 | 1.00 | 1.00 "
            "| 100.00 | yes |",
        )
        self.assertEqual(
            lines[3],
            "| 2 | C-2: Card C-2 | m1-foundation | private repo | 0.25 | 0.50 | 1.00 "
            "| 47.50 | no |",
        )
        self.assertTrue(text.endswith(f"-- {SIGNATURE}\n"))
        self.assertEqual(SIGNATURE, "The Ormas team")
        self.assertEqual(render_markdown(self.ranked), text)


if __name__ == "__main__":
    unittest.main()
