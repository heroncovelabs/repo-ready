import itertools
import unittest
from datetime import datetime, timedelta, timezone

from repo_ready.ontology_utils_memory_compaction_merger import (
    MergedNote,
    NoteMergeError,
    SessionNote,
    merge_notes,
    normalize_text,
)

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def note(
    note_id: str,
    *,
    topic: str = "CI cache",
    body: str = "Cache key misses on lockfile change",
    status: str = "open",
    source: str = "session-1",
    scope: str = "public repo",
    created: int = 0,
    updated: int | None = None,
    tags: tuple[str, ...] = (),
) -> SessionNote:
    return SessionNote(
        note_id=note_id,
        scope=scope,
        topic=topic,
        body=body,
        status=status,
        source=source,
        created_at=BASE + timedelta(hours=created),
        updated_at=BASE + timedelta(hours=created if updated is None else updated),
        tags=tags,
    )


class TestSessionNote(unittest.TestCase):
    def test_fields_are_trimmed_and_tags_sorted(self) -> None:
        n = note(" n1 ", topic="  CI cache ", tags=("b", "a", "b"))
        self.assertEqual(n.note_id, "n1")
        self.assertEqual(n.topic, "CI cache")
        self.assertEqual(n.tags, ("a", "b"))

    def test_merge_key_normalizes_topic(self) -> None:
        self.assertEqual(
            note("n1", topic="CI   Cache").merge_key, ("public repo", "ci cache")
        )

    def test_rejects_empty_text_fields(self) -> None:
        for field in ("note_id", "topic", "body", "status", "source"):
            with self.subTest(field=field):
                kwargs = {field: "  "} if field != "note_id" else {}
                with self.assertRaises(NoteMergeError):
                    note("  " if field == "note_id" else "n1", **kwargs)

    def test_rejects_non_string_field(self) -> None:
        with self.assertRaises(NoteMergeError):
            note("n1", status=3)  # type: ignore[arg-type]

    def test_rejects_unknown_scope(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "public repo, private repo"):
            note("n1", scope="shared")

    def test_rejects_naive_timestamp(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "timezone-aware"):
            SessionNote(
                "n1", "public repo", "t", "b", "open", "s",
                datetime(2026, 1, 1), datetime(2026, 1, 1),
            )

    def test_rejects_non_datetime_timestamp(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "must be a datetime"):
            SessionNote("n1", "public repo", "t", "b", "open", "s", "2026", BASE)  # type: ignore[arg-type]

    def test_rejects_update_before_creation(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "precedes"):
            note("n1", created=5, updated=4)

    def test_rejects_bad_tags(self) -> None:
        with self.assertRaises(NoteMergeError):
            note("n1", tags="ci")  # type: ignore[arg-type]
        with self.assertRaises(NoteMergeError):
            note("n1", tags=5)  # type: ignore[arg-type]
        with self.assertRaises(NoteMergeError):
            note("n1", tags=("ok", ""))


class TestFromMapping(unittest.TestCase):
    def test_parses_iso_timestamps(self) -> None:
        n = SessionNote.from_mapping(
            {
                "note_id": "n1",
                "scope": "private repo",
                "topic": "Graded review",
                "body": "Reviewer asked for tests",
                "status": "done",
                "source": "session-9",
                "created_at": "2026-01-01T00:00:00+00:00",
                "updated_at": "2026-01-02T00:00:00+00:00",
                "tags": ["review"],
            }
        )
        self.assertEqual(n.created_at, BASE)
        self.assertEqual(n.updated_at, BASE + timedelta(days=1))
        self.assertEqual(n.tags, ("review",))

    def test_updated_at_defaults_to_created_at(self) -> None:
        n = SessionNote.from_mapping(
            {
                "note_id": "n1", "scope": "public repo", "topic": "t", "body": "b",
                "status": "open", "source": "s", "created_at": "2026-01-01T00:00:00Z",
            }
        )
        self.assertEqual(n.updated_at, n.created_at)

    def test_reports_missing_fields(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "body, status"):
            SessionNote.from_mapping(
                {"note_id": "n1", "scope": "public repo", "topic": "t",
                 "source": "s", "created_at": "2026-01-01T00:00:00Z"}
            )

    def test_rejects_invalid_timestamps(self) -> None:
        base = {"note_id": "n1", "scope": "public repo", "topic": "t", "body": "b",
                "status": "open", "source": "s"}
        for value in ("yesterday", "2026-01-01T00:00:00", 1700000000):
            with self.subTest(value=value):
                with self.assertRaises(NoteMergeError):
                    SessionNote.from_mapping({**base, "created_at": value})

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaises(NoteMergeError):
            SessionNote.from_mapping(["n1"])  # type: ignore[arg-type]


class TestMergeNotes(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(merge_notes([]), ())

    def test_single_note_passes_through(self) -> None:
        (merged,) = merge_notes([note("n1", tags=("ci",))])
        self.assertEqual(
            merged,
            MergedNote(
                scope="public repo",
                topic="CI cache",
                body="Cache key misses on lockfile change",
                status="open",
                source="session-1",
                created_at=BASE,
                updated_at=BASE,
                tags=("ci",),
                note_ids=("n1",),
            ),
        )

    def test_keeps_earliest_provenance_and_latest_status(self) -> None:
        notes = [
            note("n2", source="session-2", status="in progress", created=2, updated=3,
                 body="Pinned lockfile hash"),
            note("n1", topic="ci  CACHE", source="session-1", status="open", created=1, updated=1),
            note("n3", source="session-3", status="resolved", created=4, updated=9,
                 body="Cache now restores"),
        ]
        (merged,) = merge_notes(notes)
        self.assertEqual(merged.source, "session-1")
        self.assertEqual(merged.topic, "ci  CACHE")
        self.assertEqual(merged.created_at, BASE + timedelta(hours=1))
        self.assertEqual(merged.status, "resolved")
        self.assertEqual(merged.updated_at, BASE + timedelta(hours=9))
        self.assertEqual(merged.note_ids, ("n1", "n2", "n3"))
        self.assertEqual(
            merged.body,
            "Cache key misses on lockfile change\nPinned lockfile hash\nCache now restores",
        )

    def test_latest_status_uses_updated_at_not_created_at(self) -> None:
        notes = [
            note("n1", status="resolved", created=0, updated=10),
            note("n2", status="open", created=5, updated=5),
        ]
        (merged,) = merge_notes(notes)
        self.assertEqual(merged.status, "resolved")
        self.assertEqual(merged.source, "session-1")

    def test_duplicate_bodies_collapse_to_first(self) -> None:
        notes = [
            note("n1", body="Flaky test in CI", created=0),
            note("n2", body="  flaky TEST in   ci ", created=1),
        ]
        (merged,) = merge_notes(notes)
        self.assertEqual(merged.body, "Flaky test in CI")
        self.assertEqual(merged.note_ids, ("n1", "n2"))

    def test_tags_are_unioned(self) -> None:
        notes = [note("n1", tags=("ci", "cache")), note("n2", created=1, tags=("ci", "graded"))]
        (merged,) = merge_notes(notes)
        self.assertEqual(merged.tags, ("cache", "ci", "graded"))

    def test_exact_repeats_are_dropped(self) -> None:
        (merged,) = merge_notes([note("n1"), note("n1")])
        self.assertEqual(merged.note_ids, ("n1",))

    def test_conflicting_note_ids_rejected(self) -> None:
        with self.assertRaisesRegex(NoteMergeError, "'n1'"):
            merge_notes([note("n1"), note("n1", status="done")])

    def test_public_and_private_repo_notes_never_merge(self) -> None:
        notes = [
            note("p1", scope="private repo", body="Private repo detail", created=0),
            note("q1", scope="public repo", created=0),
        ]
        merged = merge_notes(notes)
        self.assertEqual([m.scope for m in merged], ["private repo", "public repo"])
        self.assertEqual([m.note_ids for m in merged], [("p1",), ("q1",)])

    def test_distinct_topics_ordered_by_creation(self) -> None:
        notes = [
            note("a", topic="Release notes", created=3),
            note("b", topic="CI cache", created=1),
            note("c", topic="Release Notes", created=2),
        ]
        merged = merge_notes(notes)
        self.assertEqual([m.note_ids for m in merged], [("b",), ("c", "a")])

    def test_timestamp_ties_break_on_note_id(self) -> None:
        notes = [
            note("b", source="session-b", status="blocked", created=0, updated=1),
            note("a", source="session-a", status="open", created=0, updated=1),
        ]
        (merged,) = merge_notes(notes)
        self.assertEqual(merged.source, "session-a")
        self.assertEqual(merged.status, "blocked")

    def test_result_is_independent_of_input_order(self) -> None:
        notes = [
            note("n1", created=0, updated=2, status="open", tags=("x",)),
            note("n2", created=1, updated=5, status="done", body="Second"),
            note("n3", topic="Docs", created=0),
            note("n4", scope="private repo", created=3),
        ]
        expected = merge_notes(notes)
        for perm in itertools.permutations(notes):
            with self.subTest(order=[n.note_id for n in perm]):
                self.assertEqual(merge_notes(perm), expected)

    def test_accepts_generator(self) -> None:
        merged = merge_notes(note(f"n{i}", created=i) for i in range(3))
        self.assertEqual(merged[0].note_ids, ("n0", "n1", "n2"))

    def test_rejects_invalid_inputs(self) -> None:
        for bad in ("notes", b"notes", {"n1": note("n1")}):
            with self.subTest(bad=bad):
                with self.assertRaises(NoteMergeError):
                    merge_notes(bad)  # type: ignore[arg-type]
        with self.assertRaisesRegex(NoteMergeError, "SessionNote"):
            merge_notes([{"note_id": "n1"}])  # type: ignore[list-item]


class TestNormalizeText(unittest.TestCase):
    def test_collapses_whitespace_and_case(self) -> None:
        self.assertEqual(normalize_text("  Public\tRepo \n Notes "), "public repo notes")


if __name__ == "__main__":
    unittest.main()
