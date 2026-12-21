import dataclasses
import itertools
import json
import textwrap
import unittest

from repo_ready.branch_merge_conflict_predictor import (
    BranchDiff,
    ConflictPrediction,
    Hunk,
    MergePlan,
    hunks_from_unified_diff,
    predict_merge_conflicts,
    ranges_overlap,
)


def hunk(path: str, start: int, end: int | None = None, **kwargs: int) -> Hunk:
    return Hunk(path, start, start if end is None else end, **kwargs)


def candidate(candidate_id: str, *hunks: Hunk) -> BranchDiff:
    return BranchDiff(candidate_id, tuple(hunks))


def unified(*files: str) -> str:
    """Join dedented diff sections into one string, one newline per line."""
    return "".join(textwrap.dedent(section).lstrip("\n") for section in files)


class TestHunk(unittest.TestCase):
    def test_normalizes_path(self) -> None:
        for raw in ("./src\\a.py", "src//a.py", "src/a.py/", "src/./a.py"):
            with self.subTest(raw=raw):
                self.assertEqual(Hunk(raw, 1, 2).path, "src/a.py")

    def test_accepts_single_line_and_insertion_ranges(self) -> None:
        self.assertEqual(hunk("a.py", 4).end, 4)
        insertion = hunk("a.py", 6, 5)
        self.assertTrue(insertion.is_insertion)
        self.assertFalse(hunk("a.py", 4).is_insertion)

    def test_is_frozen_and_orderable(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            hunk("a.py", 1).start = 2  # type: ignore[misc]
        self.assertLess(hunk("a.py", 1, 2), hunk("a.py", 1, 3))
        self.assertLess(hunk("a.py", 3, 3), hunk("b.py", 1, 1))

    def test_rejects_malformed_paths(self) -> None:
        for bad in ("", "  ", ".", "./", "/etc/passwd", "C:\\x", "C:x", "../up", "a/../../b"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Hunk(bad, 1, 2)

    def test_rejects_non_string_paths(self) -> None:
        for bad in (None, 3, b"a.py"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Hunk(bad, 1, 2)  # type: ignore[arg-type]

    def test_rejects_invalid_line_numbers(self) -> None:
        for kwargs in (
            {"start": -1, "end": 2},
            {"start": 1, "end": -1},
            {"start": -3, "end": -1},
            {"start": 5, "end": 2},
            {"start": 0, "end": 0},
            {"start": 1, "end": 2, "old_start": 4, "old_end": 1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Hunk("a.py", **kwargs)

    def test_rejects_non_integer_line_numbers(self) -> None:
        for kwargs in (
            {"start": 1.0, "end": 2},
            {"start": 1, "end": "2"},
            {"start": True, "end": 2},
            {"start": 1, "end": 2, "old_start": 1.5, "old_end": 2},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                Hunk("a.py", **kwargs)  # type: ignore[arg-type]

    def test_old_range_must_be_given_on_both_sides(self) -> None:
        with self.assertRaises(ValueError):
            Hunk("a.py", 1, 2, old_start=1)
        with self.assertRaises(ValueError):
            Hunk("a.py", 1, 2, old_end=2)
        self.assertEqual(Hunk("a.py", 1, 2, old_start=1, old_end=3).old_end, 3)

    def test_old_range_is_validated_only_when_both_sides_given(self) -> None:
        self.assertEqual(Hunk("a.py", 1, 2, old_start=3, old_end=2).old_start, 3)
        with self.assertRaises(TypeError):
            Hunk("a.py", 1, 2, old_start="1", old_end=2)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            Hunk("a.py", 1, 2, old_start=1, old_end=True)  # type: ignore[arg-type]

    def test_error_messages_do_not_echo_paths(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            Hunk("/home/user/.ssh/id_rsa", 1, 2)
        self.assertNotIn("id_rsa", str(ctx.exception))

    def test_to_dict_omits_absent_old_range(self) -> None:
        self.assertEqual(hunk("a.py", 3, 5).to_dict(), {"path": "a.py", "start": 3, "end": 5})
        self.assertEqual(
            Hunk("a.py", 3, 5, old_start=2, old_end=4).to_dict(),
            {"path": "a.py", "start": 3, "end": 5, "old_start": 2, "old_end": 4},
        )


class TestRangesOverlap(unittest.TestCase):
    def test_overlapping_ranges(self) -> None:
        for a, b in [
            ((1, 5), (1, 5)),
            ((1, 5), (5, 8)),
            ((5, 8), (1, 5)),
            ((1, 10), (3, 4)),
            ((3, 4), (1, 10)),
        ]:
            with self.subTest(a=a, b=b):
                self.assertTrue(ranges_overlap(*a, *b))
                self.assertTrue(ranges_overlap(*b, *a))

    def test_disjoint_ranges(self) -> None:
        for a, b in [((1, 4), (5, 8)), ((10, 12), (1, 9))]:
            with self.subTest(a=a, b=b):
                self.assertFalse(ranges_overlap(*a, *b))
                self.assertFalse(ranges_overlap(*b, *a))

    def test_insertion_touches_only_its_neighbours(self) -> None:
        insertion = (6, 5)  # between lines 5 and 6
        self.assertTrue(ranges_overlap(*insertion, 5, 5))
        self.assertTrue(ranges_overlap(*insertion, 6, 6))
        self.assertFalse(ranges_overlap(*insertion, 4, 4))
        self.assertFalse(ranges_overlap(*insertion, 7, 7))
        self.assertTrue(ranges_overlap(*insertion, 1, 5))
        self.assertFalse(ranges_overlap(*insertion, 1, 4))

    def test_equal_insertions_conflict_and_others_do_not(self) -> None:
        self.assertTrue(ranges_overlap(3, 2, 3, 2))
        self.assertFalse(ranges_overlap(3, 2, 4, 3))

    def test_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            ranges_overlap(1, 2, 5, 2)
        with self.assertRaises(ValueError):
            ranges_overlap(-1, 2, 1, 2)
        for bad in (1.0, "1", True, None):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                ranges_overlap(bad, 2, 1, 2)  # type: ignore[arg-type]


class TestBranchDiff(unittest.TestCase):
    def test_sorts_and_deduplicates_hunks(self) -> None:
        diff = BranchDiff("c", (hunk("b.py", 4), hunk("a.py", 9), hunk("a.py", 2), hunk("a.py", 2)))
        self.assertEqual(diff.hunks, (hunk("a.py", 2), hunk("a.py", 9), hunk("b.py", 4)))
        self.assertEqual(diff.paths, ("a.py", "b.py"))

    def test_defaults_to_no_hunks(self) -> None:
        self.assertEqual(BranchDiff("c"), BranchDiff("c", ()))
        self.assertEqual(BranchDiff("c").paths, ())

    def test_rejects_bad_ids(self) -> None:
        for bad in ("", "   ", None, 3):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                BranchDiff(bad)  # type: ignore[arg-type]

    def test_rejects_wrong_hunk_containers(self) -> None:
        with self.assertRaises(TypeError):
            BranchDiff("c", "src")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BranchDiff("c", None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BranchDiff("c", (("a.py", 1, 2),))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            BranchDiff("c", [1])  # type: ignore[list-item]

    def test_to_dict(self) -> None:
        diff = BranchDiff("c", (hunk("a.py", 1, 2),))
        self.assertEqual(
            diff.to_dict(),
            {"candidate_id": "c", "hunks": [{"path": "a.py", "start": 1, "end": 2}]},
        )


class TestHunksFromUnifiedDiff(unittest.TestCase):
    def test_single_modified_file(self) -> None:
        text = unified(
            """
            diff --git a/src/app.py b/src/app.py
            index 1111111..2222222 100644
            --- a/src/app.py
            +++ b/src/app.py
            @@ -1,2 +1,3 @@
             keep
            -old
            +new
            +more
            """
        )
        hunks = hunks_from_unified_diff(text)
        self.assertEqual(len(hunks), 1)
        self.assertEqual(hunks[0], Hunk("src/app.py", 1, 3, old_start=1, old_end=2))

    def test_multiple_hunks_are_sorted(self) -> None:
        text = unified(
            """
            diff --git a/b.py b/b.py
            --- a/b.py
            +++ b/b.py
            @@ -10 +10 @@
            -x
            +y
            @@ -2 +2,2 @@
            -x
            +y
            +z
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ a/a.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        hunks = hunks_from_unified_diff(text)
        self.assertEqual(
            [(h.path, h.start, h.end) for h in hunks],
            [("a.py", 1, 1), ("b.py", 2, 3), ("b.py", 10, 10)],
        )
        self.assertEqual(hunks_from_unified_diff(text), hunks)

    def test_omitted_counts_mean_one_line(self) -> None:
        text = unified(
            """
            --- a/x.py
            +++ b/x.py
            @@ -7 +7 @@
            -a
            +b
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("x.py", 7, 7, 7, 7),))

    def test_insertion_sets_and_deletions(self) -> None:
        text = unified(
            """
            --- a/x.py
            +++ b/x.py
            @@ -5,0 +6,2 @@
            +a
            +b
            @@ -9,2 +10,0 @@
            -a
            -b
            """
        )
        hunks = hunks_from_unified_diff(text)
        self.assertEqual(hunks[0], Hunk("x.py", 6, 7, old_start=5, old_end=4))
        self.assertEqual(hunks[1], Hunk("x.py", 10, 9, old_start=9, old_end=10))

    def test_new_file_from_dev_null(self) -> None:
        text = unified(
            """
            diff --git a/new.py b/new.py
            new file mode 100644
            --- /dev/null
            +++ b/new.py
            @@ -0,0 +1,2 @@
            +a
            +b
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("new.py", 1, 2, 0, -1),))

    def test_deleted_file_ignored(self) -> None:
        text = unified(
            """
            diff --git a/old.py b/old.py
            deleted file mode 100644
            --- a/old.py
            +++ /dev/null
            @@ -1,3 +0,0 @@
            -a
            -b
            -c
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), ())

    def test_uses_git_header_when_no_file_headers(self) -> None:
        text = "diff --git a/src/x.py b/src/x.py\n@@ -1,2 +1,2 @@\n-a\n+b\n"
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("src/x.py", 1, 2, 1, 2),))

    def test_hunk_body_does_not_count_as_header(self) -> None:
        text = unified(
            """
            diff --git a/a.py b/a.py
            --- a/a.py
            +++ b/a.py
            @@ -1,2 +1,3 @@
             --- a/nested.txt
             +++ b/nested.txt
            +@@ -50 +50 @@
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("a.py", 1, 3, 1, 2),))

    def test_pure_deletion_at_start_of_file(self) -> None:
        text = unified(
            """
            --- a/x.py
            +++ b/x.py
            @@ -1,2 +0,0 @@
            -a
            -b
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("x.py", 1, 0, 1, 2),))
        self.assertTrue(hunks_from_unified_diff(text)[0].is_insertion)

    def test_file_headers_without_git_header(self) -> None:
        text = "--- a/x.py\n+++ b/x.py\n@@ -3 +3 @@\n-a\n+b\n"
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("x.py", 3, 3, 3, 3),))

    def test_separate_files_keep_separate_paths(self) -> None:
        text = unified(
            """
            --- a/one.py
            +++ b/one.py
            @@ -1 +1 @@
            -a
            +b
            --- a/two.py
            +++ b/two.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(
            [(h.path, h.start) for h in hunks_from_unified_diff(text)], [("one.py", 1), ("two.py", 1)]
        )

    def test_trailing_section_without_hunks(self) -> None:
        text = unified(
            """
            --- a/one.py
            +++ b/one.py
            @@ -1 +1 @@
            -a
            +b
            diff --git a/img.png b/img.png
            Binary files a/img.png and b/img.png differ
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("one.py", 1, 1, 1, 1),))

    def test_rename_keeps_new_path(self) -> None:
        text = unified(
            """
            diff --git a/old.py b/new.py
            similarity index 90%
            rename from old.py
            rename to new.py
            --- a/old.py
            +++ b/new.py
            @@ -3 +3 @@
            -a
            +b
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("new.py", 3, 3, 3, 3),))

    def test_malformed_and_empty_inputs_yield_nothing(self) -> None:
        for text in ("", "\n\n", "@@ -1 +1 @@\n", "diff --git \n@@ -x +y @@\n", "not a diff"):
            with self.subTest(text=text):
                self.assertEqual(hunks_from_unified_diff(text), ())

    def test_unsafe_paths_are_skipped(self) -> None:
        text = unified(
            """
            --- /dev/null
            +++ b/../escape.py
            @@ -0,0 +1 @@
            +a
            diff --git a/ok.py b/ok.py
            --- a/ok.py
            +++ b/ok.py
            @@ -1 +1 @@
            -a
            +b
            """
        )
        self.assertEqual(hunks_from_unified_diff(text), (Hunk("ok.py", 1, 1, 1, 1),))

    def test_rejects_non_string_input(self) -> None:
        for bad in (None, 3, b"diff"):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                hunks_from_unified_diff(bad)  # type: ignore[arg-type]


class TestTerminology(unittest.TestCase):
    def test_docs_use_approved_terminology_only(self) -> None:
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1]
        source_text = (
            root / "src" / "repo_ready" / "branch_merge_conflict_predictor.py"
        ).read_text(encoding="utf-8")
        for term in ("public repo", "private repo", "Graded"):
            with self.subTest(term=term):
                self.assertIn(term, source_text)
        # The prediction is repository-visibility and grading neutral: it only
        # ever talks about candidate ids, paths and line ranges.
        self.assertEqual(source_text.count("public repo"), source_text.count("private repo"))


class TestResultTypes(unittest.TestCase):
    def test_prediction_objects_are_frozen_value_types(self) -> None:
        prediction = predict_merge_conflicts([candidate("a", hunk("x.py", 1, 2))])
        self.assertIsInstance(prediction, ConflictPrediction)
        self.assertIsInstance(prediction.plan[0], MergePlan)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            prediction.needs_rebase = ()  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            prediction.plan[0].batch = 7  # type: ignore[misc]

    def test_merge_plan_is_orderable_and_hashable(self) -> None:
        plan = MergePlan(0, ("a",))
        self.assertLess(plan, MergePlan(1, ("a",)))
        self.assertEqual({plan, MergePlan(0, ("a",))}, {plan})


class TestModuleContract(unittest.TestCase):
    def test_public_names_are_exported(self) -> None:
        from repo_ready import branch_merge_conflict_predictor as module

        for name in (
            "BranchDiff",
            "ConflictPrediction",
            "Hunk",
            "MergePlan",
            "hunks_from_unified_diff",
            "predict_merge_conflicts",
            "ranges_overlap",
        ):
            with self.subTest(name=name):
                self.assertIn(name, module.__all__)
                self.assertTrue(hasattr(module, name))


class TestPredictMergeConflicts(unittest.TestCase):
    def test_empty_candidates(self) -> None:
        prediction = predict_merge_conflicts([])
        self.assertEqual(prediction, ConflictPrediction((), (), (), ()))
        self.assertTrue(prediction.can_merge_in_parallel)
        self.assertEqual(prediction.to_dict(), {
            "conflicting_pairs": [],
            "needs_rebase": [],
            "clean_merge": [],
            "plan": [],
        })

    def test_disjoint_files_merge_cleanly(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("b", hunk("src/b.py", 1, 4)), candidate("a", hunk("src/a.py", 1, 4))]
        )
        self.assertEqual(prediction.conflicting_pairs, ())
        self.assertEqual(prediction.needs_rebase, ())
        self.assertEqual(prediction.clean_merge, ("a", "b"))
        self.assertTrue(prediction.can_merge_in_parallel)
        self.assertEqual(prediction.plan, (MergePlan(0, ("a", "b")),))

    def test_disjoint_ranges_in_same_file_merge_cleanly(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", hunk("src/app.py", 1, 5)), candidate("b", hunk("src/app.py", 6, 9))]
        )
        self.assertEqual(prediction.conflicting_pairs, ())
        self.assertEqual(prediction.clean_merge, ("a", "b"))

    def test_overlapping_same_file_conflicts(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("b", hunk("src/app.py", 4, 8)), candidate("a", hunk("src/app.py", 6, 10))]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))
        self.assertEqual(prediction.needs_rebase, ("a", "b"))
        self.assertEqual(prediction.clean_merge, ())
        self.assertFalse(prediction.can_merge_in_parallel)
        self.assertEqual(
            prediction.plan,
            (MergePlan(0, ("a",), merge_cleanly=False), MergePlan(1, ("b",), merge_cleanly=False)),
        )

    def test_shared_line_conflicts_touching_endpoints(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", hunk("app.py", 1, 5)), candidate("b", hunk("app.py", 5, 8))]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))

    def test_conflict_across_any_hunk_pair(self) -> None:
        prediction = predict_merge_conflicts(
            [
                candidate("a", hunk("app.py", 1, 2), hunk("app.py", 10, 12)),
                candidate("b", hunk("app.py", 20, 22), hunk("app.py", 11, 11)),
            ]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))

    def test_insertion_conflicts_with_neighbouring_change(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", hunk("app.py", 5, 5)), candidate("b", hunk("app.py", 6, 5))]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))
        far = predict_merge_conflicts(
            [candidate("a", hunk("app.py", 1, 4)), candidate("b", hunk("app.py", 6, 5))]
        )
        self.assertEqual(far.conflicting_pairs, ())

    def test_three_way_chain_and_isolation(self) -> None:
        prediction = predict_merge_conflicts(
            [
                candidate("c", hunk("app.py", 20, 25)),
                candidate("a", hunk("app.py", 1, 4)),
                candidate("b", hunk("app.py", 3, 6)),
            ]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))
        self.assertEqual(prediction.needs_rebase, ("a", "b"))
        self.assertEqual(prediction.clean_merge, ("c",))
        self.assertEqual(
            prediction.plan,
            (
                MergePlan(0, ("c",)),
                MergePlan(1, ("a",), merge_cleanly=False),
                MergePlan(2, ("b",), merge_cleanly=False),
            ),
        )

    def test_all_pairs_conflict(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", hunk("app.py", 1, 10)), candidate("b", hunk("app.py", 5, 15)),
             candidate("c", hunk("app.py", 12, 20))]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"), ("b", "c")))
        self.assertEqual(prediction.needs_rebase, ("a", "b", "c"))

    def test_clean_candidates_batch_around_conflicts(self) -> None:
        prediction = predict_merge_conflicts(
            [
                candidate("a", hunk("app.py", 1, 2)),
                candidate("b", hunk("app.py", 1, 2)),
                candidate("c", hunk("app.py", 8, 9)),
                candidate("d", hunk("app.py", 12, 13)),
            ]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))
        self.assertEqual(prediction.clean_merge, ("c", "d"))
        self.assertEqual(
            prediction.plan,
            (
                MergePlan(0, ("c", "d")),
                MergePlan(1, ("a",), merge_cleanly=False),
                MergePlan(2, ("b",), merge_cleanly=False),
            ),
        )

    def test_candidate_without_hunks_merges_cleanly(self) -> None:
        prediction = predict_merge_conflicts([candidate("empty"), candidate("a", hunk("x.py", 1, 2))])
        self.assertEqual(prediction.conflicting_pairs, ())
        self.assertEqual(prediction.clean_merge, ("a", "empty"))
        self.assertEqual(prediction.plan, (MergePlan(0, ("a", "empty")),))

    def test_plan_batches_are_pairwise_compatible(self) -> None:
        candidates = [
            candidate("a", hunk("app.py", 1, 5)),
            candidate("b", hunk("app.py", 4, 8)),
            candidate("c", hunk("app.py", 20, 22)),
            candidate("d", hunk("other.py", 1, 2)),
            candidate("e", hunk("app.py", 21, 25)),
        ]
        prediction = predict_merge_conflicts(candidates)
        seen = sorted(cid for batch in prediction.plan for cid in batch.candidate_ids)
        self.assertEqual(seen, ["a", "b", "c", "d", "e"])
        conflicts = set(prediction.conflicting_pairs)
        for batch in prediction.plan:
            for first, second in itertools.combinations(batch.candidate_ids, 2):
                self.assertNotIn((first, second), conflicts)
                self.assertNotIn((second, first), conflicts)
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"), ("c", "e")))
        self.assertEqual(prediction.clean_merge, ("d",))

    def test_input_order_does_not_change_result(self) -> None:
        hunks = [
            hunk("app.py", 1, 5),
            hunk("app.py", 4, 8),
            hunk("app.py", 30, 32),
            hunk("lib.py", 2, 3),
        ]
        expected = predict_merge_conflicts(
            [candidate("a", hunks[0]), candidate("b", hunks[1]), candidate("c", hunks[2]),
             candidate("d", hunks[3])]
        )
        for order in itertools.permutations(range(4)):
            names = ("a", "b", "c", "d")
            shuffled = [candidate(names[i], hunks[i]) for i in order]
            with self.subTest(order=order):
                self.assertEqual(predict_merge_conflicts(shuffled), expected)

    def test_prediction_is_deterministic(self) -> None:
        candidates = [candidate("b", hunk("x.py", 1, 3)), candidate("a", hunk("x.py", 2, 4))]
        first = predict_merge_conflicts(candidates)
        second = predict_merge_conflicts(candidates)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first.to_dict(), sort_keys=True),
                         json.dumps(second.to_dict(), sort_keys=True))

    def test_normalized_paths_collide(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", Hunk("./src\\app.py", 1, 3)), candidate("b", Hunk("src//app.py/", 2, 4))]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"),))

    def test_rejects_duplicate_and_invalid_candidates(self) -> None:
        with self.assertRaises(ValueError):
            predict_merge_conflicts([candidate("a"), candidate("a", hunk("x.py", 1))])
        with self.assertRaises(TypeError):
            predict_merge_conflicts(["a"])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            predict_merge_conflicts("a")  # type: ignore[arg-type]

    def test_all_conflict_pairs_are_reported_once(self) -> None:
        prediction = predict_merge_conflicts(
            [
                candidate("a", hunk("x.py", 1, 4)),
                candidate("b", hunk("x.py", 2, 5)),
                candidate("c", hunk("x.py", 3, 6)),
                candidate("d", hunk("y.py", 1, 6)),
            ]
        )
        self.assertEqual(prediction.conflicting_pairs, (("a", "b"), ("a", "c"), ("b", "c")))
        self.assertEqual(prediction.needs_rebase, ("a", "b", "c"))
        self.assertEqual(prediction.clean_merge, ("d",))
        self.assertEqual(len(prediction.plan), 4)

    def test_to_dict_is_json_serializable(self) -> None:
        prediction = predict_merge_conflicts(
            [candidate("a", hunk("x.py", 1, 2)), candidate("b", hunk("x.py", 2, 3))]
        )
        data = prediction.to_dict()
        self.assertEqual(data["conflicting_pairs"], [["a", "b"]])
        self.assertEqual(data["needs_rebase"], ["a", "b"])
        self.assertEqual(data["plan"], [
            {"batch": 0, "candidate_ids": ["a"], "merge_cleanly": False},
            {"batch": 1, "candidate_ids": ["b"], "merge_cleanly": False},
        ])
        json.dumps(data)

    def test_end_to_end_from_unified_diffs(self) -> None:
        first = hunks_from_unified_diff(unified(
            """
            diff --git a/src/app.py b/src/app.py
            --- a/src/app.py
            +++ b/src/app.py
            @@ -10,3 +10,4 @@
             ctx
            +added
            @@ -40,2 +41,2 @@
            -old
            +new
            """
        ))
        second = hunks_from_unified_diff(unified(
            """
            diff --git a/src/app.py b/src/app.py
            --- a/src/app.py
            +++ b/src/app.py
            @@ -11,2 +11,2 @@
            -ctx
            +changed
            """
        ))
        prediction = predict_merge_conflicts([BranchDiff("feature", first), BranchDiff("fix", second)])
        self.assertEqual(prediction.conflicting_pairs, (("feature", "fix"),))
        self.assertEqual(prediction.needs_rebase, ("feature", "fix"))


if __name__ == "__main__":
    unittest.main()
