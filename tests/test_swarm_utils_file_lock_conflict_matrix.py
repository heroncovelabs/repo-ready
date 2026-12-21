import itertools
import json
import unittest

from repo_ready.swarm_utils_file_lock_conflict_matrix import (
    ConflictMatrix,
    LockCard,
    LockConflict,
    LockConflictError,
    build_conflict_matrix,
)


def card(card_id, targets=(), allowed=()):
    return LockCard(card_id, target_files=targets, allowed_paths=allowed)


class TestLockCard(unittest.TestCase):
    def test_normalizes_and_deduplicates_paths(self) -> None:
        spec = card("a", ["src\\b.py", "./src//a.py", "src/a.py"], ["tests/"])
        self.assertEqual(spec.target_files, ("src/a.py", "src/b.py"))
        self.assertEqual(spec.allowed_paths, ("tests",))
        self.assertEqual(spec.lock_scope, ("src/a.py", "src/b.py", "tests"))

    def test_rejects_invalid_card_id(self) -> None:
        for card_id in ("", "  ", "a\nb", None, 7):
            with self.subTest(card_id=card_id), self.assertRaises(LockConflictError):
                card(card_id, ["a.py"])

    def test_rejects_non_sequence_paths(self) -> None:
        for value in ("a.py", b"a.py", 5, None):
            with self.subTest(value=value):
                with self.assertRaisesRegex(LockConflictError, "target_files"):
                    card("a", value)
                with self.assertRaisesRegex(LockConflictError, "allowed_paths"):
                    card("a", ["a.py"], value)

    def test_rejects_bad_paths(self) -> None:
        for path in ("", "/abs.py", "../up.py", "C:\\x.py", 3):
            with self.subTest(path=path), self.assertRaises(LockConflictError):
                card("a", [path])

    def test_rejects_empty_lock_scope(self) -> None:
        with self.assertRaisesRegex(LockConflictError, "both empty"):
            card("a")


class TestBuildConflictMatrix(unittest.TestCase):
    def test_disjoint_cards_have_no_conflicts(self) -> None:
        matrix = build_conflict_matrix(
            [card("b", ["src/b.py"], ["docs/*.md"]), card("a", ["src/a.py"])]
        )
        self.assertTrue(matrix.is_conflict_free)
        self.assertEqual(matrix.card_ids, ("a", "b"))
        self.assertEqual(matrix.rows, ((False, False), (False, False)))

    def test_shared_target_file(self) -> None:
        matrix = build_conflict_matrix(
            [card("b", ["./src/x.py"]), card("a", ["src/x.py"])]
        )
        self.assertEqual(
            matrix.conflicts, (LockConflict("a", "b", shared_targets=("src/x.py",)),)
        )

    def test_overlapping_allowed_globs(self) -> None:
        matrix = build_conflict_matrix(
            [card("a", allowed=["src/*.py"]), card("b", allowed=["src/test_*"])]
        )
        self.assertEqual(
            matrix.conflicts,
            (LockConflict("a", "b", overlaps=(("src/*.py", "src/test_*"),)),),
        )

    def test_incompatible_globs_do_not_conflict(self) -> None:
        matrix = build_conflict_matrix(
            [card("a", allowed=["src/*.py"]), card("b", allowed=["src/*.md"])]
        )
        self.assertTrue(matrix.is_conflict_free)

    def test_glob_or_directory_covering_a_target(self) -> None:
        for entry in ("src", "src/**", "**/*.py", "src/?.py", "."):
            with self.subTest(entry=entry):
                matrix = build_conflict_matrix(
                    [card("a", allowed=[entry]), card("b", ["src/x.py"])]
                )
                self.assertEqual(matrix.conflicts[0].overlaps, ((entry, "src/x.py"),))
                self.assertEqual(matrix.conflicts[0].shared_targets, ())

    def test_identical_allowed_path_is_not_a_shared_target(self) -> None:
        matrix = build_conflict_matrix(
            [card("a", ["x.py"]), card("b", allowed=["x.py"])]
        )
        self.assertEqual(
            matrix.conflicts, (LockConflict("a", "b", overlaps=(("x.py", "x.py"),)),)
        )

    def test_reports_shared_targets_and_overlaps_together(self) -> None:
        matrix = build_conflict_matrix(
            [card("a", ["x.py"], ["docs"]), card("b", ["x.py", "docs/a.md"])]
        )
        self.assertEqual(
            matrix.conflicts,
            (LockConflict("a", "b", ("x.py",), (("docs", "docs/a.md"),)),),
        )

    def test_matrix_is_symmetric_and_queryable(self) -> None:
        matrix = build_conflict_matrix(
            [card("c", ["y.py"]), card("b", ["x.py", "y.py"]), card("a", ["x.py"])]
        )
        self.assertEqual(
            matrix.rows,
            ((False, True, False), (True, False, True), (False, True, False)),
        )
        self.assertEqual(matrix.conflicts_with("a"), ("b",))
        self.assertEqual(matrix.conflicts_with("b"), ("a", "c"))
        self.assertEqual(matrix.conflicts_with("c"), ("b",))
        with self.assertRaisesRegex(LockConflictError, "unknown card id"):
            matrix.conflicts_with("z")

    def test_independent_of_input_order(self) -> None:
        cards = [
            card("a", ["x.py"], ["src/**"]),
            card("b", ["x.py"], ["src/*.py", "tests"]),
            card("c", ["tests/t.py", "src/m.py"]),
        ]
        results = {
            build_conflict_matrix(order) for order in itertools.permutations(cards)
        }
        self.assertEqual(len(results), 1)

    def test_empty_and_single_card(self) -> None:
        self.assertEqual(build_conflict_matrix([]), ConflictMatrix((), ()))
        single = build_conflict_matrix(iter([card("a", ["x.py"], ["x.py", "."])]))
        self.assertEqual(single.rows, ((False,),))

    def test_rejects_duplicate_ids_and_wrong_types(self) -> None:
        with self.assertRaisesRegex(LockConflictError, "duplicate card id"):
            build_conflict_matrix([card("a", ["x.py"]), card("a", ["y.py"])])
        with self.assertRaisesRegex(LockConflictError, "expected LockCard"):
            build_conflict_matrix([{"card_id": "a"}])


class TestOutput(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = build_conflict_matrix(
            [card("a", ["x.py"], ["docs"]), card("b", ["x.py", "docs/a.md"])]
        )

    def test_to_dict_is_json_serializable(self) -> None:
        self.assertEqual(
            json.loads(json.dumps(self.matrix.to_dict())),
            {
                "card_ids": ["a", "b"],
                "conflict_free": False,
                "conflicts": [
                    {
                        "card_a": "a",
                        "card_b": "b",
                        "overlaps": [["docs", "docs/a.md"]],
                        "shared_targets": ["x.py"],
                    }
                ],
                "matrix": [[False, True], [True, False]],
            },
        )

    def test_markdown_report(self) -> None:
        self.assertEqual(
            self.matrix.to_markdown(),
            "# File lock conflict matrix\n\n"
            "| card | a | b |\n"
            "| --- | --- | --- |\n"
            "| a | . | X |\n"
            "| b | X | . |\n\n"
            "## Conflicts\n\n"
            "- a / b: shared target x.py\n"
            "- a / b: overlap docs <-> docs/a.md\n\n"
            "The Ormas team\n",
        )

    def test_markdown_without_conflicts_or_cards(self) -> None:
        clean = build_conflict_matrix([card("a", ["a.py"])]).to_markdown()
        self.assertIn("No lock conflicts.", clean)
        empty = build_conflict_matrix([]).to_markdown()
        self.assertIn("No cards to compare.", empty)
        self.assertTrue(empty.endswith("The Ormas team\n"))

    def test_markdown_escapes_table_and_line_breaks(self) -> None:
        report = build_conflict_matrix(
            [card("a|1", ["x\ny.py"]), card("b", ["x\ny.py"])]
        ).to_markdown()
        self.assertIn("| card | a\\|1 | b |", report)
        self.assertIn("shared target x\\ny.py", report)


if __name__ == "__main__":
    unittest.main()
