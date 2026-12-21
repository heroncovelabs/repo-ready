import itertools
import json
import unittest

from repo_ready.allowed_paths_overlap_matrix import (
    PRIVATE_REPO,
    PUBLIC_REPO,
    ConflictingWriteTargetsError,
    GradedPacket,
    OverlapMatrix,
    OverlapMatrixError,
    WriteConflict,
    assert_no_conflicts,
    build_overlap_matrix,
)


class TestGradedPacket(unittest.TestCase):
    def test_normalizes_sorts_and_dedupes(self) -> None:
        packet = GradedPacket("p", ["src/b/", "src\\a", "./src/a"])
        self.assertEqual(packet.allowed_paths, ("src/a", "src/b"))
        self.assertEqual(packet.repo, PUBLIC_REPO)

    def test_accepts_private_repo(self) -> None:
        self.assertEqual(GradedPacket("p", ["a"], PRIVATE_REPO).repo, PRIVATE_REPO)

    def test_rejects_invalid_packet_ids(self) -> None:
        for bad in ("", "   ", " p", "p\n", None, 7):
            with self.subTest(bad=bad), self.assertRaises(OverlapMatrixError):
                GradedPacket(bad, ["a"])  # type: ignore[arg-type]

    def test_rejects_unknown_repo(self) -> None:
        for bad in ("public", "Private Repo", "", None):
            with self.subTest(bad=bad), self.assertRaises(OverlapMatrixError):
                GradedPacket("p", ["a"], bad)  # type: ignore[arg-type]

    def test_rejects_non_sequence_allowed_paths(self) -> None:
        for bad in ("src/a", b"src/a", None, 3):
            with self.subTest(bad=bad), self.assertRaises(OverlapMatrixError):
                GradedPacket("p", bad)  # type: ignore[arg-type]

    def test_rejects_empty_allowed_paths(self) -> None:
        with self.assertRaises(OverlapMatrixError):
            GradedPacket("p", [])

    def test_rejects_invalid_paths_with_packet_context(self) -> None:
        for bad in ("", "/etc", "C:\\x", "../x", None):
            with self.subTest(bad=bad), self.assertRaises(OverlapMatrixError) as ctx:
                GradedPacket("p", ["ok", bad])  # type: ignore[list-item]
            self.assertIn("'p'", str(ctx.exception))


class TestBuildOverlapMatrix(unittest.TestCase):
    def test_empty_batch_is_clean(self) -> None:
        matrix = build_overlap_matrix([])
        self.assertEqual(matrix, OverlapMatrix((), ()))
        self.assertTrue(matrix.is_clean)
        self.assertEqual(matrix.rows(), ())

    def test_disjoint_batch_is_clean(self) -> None:
        matrix = build_overlap_matrix(
            [
                GradedPacket("b", ["src/b.py", "tests/test_b.py"]),
                GradedPacket("a", ["src/a.py", "tests/test_a.py"]),
                GradedPacket("c", ["docs/*.md"]),
            ]
        )
        self.assertTrue(matrix.is_clean)
        self.assertEqual(matrix.packet_ids, ("a", "b", "c"))
        self.assertEqual(matrix.rows(), ((0, 0, 0), (0, 0, 0), (0, 0, 0)))

    def test_reports_identical_prefix_and_glob_conflicts(self) -> None:
        matrix = build_overlap_matrix(
            [
                GradedPacket("a", ["src/pkg", "README.md"]),
                GradedPacket("b", ["src/pkg/mod.py"]),
                GradedPacket("c", ["README.md", "docs"]),
                GradedPacket("d", ["src/**/*.py"]),
            ]
        )
        self.assertFalse(matrix.is_clean)
        self.assertEqual(
            matrix.conflicts,
            (
                WriteConflict("a", "README.md", "c", "README.md", PUBLIC_REPO),
                WriteConflict("a", "src/pkg", "b", "src/pkg/mod.py", PUBLIC_REPO),
                WriteConflict("a", "src/pkg", "d", "src/**/*.py", PUBLIC_REPO),
                WriteConflict("b", "src/pkg/mod.py", "d", "src/**/*.py", PUBLIC_REPO),
            ),
        )
        self.assertEqual(
            matrix.rows(),
            (
                (0, 1, 1, 1),
                (1, 0, 0, 1),
                (1, 0, 0, 0),
                (1, 1, 0, 0),
            ),
        )

    def test_counts_every_conflicting_path_pair(self) -> None:
        matrix = build_overlap_matrix(
            [
                GradedPacket("a", ["src/x.py", "src/y.py"]),
                GradedPacket("b", ["src"]),
            ]
        )
        self.assertEqual(matrix.count("a", "b"), 2)
        self.assertEqual(matrix.count("b", "a"), 2)

    def test_root_conflicts_with_everything_in_same_repo(self) -> None:
        matrix = build_overlap_matrix(
            [GradedPacket("root", ["."]), GradedPacket("leaf", ["deep/file.txt"])]
        )
        self.assertEqual(matrix.count("root", "leaf"), 1)

    def test_public_and_private_repo_packets_never_conflict(self) -> None:
        matrix = build_overlap_matrix(
            [
                GradedPacket("pub", ["src"], PUBLIC_REPO),
                GradedPacket("priv", ["src"], PRIVATE_REPO),
                GradedPacket("priv2", ["src/a.py"], PRIVATE_REPO),
            ]
        )
        self.assertEqual(
            matrix.conflicts,
            (WriteConflict("priv", "src", "priv2", "src/a.py", PRIVATE_REPO),),
        )
        self.assertEqual(matrix.count("pub", "priv"), 0)

    def test_result_is_independent_of_input_order(self) -> None:
        packets = [
            GradedPacket("a", ["src/pkg"]),
            GradedPacket("b", ["src/pkg/x.py", "docs"]),
            GradedPacket("c", ["docs/guide.md"]),
        ]
        expected = build_overlap_matrix(packets)
        for permutation in itertools.permutations(packets):
            with self.subTest(order=[p.packet_id for p in permutation]):
                self.assertEqual(build_overlap_matrix(permutation), expected)

    def test_accepts_generator_input(self) -> None:
        matrix = build_overlap_matrix(GradedPacket(i, [i]) for i in ("x", "y"))
        self.assertEqual(matrix.packet_ids, ("x", "y"))

    def test_rejects_duplicate_packet_ids(self) -> None:
        with self.assertRaises(OverlapMatrixError):
            build_overlap_matrix([GradedPacket("a", ["x"]), GradedPacket("a", ["y"])])

    def test_rejects_non_packet_items(self) -> None:
        for bad in ({"packet_id": "a", "allowed_paths": ["x"]}, "a", None):
            with self.subTest(bad=bad), self.assertRaises(OverlapMatrixError):
                build_overlap_matrix([GradedPacket("ok", ["x"]), bad])  # type: ignore[list-item]


class TestOverlapMatrixViews(unittest.TestCase):
    def setUp(self) -> None:
        self.matrix = build_overlap_matrix(
            [
                GradedPacket("alpha", ["src/pkg"]),
                GradedPacket("b", ["src/pkg/mod.py"]),
                GradedPacket("c", ["docs"]),
            ]
        )

    def test_count_diagonal_is_zero(self) -> None:
        self.assertEqual(self.matrix.count("alpha", "alpha"), 0)

    def test_count_rejects_unknown_packet(self) -> None:
        with self.assertRaises(OverlapMatrixError):
            self.matrix.count("alpha", "missing")

    def test_render_is_aligned_table(self) -> None:
        self.assertEqual(
            self.matrix.render(),
            "\n".join(
                [
                    "packet  alpha  b  c",
                    "alpha   -      1  0",
                    "b       1      -  0",
                    "c       0      0  -",
                ]
            ),
        )

    def test_render_empty_matrix(self) -> None:
        self.assertEqual(build_overlap_matrix([]).render(), "packet")

    def test_to_dict_is_json_serializable(self) -> None:
        data = self.matrix.to_dict()
        self.assertEqual(json.loads(json.dumps(data)), data)
        self.assertEqual(
            data,
            {
                "clean": False,
                "packets": ["alpha", "b", "c"],
                "matrix": [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
                "conflicts": [
                    {
                        "packet_a": "alpha",
                        "path_a": "src/pkg",
                        "packet_b": "b",
                        "path_b": "src/pkg/mod.py",
                        "repo": PUBLIC_REPO,
                    }
                ],
            },
        )


class TestAssertNoConflicts(unittest.TestCase):
    def test_returns_clean_matrix(self) -> None:
        matrix = assert_no_conflicts(
            [GradedPacket("a", ["src/a.py"]), GradedPacket("b", ["src/b.py"])]
        )
        self.assertTrue(matrix.is_clean)

    def test_raises_with_conflict_details(self) -> None:
        with self.assertRaises(ConflictingWriteTargetsError) as ctx:
            assert_no_conflicts(
                [GradedPacket("a", ["src"]), GradedPacket("b", ["src/b.py"])]
            )
        error = ctx.exception
        self.assertIsInstance(error, OverlapMatrixError)
        self.assertEqual(len(error.matrix.conflicts), 1)
        self.assertEqual(
            str(error),
            "1 conflicting write target(s) in Graded batch:\n"
            "  a:src <-> b:src/b.py (public repo)",
        )


if __name__ == "__main__":
    unittest.main()
