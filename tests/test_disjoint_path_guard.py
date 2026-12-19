import dataclasses
import itertools
import unittest

from repo_ready.disjoint_path_guard import (
    PathCollision,
    PathCollisionError,
    PathGuardError,
    WorkPacket,
    assert_disjoint,
    find_collisions,
    normalize_path,
    paths_overlap,
)


class TestNormalizePath(unittest.TestCase):
    def test_normalizes_separators_dots_and_slashes(self) -> None:
        self.assertEqual(normalize_path("./src//pkg/"), "src/pkg")
        self.assertEqual(normalize_path("src\\pkg\\a.py"), "src/pkg/a.py")
        self.assertEqual(normalize_path("  docs/./x  "), "docs/x")

    def test_root_spellings_become_dot(self) -> None:
        for root in (".", "./", "./."):
            self.assertEqual(normalize_path(root), ".")

    def test_rejects_invalid_paths(self) -> None:
        for bad in ("", "   ", "/etc", "\\abs", "C:\\x", "../x", "src/../../x"):
            with self.subTest(bad=bad), self.assertRaises(PathGuardError):
                normalize_path(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(PathGuardError):
            normalize_path(None)  # type: ignore[arg-type]


class TestWorkPacket(unittest.TestCase):
    def test_normalizes_sorts_and_dedupes(self) -> None:
        packet = WorkPacket("p", ["src/b/", "src\\a", "./src/a"])
        self.assertEqual(packet.allowed_paths, ("src/a", "src/b"))

    def test_defaults_to_no_paths(self) -> None:
        self.assertEqual(WorkPacket("p").allowed_paths, ())

    def test_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            WorkPacket("p").packet_id = "q"  # type: ignore[misc]

    def test_rejects_bad_fields(self) -> None:
        for kwargs in (
            {"packet_id": ""},
            {"packet_id": "  "},
            {"packet_id": 3},
            {"packet_id": "p", "allowed_paths": "src"},
            {"packet_id": "p", "allowed_paths": 5},
            {"packet_id": "p", "allowed_paths": ["../x"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(PathGuardError):
                WorkPacket(**kwargs)


class TestPathsOverlap(unittest.TestCase):
    def assertOverlap(self, a: str, b: str, expected: bool) -> None:
        with self.subTest(a=a, b=b):
            self.assertIs(paths_overlap(a, b), expected)
            self.assertIs(paths_overlap(b, a), expected)

    def test_literal_paths(self) -> None:
        self.assertOverlap("src/a.py", "src/a.py", True)
        self.assertOverlap("src", "src/a.py", True)
        self.assertOverlap("src/", "./src/pkg/deep", True)
        self.assertOverlap("src/a", "src/ab", False)
        self.assertOverlap("src/a", "tests/a", False)
        self.assertOverlap("docs", "doc", False)

    def test_root_overlaps_everything(self) -> None:
        self.assertOverlap(".", "src/a.py", True)
        self.assertOverlap(".", "*.md", True)

    def test_single_star_globs(self) -> None:
        self.assertOverlap("src/*.py", "src/a.py", True)
        self.assertOverlap("src/*.py", "src/a.txt", False)
        self.assertOverlap("src/*.py", "src/pkg/a.py", False)
        self.assertOverlap("src/*", "src/pkg/a.py", True)
        self.assertOverlap("*.md", "README.md", True)
        self.assertOverlap("*.md", "src/README.md", False)

    def test_glob_against_directory_prefix(self) -> None:
        self.assertOverlap("src/*.py", "src", True)
        self.assertOverlap("src/pkg*", "src/pkg_a/mod.py", True)
        self.assertOverlap("src/pkg*", "src/other", False)

    def test_recursive_globs(self) -> None:
        self.assertOverlap("src/**", "src", True)
        self.assertOverlap("src/**/*.py", "src/a/b/c.py", True)
        self.assertOverlap("src/**/*.py", "src/c.py", True)
        self.assertOverlap("src/**/*.py", "tests/a/b/c.py", False)
        self.assertOverlap("**/test_*.py", "tests/test_x.py", True)
        self.assertOverlap("src/**", "tests/**", False)

    def test_entries_cover_their_subtree(self) -> None:
        # "c.txt" may be a directory holding .py files, so this is a collision.
        self.assertOverlap("src/**/*.py", "src/a/b/c.txt", True)
        self.assertOverlap("**/*.py", "**/*.md", True)

    def test_glob_against_glob(self) -> None:
        self.assertOverlap("src/*.py", "src/a*", True)
        self.assertOverlap("src/*.py", "src/*.md", False)
        self.assertOverlap("src/a*", "src/b*", False)
        self.assertOverlap("src/a?", "src/a[bc]", True)
        self.assertOverlap("src/*.py", "tests/*.md", False)
        self.assertOverlap("**/*.py", "docs/**", True)

    def test_character_classes(self) -> None:
        self.assertOverlap("src/[ab].py", "src/a.py", True)
        self.assertOverlap("src/[ab].py", "src/c.py", False)

    def test_invalid_input_raises(self) -> None:
        with self.assertRaises(PathGuardError):
            paths_overlap("/abs", "src")
        with self.assertRaises(PathGuardError):
            paths_overlap("src", "../up")


class TestFindCollisions(unittest.TestCase):
    def test_disjoint_packets_have_no_collisions(self) -> None:
        packets = [
            WorkPacket("api", ["src/api", "tests/test_api.py"]),
            WorkPacket("cli", ["src/cli.py", "tests/test_cli.py"]),
            WorkPacket("docs", ["docs/*.md"]),
        ]
        self.assertEqual(find_collisions(packets), ())
        assert_disjoint(packets)

    def test_empty_inputs(self) -> None:
        self.assertEqual(find_collisions([]), ())
        self.assertEqual(find_collisions([WorkPacket("a"), WorkPacket("b")]), ())
        assert_disjoint([WorkPacket("solo", ["."])])

    def test_paths_within_one_packet_may_overlap(self) -> None:
        packet = WorkPacket("a", ["src", "src/a.py", "src/**/*.py"])
        self.assertEqual(find_collisions([packet, WorkPacket("b", ["docs"])]), ())

    def test_reports_kinds(self) -> None:
        packets = [
            WorkPacket("b", ["src/pkg/mod.py", "docs/*.md", "README.md"]),
            WorkPacket("a", ["src/pkg", "docs/index.md", "README.md"]),
        ]
        self.assertEqual(
            find_collisions(packets),
            (
                PathCollision("a", "README.md", "b", "README.md", "identical"),
                PathCollision("a", "docs/index.md", "b", "docs/*.md", "glob"),
                PathCollision("a", "src/pkg", "b", "src/pkg/mod.py", "prefix"),
            ),
        )

    def test_reports_every_colliding_pair(self) -> None:
        packets = [
            WorkPacket("a", ["src"]),
            WorkPacket("b", ["src/x.py"]),
            WorkPacket("c", ["src/y.py"]),
        ]
        pairs = [(c.packet_a, c.packet_b) for c in find_collisions(packets)]
        self.assertEqual(pairs, [("a", "b"), ("a", "c")])

    def test_result_is_independent_of_input_order(self) -> None:
        packets = [
            WorkPacket("a", ["src/**/*.py", "docs"]),
            WorkPacket("b", ["src/core/x.py", "docs/guide.md"]),
            WorkPacket("c", ["."]),
        ]
        expected = find_collisions(packets)
        self.assertEqual(len(expected), 6)
        for perm in itertools.permutations(packets):
            self.assertEqual(find_collisions(perm), expected)

    def test_accepts_generator(self) -> None:
        packets = (WorkPacket(name, [name]) for name in ("x", "y"))
        self.assertEqual(find_collisions(packets), ())

    def test_rejects_duplicate_ids_and_wrong_types(self) -> None:
        with self.assertRaises(PathGuardError):
            find_collisions([WorkPacket("a", ["x"]), WorkPacket("a", ["y"])])
        with self.assertRaises(PathGuardError):
            find_collisions([("a", ["x"])])  # type: ignore[list-item]


class TestAssertDisjoint(unittest.TestCase):
    def test_raises_with_collisions_and_readable_message(self) -> None:
        packets = [WorkPacket("a", ["src/"]), WorkPacket("b", ["src/*.py"])]
        with self.assertRaises(PathCollisionError) as ctx:
            assert_disjoint(packets)
        error = ctx.exception
        self.assertIsInstance(error, PathGuardError)
        self.assertEqual(
            error.collisions, (PathCollision("a", "src", "b", "src/*.py", "glob"),)
        )
        self.assertIn("1 path collision(s)", str(error))
        self.assertIn("a:src <-> b:src/*.py (glob)", str(error))


if __name__ == "__main__":
    unittest.main()
