import hashlib
import os
import tempfile
import unittest
from pathlib import Path

from repo_ready.d28f_digest_index_090 import (
    DigestEntry,
    DigestIndex,
    DigestIndexError,
    IndexDiff,
    RenamePair,
    build_index,
    diff_indexes,
    parse_index,
    render_index,
)

H_A = hashlib.sha256(b"alpha").hexdigest()
H_B = hashlib.sha256(b"beta").hexdigest()
H_C = hashlib.sha256(b"gamma").hexdigest()


def entry(path: str, sha: str = H_A, mode: int = 0o644) -> DigestEntry:
    return DigestEntry(path, sha, mode)


def index(*entries: DigestEntry) -> DigestIndex:
    return DigestIndex(tuple(entries))


class BuildIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel: str, data: bytes, mode: int = 0o644) -> None:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        os.chmod(path, mode)

    def test_empty_directory_gives_empty_index(self) -> None:
        self.assertEqual(build_index(self.root), DigestIndex(()))
        self.assertEqual(len(build_index(self.root)), 0)

    def test_records_digest_mode_and_sorted_posix_paths(self) -> None:
        self.write("z.txt", b"alpha", 0o600)
        self.write("sub/a.txt", b"beta", 0o755)
        built = build_index(str(self.root))
        self.assertEqual(
            built.entries,
            (
                DigestEntry("sub/a.txt", H_B, 0o755),
                DigestEntry("z.txt", H_A, 0o600),
            ),
        )

    def test_empty_file_has_empty_digest(self) -> None:
        self.write("empty", b"")
        built = build_index(self.root)
        self.assertEqual(built.entries[0].sha256, hashlib.sha256(b"").hexdigest())

    def test_large_file_is_hashed_in_chunks(self) -> None:
        data = b"x" * (3 * (1 << 16) + 5)
        self.write("big", data)
        self.assertEqual(
            build_index(self.root).entries[0].sha256,
            hashlib.sha256(data).hexdigest(),
        )

    def test_ignore_matches_basename_and_relative_path(self) -> None:
        self.write("keep.py", b"alpha")
        self.write("junk.pyc", b"beta")
        self.write("build/out.txt", b"gamma")
        built = build_index(self.root, ignore=["*.pyc", "build/*"])
        self.assertEqual([e.path for e in built.entries], ["keep.py"])

    def test_ignore_none_and_empty_list_ignore_nothing(self) -> None:
        self.write("a", b"alpha")
        self.assertEqual(len(build_index(self.root, ignore=None)), 1)
        self.assertEqual(len(build_index(self.root, ignore=[])), 1)
        self.assertEqual(len(build_index(self.root, ignore=())), 1)

    def test_symlinks_are_not_recorded(self) -> None:
        self.write("real", b"alpha")
        os.symlink(self.root / "real", self.root / "link")
        self.assertEqual([e.path for e in build_index(self.root).entries], ["real"])

    def test_missing_root_is_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "missing")

    def test_file_root_is_rejected(self) -> None:
        self.write("f", b"alpha")
        with self.assertRaises(DigestIndexError):
            build_index(self.root / "f")

    def test_root_wrong_type_is_rejected(self) -> None:
        for bad in (None, 3, b"/tmp", ["/tmp"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_index(bad)  # type: ignore[arg-type]

    def test_ignore_wrong_types_are_rejected(self) -> None:
        self.write("a", b"alpha")
        for bad in ("*.py", b"*.py", 5, {"*.py"}, [None], [b"*.py"], [["x"]]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                build_index(self.root, ignore=bad)  # type: ignore[arg-type]

    def test_ignore_invalid_values_are_rejected(self) -> None:
        for bad in ([""], ["a\0b"]):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                build_index(self.root, ignore=bad)


class DigestEntryTests(unittest.TestCase):
    def test_valid_entry(self) -> None:
        e = DigestEntry("a/b.txt", H_A, 0o644)
        self.assertEqual((e.path, e.sha256, e.mode), ("a/b.txt", H_A, 0o644))

    def test_mode_boundaries(self) -> None:
        self.assertEqual(entry("a", mode=0).mode, 0)
        self.assertEqual(entry("a", mode=0o7777).mode, 0o7777)

    def test_mode_out_of_range_is_rejected(self) -> None:
        for bad in (-1, 0o10000, 1 << 200):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                entry("a", mode=bad)

    def test_mode_wrong_type_is_rejected(self) -> None:
        for bad in (True, 0.5, "644", None, 1.0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                entry("a", mode=bad)  # type: ignore[arg-type]

    def test_bad_paths_are_rejected(self) -> None:
        for bad in ("", "/abs", "a//b", "a/./b", "a/../b", "a\\b", "a\nb", "a\x7fb", "a/"):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                entry(bad)

    def test_path_wrong_type_is_rejected(self) -> None:
        for bad in (None, b"a", 1, ["a"], Path("a")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                entry(bad)  # type: ignore[arg-type]

    def test_bad_digests_are_rejected(self) -> None:
        for bad in ("", H_A.upper(), H_A[:-1], H_A + "0", "g" * 64):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                entry("a", sha=bad)

    def test_digest_wrong_type_is_rejected(self) -> None:
        for bad in (None, b"a" * 64, 0, [H_A]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                entry("a", sha=bad)  # type: ignore[arg-type]


class DigestIndexTests(unittest.TestCase):
    def test_entries_are_sorted_by_path(self) -> None:
        idx = DigestIndex([entry("b"), entry("a")])
        self.assertEqual([e.path for e in idx.entries], ["a", "b"])
        self.assertIsInstance(idx.entries, tuple)

    def test_duplicate_paths_are_rejected(self) -> None:
        with self.assertRaises(DigestIndexError):
            index(entry("a"), entry("a", sha=H_B))

    def test_entries_wrong_container_is_rejected(self) -> None:
        for bad in ("a", b"a", None, {entry("a")}, 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_entries_wrong_element_is_rejected(self) -> None:
        for bad in (("a",), ([H_A],), (None,)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                DigestIndex(bad)  # type: ignore[arg-type]

    def test_get(self) -> None:
        idx = index(entry("a"))
        self.assertEqual(idx.get("a"), entry("a"))
        self.assertIsNone(idx.get("missing"))
        with self.assertRaises(TypeError):
            idx.get(None)  # type: ignore[arg-type]
        with self.assertRaises(DigestIndexError):
            idx.get("../a")


class RenderParseTests(unittest.TestCase):
    def test_render_canonical_form(self) -> None:
        idx = index(entry("b.txt", H_B, 0o755), entry("a.txt", H_A, 0o600))
        self.assertEqual(
            render_index(idx),
            f"{H_A}  0600  a.txt\n{H_B}  0755  b.txt\n",
        )

    def test_render_empty_is_empty_string(self) -> None:
        self.assertEqual(render_index(DigestIndex(())), "")

    def test_round_trip(self) -> None:
        idx = index(entry("a b/c d.txt", H_A, 0o4755), entry("z", H_C, 0))
        self.assertEqual(parse_index(render_index(idx)), idx)

    def test_parse_empty_text(self) -> None:
        self.assertEqual(parse_index(""), DigestIndex(()))

    def test_parse_malformed_lines_are_rejected(self) -> None:
        for bad in (
            "garbage\n",
            f"{H_A} 0644 a\n",
            f"{H_A}  064  a\n",
            f"{H_A}  0648  a\n",
            f"{H_A}  0644  \n",
            f"{H_A[:10]}  0644  a\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(DigestIndexError):
                parse_index(bad)

    def test_parse_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_index(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_index(b"")  # type: ignore[arg-type]

    def test_render_wrong_type_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            render_index([entry("a")])  # type: ignore[arg-type]


class DiffTests(unittest.TestCase):
    def test_identical_indexes(self) -> None:
        idx = index(entry("a"), entry("b", H_B))
        d = diff_indexes(idx, idx)
        self.assertTrue(d.identical)
        self.assertEqual(d, IndexDiff((), (), (), (), ()))

    def test_empty_indexes_are_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(()), DigestIndex(())).identical)

    def test_added_and_removed(self) -> None:
        d = diff_indexes(index(entry("gone", H_B)), index(entry("new", H_C)))
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("gone",))
        self.assertFalse(d.identical)

    def test_modified_content(self) -> None:
        d = diff_indexes(index(entry("a", H_A)), index(entry("a", H_B)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ())
        self.assertEqual(d.renamed, ())

    def test_mode_changed_only(self) -> None:
        d = diff_indexes(index(entry("a", mode=0o644)), index(entry("a", mode=0o755)))
        self.assertEqual(d.mode_changed, ("a",))
        self.assertEqual(d.modified, ())
        self.assertFalse(d.identical)

    def test_content_and_mode_changed_reports_both(self) -> None:
        d = diff_indexes(index(entry("a", H_A, 0o644)), index(entry("a", H_B, 0o600)))
        self.assertEqual(d.modified, ("a",))
        self.assertEqual(d.mode_changed, ("a",))

    def test_rename_pairs_same_digest_and_mode(self) -> None:
        d = diff_indexes(index(entry("old.txt")), index(entry("new.txt")))
        self.assertEqual(d.renamed, (RenamePair("old.txt", "new.txt", H_A, 0o644),))
        self.assertEqual(d.added, ())
        self.assertEqual(d.removed, ())

    def test_rename_requires_same_mode(self) -> None:
        d = diff_indexes(index(entry("old", mode=0o644)), index(entry("new", mode=0o755)))
        self.assertEqual(d.renamed, ())
        self.assertEqual(d.added, ("new",))
        self.assertEqual(d.removed, ("old",))

    def test_rename_pairing_is_deterministic_for_duplicates(self) -> None:
        old = index(entry("x1"), entry("x2"))
        new = index(entry("y2"), entry("y1"), entry("y3"))
        d = diff_indexes(old, new)
        self.assertEqual(
            d.renamed,
            (RenamePair("x1", "y1", H_A, 0o644), RenamePair("x2", "y2", H_A, 0o644)),
        )
        self.assertEqual(d.added, ("y3",))
        self.assertEqual(d.removed, ())

    def test_diff_tuples_are_sorted(self) -> None:
        old = index(entry("m", H_A), entry("c", H_B), entry("q", H_C))
        new = index(entry("zz", H_A), entry("d", H_B), entry("b", H_A))
        # Removed/added paths pair in sorted order: m -> b (same digest), c -> d;
        # zz is added because its digest's only removed candidate was already used.
        # q is removed (no added file has its digest).
        d = diff_indexes(old, new)
        self.assertEqual(d.removed, ("q",))
        self.assertEqual(d.added, ("zz",))
        self.assertEqual(
            d.renamed,
            (RenamePair("c", "d", H_B, 0o644), RenamePair("m", "b", H_A, 0o644)),
        )

    def test_diff_wrong_types_are_rejected(self) -> None:
        idx = index(entry("a"))
        with self.assertRaises(TypeError):
            diff_indexes(None, idx)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            diff_indexes(idx, [entry("a")])  # type: ignore[arg-type]


class EndToEndTests(unittest.TestCase):
    def test_build_render_parse_and_diff(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "one.txt").write_bytes(b"alpha")
        first = build_index(root)
        (root / "one.txt").rename(root / "uno.txt")
        second = parse_index(render_index(build_index(root)))
        self.assertEqual(second, build_index(root))
        d = diff_indexes(first, second)
        self.assertEqual([r.new_path for r in d.renamed], ["uno.txt"])


if __name__ == "__main__":
    unittest.main()
