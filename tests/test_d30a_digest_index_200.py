import hashlib
import unittest

from repo_ready.d30a_digest_index_200 import (
    MAX_SIZE,
    MODE_EXECUTABLE,
    MODE_FILE,
    MODE_SYMLINK,
    Change,
    DigestIndex,
    DigestIndexError,
    IndexEntry,
    Rename,
    build_index,
    diff_indexes,
    entry_from_bytes,
    is_ignored,
    parse_index,
    render_index,
)

D_A = "a" * 64
D_B = "b" * 64
D_C = "c" * 64


def record(path: str, digest: str = D_A, size: int = 1, mode: int = MODE_FILE) -> dict:
    return {"path": path, "digest": digest, "size": size, "mode": mode}


class TestIndexEntry(unittest.TestCase):
    def test_entry_from_bytes_hashes_content(self) -> None:
        entry = entry_from_bytes("src/a.py", b"hello", MODE_EXECUTABLE)
        self.assertEqual(entry.digest, hashlib.sha256(b"hello").hexdigest())
        self.assertEqual((entry.path, entry.size, entry.mode), ("src/a.py", 5, MODE_EXECUTABLE))

    def test_empty_content_and_boundary_sizes(self) -> None:
        empty = entry_from_bytes("empty", bytearray())
        self.assertEqual(empty.size, 0)
        self.assertEqual(empty.digest, hashlib.sha256(b"").hexdigest())
        self.assertEqual(IndexEntry("big", D_A, MAX_SIZE).size, MAX_SIZE)

    def test_rejects_bad_paths(self) -> None:
        bad = [
            "",
            "/abs",
            "a//b",
            "a/",
            "./a",
            "a/../b",
            "..",
            "a\\b",
            "a\nb",
            "a\tb",
            "a\x85b",
            "a\N{LINE SEPARATOR}b",
            "x" * 4097,
            3,
            None,
        ]
        for path in bad:
            with self.subTest(path=path), self.assertRaises(DigestIndexError):
                IndexEntry(path, D_A, 1)

    def test_rejects_bad_digests_sizes_and_modes(self) -> None:
        cases = [
            {"digest": "A" * 64},
            {"digest": "a" * 63},
            {"digest": "a" * 65},
            {"digest": "a" * 64 + "\n"},
            {"digest": "g" * 64},
            {"digest": None},
            {"size": -1},
            {"size": MAX_SIZE + 1},
            {"size": True},
            {"size": 1.0},
            {"size": "1"},
            {"mode": 0o644},
            {"mode": 0o100600},
            {"mode": True},
            {"mode": "100644"},
        ]
        for overrides in cases:
            kwargs = {"path": "a", "digest": D_A, "size": 1, "mode": MODE_FILE, **overrides}
            with self.subTest(overrides=overrides), self.assertRaises(DigestIndexError):
                IndexEntry(**kwargs)

    def test_entry_from_bytes_rejects_non_bytes(self) -> None:
        for data in ("text", None, [1, 2]):
            with self.subTest(data=data), self.assertRaises(DigestIndexError):
                entry_from_bytes("a", data)


class TestIgnore(unittest.TestCase):
    def test_globs_match_segments_and_paths(self) -> None:
        self.assertTrue(is_ignored("pkg/mod.pyc", ["*.pyc"]))
        self.assertTrue(is_ignored("a/build/out.o", ["build"]))
        self.assertTrue(is_ignored("docs/api/x.md", ["docs/api"]))
        self.assertTrue(is_ignored("docs/api/x.md", ["docs/*/x.md"]))
        self.assertFalse(is_ignored("src/api/x.md", ["docs/api"]))
        self.assertFalse(is_ignored("Mod.PYC", ["*.pyc"]))
        self.assertFalse(is_ignored("a.py", []))

    def test_rejects_bad_globs(self) -> None:
        for globs in ([""], [" *.py"], ["*.py\n"], ["/abs"], ["dir/"], ["a//b"], ["a\\b"], [None], "*.py"):
            with self.subTest(globs=globs), self.assertRaises(DigestIndexError):
                is_ignored("a.py", globs)


class TestBuildIndex(unittest.TestCase):
    def test_sorts_and_filters(self) -> None:
        index = build_index(
            [record("b.txt"), record("a/z.pyc"), entry_from_bytes("a/y.py", b"x")],
            ignore=["*.pyc"],
        )
        self.assertEqual(index.paths, ("a/y.py", "b.txt"))
        self.assertEqual(index.get("b.txt"), IndexEntry("b.txt", D_A, 1))
        self.assertIsNone(index.get("a/z.pyc"))

    def test_order_independent(self) -> None:
        records = [record("c"), record("a"), record("b")]
        self.assertEqual(build_index(records), build_index(reversed(records)))

    def test_empty_inputs(self) -> None:
        self.assertEqual(build_index([]), DigestIndex())
        self.assertEqual(build_index([record("a")], ignore=["*"]).entries, ())

    def test_rejects_duplicates_even_when_ignored(self) -> None:
        for ignore in ((), ("a",)):
            with self.subTest(ignore=ignore), self.assertRaises(DigestIndexError):
                build_index([record("a"), record("a", D_B)], ignore=ignore)

    def test_rejects_malformed_records(self) -> None:
        bad = [
            [{"path": "a", "digest": D_A, "size": 1}],
            [{**record("a"), "extra": 1}],
            [record("a", size=-1)],
            [record("../a")],
            [("a", D_A, 1, MODE_FILE)],
            [None],
        ]
        for records in bad:
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)

    def test_rejects_non_iterable_records_and_bad_ignore(self) -> None:
        for records in ("a", b"a", record("a")):
            with self.subTest(records=records), self.assertRaises(DigestIndexError):
                build_index(records)
        with self.assertRaises(DigestIndexError):
            build_index([record("a")], ignore="*.py")

    def test_index_requires_sorted_unique_entries(self) -> None:
        a, b = IndexEntry("a", D_A, 1), IndexEntry("b", D_A, 1)
        for entries in ((b, a), (a, a), [a], ("a",)):
            with self.subTest(entries=entries), self.assertRaises(DigestIndexError):
                DigestIndex(entries)


class TestSerialization(unittest.TestCase):
    def test_round_trip(self) -> None:
        index = build_index([record("b c.txt", D_B, 0, MODE_SYMLINK), record("a", D_A, 12, MODE_EXECUTABLE)])
        text = render_index(index)
        self.assertEqual(text, f"{D_A}  100755  12  a\n{D_B}  120000  0  b c.txt\n")
        self.assertEqual(parse_index(text), index)

    def test_empty_index(self) -> None:
        self.assertEqual(render_index(DigestIndex()), "")
        self.assertEqual(parse_index(""), DigestIndex())

    def test_rejects_malformed_text(self) -> None:
        line = f"{D_A}  100644  1  a"
        bad = [
            line,
            line + "\n\n",
            "\n",
            line + "\r\n",
            f"{D_A} 100644  1  a\n",
            f"{D_A}  100644  01  a\n",
            f"{D_A}  100644  -1  a\n",
            f"{D_A}  100644  \N{ARABIC-INDIC DIGIT ONE}  a\n",
            f"{D_A}  100644  {MAX_SIZE + 1}  a\n",
            f"{D_A}  100600  1  a\n",
            f"{D_A.upper()}  100644  1  a\n",
            f"{D_A}  100644  1  \n",
            f"{D_A}  100644  1  /a\n",
            f"{D_A}  100644  1  b\n{line}\n",
            f"{line}\n{line}\n",
        ]
        for text in bad:
            with self.subTest(text=text), self.assertRaises(DigestIndexError):
                parse_index(text)

    def test_rejects_wrong_types(self) -> None:
        with self.assertRaises(DigestIndexError):
            parse_index(b"")
        with self.assertRaises(DigestIndexError):
            render_index([])


class TestDiffIndexes(unittest.TestCase):
    def test_classifies_changes(self) -> None:
        old = build_index([record("keep"), record("edit", D_B), record("chmod", D_C), record("gone", D_C, 9)])
        new = build_index(
            [
                record("keep"),
                record("edit", D_C),
                record("chmod", D_C, mode=MODE_EXECUTABLE),
                record("new", D_B, 2),
            ]
        )
        diff = diff_indexes(old, new)
        self.assertEqual(diff.added, (new.get("new"),))
        self.assertEqual(diff.removed, (old.get("gone"),))
        self.assertEqual(diff.modified, (Change("edit", old.get("edit"), new.get("edit")),))
        self.assertEqual(diff.mode_changed, (Change("chmod", old.get("chmod"), new.get("chmod")),))
        self.assertEqual(diff.renamed, ())
        self.assertFalse(diff.is_empty)

    def test_content_and_mode_change_is_modified(self) -> None:
        old = build_index([record("a")])
        new = build_index([record("a", D_B, mode=MODE_EXECUTABLE)])
        diff = diff_indexes(old, new)
        self.assertEqual(len(diff.modified), 1)
        self.assertEqual(diff.mode_changed, ())

    def test_rename_pairing_is_deterministic(self) -> None:
        old = build_index([record("old2"), record("old1"), record("old3"), record("solo", D_B)])
        new = build_index([record("new2", mode=MODE_EXECUTABLE), record("new1"), record("other", D_B, 2)])
        diff = diff_indexes(old, new)
        self.assertEqual(
            diff.renamed,
            (Rename(old.get("old1"), new.get("new1")), Rename(old.get("old2"), new.get("new2"))),
        )
        self.assertFalse(diff.renamed[0].mode_changed)
        self.assertTrue(diff.renamed[1].mode_changed)
        self.assertEqual(diff.removed, (old.get("old3"), old.get("solo")))
        self.assertEqual(diff.added, (new.get("other"),))
        self.assertEqual(diff, diff_indexes(old, new))

    def test_empty_and_identical(self) -> None:
        self.assertTrue(diff_indexes(DigestIndex(), DigestIndex()).is_empty)
        index = build_index([record("a")])
        self.assertTrue(diff_indexes(index, index).is_empty)
        self.assertEqual(diff_indexes(DigestIndex(), index).added, index.entries)
        self.assertEqual(diff_indexes(index, DigestIndex()).removed, index.entries)

    def test_rejects_non_index(self) -> None:
        with self.assertRaises(DigestIndexError):
            diff_indexes([], DigestIndex())
        with self.assertRaises(DigestIndexError):
            diff_indexes(DigestIndex(), None)


if __name__ == "__main__":
    unittest.main()
