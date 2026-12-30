import hashlib
import os
import sys

import pytest

from repo_ready.d30a_digest_index_160 import (
    MAX_SIZE,
    MODE_EXECUTABLE,
    MODE_FILE,
    MODE_SYMLINK,
    DigestIndexError,
    FileChange,
    FileRecord,
    IndexDiff,
    build_index,
    diff_indexes,
    digest_bytes,
    index_digest,
    index_directory,
    is_ignored,
    parse_index,
    render_index,
    validate_path,
    validate_pattern,
)

SHA_A = hashlib.sha256(b"a").hexdigest()
SHA_B = hashlib.sha256(b"b").hexdigest()
SHA_C = hashlib.sha256(b"c").hexdigest()


def rec(path, sha=SHA_A, size=1, mode=MODE_FILE):
    return FileRecord(path, sha, size, mode)


class TestFileRecord:
    def test_valid_record_and_boundaries(self):
        assert rec("a.txt").mode == MODE_FILE
        assert rec("a", size=0).size == 0
        assert rec("a", size=MAX_SIZE).size == MAX_SIZE
        assert rec("x" * 4096).path == "x" * 4096
        for mode in (MODE_FILE, MODE_EXECUTABLE, MODE_SYMLINK):
            assert rec("a", mode=mode).mode == mode

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"path": 1},
            {"path": ""},
            {"path": "x" * 4097},
            {"path": "/abs"},
            {"path": "a//b"},
            {"path": "a/"},
            {"path": "./a"},
            {"path": "a/../b"},
            {"path": ".."},
            {"path": "a\\b"},
            {"path": "a\nb"},
            {"path": "a\tb"},
            {"path": "a\x7fb"},
            {"path": "a\udcffb"},
            {"sha": SHA_A.upper()},
            {"sha": SHA_A[:-1]},
            {"sha": SHA_A + "0"},
            {"sha": SHA_A + "\n"},
            {"sha": None},
            {"size": -1},
            {"size": MAX_SIZE + 1},
            {"size": True},
            {"size": 1.0},
            {"size": "1"},
            {"mode": 0o644},
            {"mode": 0o100600},
            {"mode": True},
            {"mode": "100644"},
        ],
    )
    def test_rejects_invalid_fields(self, kwargs):
        with pytest.raises(DigestIndexError):
            rec(kwargs.pop("path", "a"), **kwargs)

    def test_from_mapping(self):
        raw = {"path": "a", "sha256": SHA_A, "size": 1, "mode": MODE_EXECUTABLE}
        assert FileRecord.from_mapping(raw) == rec("a", mode=MODE_EXECUTABLE)

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            ["a", SHA_A, 1, MODE_FILE],
            {"path": "a", "sha256": SHA_A, "size": 1},
            {"path": "a", "sha256": SHA_A, "size": 1, "mode": MODE_FILE, "extra": 1},
            {"path": "a", "sha256": SHA_A, "size": 1, "mode": MODE_FILE, 3: 1},
            {"path": "a", "sha256": "zz", "size": 1, "mode": MODE_FILE},
        ],
    )
    def test_from_mapping_rejects_malformed(self, raw):
        with pytest.raises(DigestIndexError):
            FileRecord.from_mapping(raw)


class TestValidators:
    def test_validate_path_returns_value(self):
        assert validate_path("src/a b.py") == "src/a b.py"

    @pytest.mark.parametrize("pattern", ["", " *.py", "*.py ", "a\nb", "a\\b", "/a", "a/", "a//b", 3, None])
    def test_rejects_bad_patterns(self, pattern):
        with pytest.raises(DigestIndexError):
            validate_pattern(pattern)

    def test_is_ignored_semantics(self):
        assert is_ignored("pkg/__pycache__/m.pyc", ["__pycache__"])
        assert is_ignored("deep/x.pyc", ["*.pyc"])
        assert is_ignored("build/out/a.o", ["build/*"])
        assert not is_ignored("src/build/a.o", ["build/*"])
        assert not is_ignored("a.py", [])
        assert not is_ignored("A.PYC", ["*.pyc"])

    def test_is_ignored_rejects_string_ignore(self):
        with pytest.raises(DigestIndexError):
            is_ignored("a.py", "*.py")
        with pytest.raises(DigestIndexError):
            is_ignored("/a.py", [])


class TestBuildIndex:
    def test_empty(self):
        assert build_index([]) == ()
        assert build_index(iter(())) == ()

    def test_sorts_and_mixes_inputs(self):
        raw = {"path": "a", "sha256": SHA_B, "size": 1, "mode": MODE_FILE}
        index = build_index([rec("c"), raw, rec("b/x")])
        assert [r.path for r in index] == ["a", "b/x", "c"]
        assert build_index(reversed(index)) == index

    def test_ignore(self):
        index = build_index([rec("a.py"), rec("a.pyc"), rec("node_modules/x.js")], ignore=["*.pyc", "node_modules"])
        assert [r.path for r in index] == ["a.py"]

    def test_rejects_duplicates_even_if_ignored(self):
        with pytest.raises(DigestIndexError, match="duplicate"):
            build_index([rec("a"), rec("a", sha=SHA_B)])
        with pytest.raises(DigestIndexError, match="duplicate"):
            build_index([rec("a.pyc"), rec("a.pyc")], ignore=["*.pyc"])

    @pytest.mark.parametrize("records", [None, "a", b"a", {"path": "a"}, [None], [("a", SHA_A, 1, MODE_FILE)]])
    def test_rejects_bad_records(self, records):
        with pytest.raises(DigestIndexError):
            build_index(records)

    @pytest.mark.parametrize("ignore", ["*.py", None, [""], ["ok", 1]])
    def test_rejects_bad_ignore(self, ignore):
        with pytest.raises(DigestIndexError):
            build_index([], ignore=ignore)


class TestCanonicalText:
    def test_render_and_parse_round_trip(self):
        index = build_index([rec("b c", sha=SHA_B, size=7, mode=MODE_EXECUTABLE), rec("a", size=0)])
        text = render_index(index)
        assert text == f"100644 {SHA_A} 0\ta\n100755 {SHA_B} 7\tb c\n"
        assert parse_index(text) == index

    def test_empty(self):
        assert render_index([]) == ""
        assert parse_index("") == ()
        assert index_digest([]) == hashlib.sha256(b"").hexdigest()

    def test_index_digest_is_order_independent(self):
        records = [rec("a"), rec("b", sha=SHA_B)]
        assert index_digest(records) == index_digest(list(reversed(records)))
        assert index_digest(records) == hashlib.sha256(render_index(records).encode()).hexdigest()
        assert index_digest(records) != index_digest([rec("a"), rec("b", sha=SHA_C)])

    def test_render_rejects_non_records(self):
        with pytest.raises(DigestIndexError):
            render_index([{"path": "a", "sha256": SHA_A, "size": 1, "mode": MODE_FILE}])
        with pytest.raises(DigestIndexError):
            render_index([rec("a"), rec("a")])

    def test_parse_accepts_max_size(self):
        assert parse_index(f"100644 {SHA_A} {MAX_SIZE}\ta\n")[0].size == MAX_SIZE

    @pytest.mark.parametrize(
        "text",
        [
            f"100644 {SHA_A} 1\ta",
            f"100644 {SHA_A} 1\ta\n\n",
            f"\n100644 {SHA_A} 1\ta\n",
            f"100644 {SHA_A} 1\ta\r\n",
            f"100644 {SHA_A} 1 a\n",
            f"100644  {SHA_A} 1\ta\n",
            f"100644 {SHA_A.upper()} 1\ta\n",
            f"100644 {SHA_A} 01\ta\n",
            f"100644 {SHA_A} -1\ta\n",
            f"100644 {SHA_A} {MAX_SIZE + 1}\ta\n",
            f"100644 {SHA_A} {'9' * 5000}\ta\n",
            f"000644 {SHA_A} 1\ta\n",
            f"100600 {SHA_A} 1\ta\n",
            f"10644 {SHA_A} 1\ta\n",
            f"100644 {SHA_A} 1\t\n",
            f"100644 {SHA_A} 1\t/a\n",
            f"100644 {SHA_A} 1\ta/../b\n",
            f"100644 {SHA_A} 1\ta\tb\n",
            f"100644 {SHA_A} 1\tb\n100644 {SHA_A} 1\ta\n",
            f"100644 {SHA_A} 1\ta\n100644 {SHA_B} 1\ta\n",
        ],
    )
    def test_parse_rejects_malformed(self, text):
        with pytest.raises(DigestIndexError):
            parse_index(text)

    def test_parse_rejects_non_string(self):
        with pytest.raises(DigestIndexError):
            parse_index(b"")


class TestDiffIndexes:
    def test_identical_and_empty(self):
        assert diff_indexes([], []) == IndexDiff()
        assert diff_indexes([], []).is_empty
        index = [rec("a"), rec("b", sha=SHA_B)]
        assert diff_indexes(index, list(reversed(index))).is_empty

    def test_added_removed_modified_mode_changed(self):
        old = [rec("keep"), rec("gone", sha=SHA_B), rec("edit"), rec("chmod"), rec("both")]
        new = [
            rec("keep"),
            rec("new", sha=SHA_C),
            rec("edit", sha=SHA_B),
            rec("chmod", mode=MODE_EXECUTABLE),
            rec("both", sha=SHA_C, mode=MODE_EXECUTABLE),
        ]
        diff = diff_indexes(old, new)
        assert [r.path for r in diff.added] == ["new"]
        assert [r.path for r in diff.removed] == ["gone"]
        assert [c.new.path for c in diff.modified] == ["both", "edit"]
        assert diff.modified[0].content_changed and diff.modified[0].mode_changed
        assert not diff.modified[1].mode_changed
        assert diff.mode_changed == (FileChange(rec("chmod"), rec("chmod", mode=MODE_EXECUTABLE)),)
        assert diff.renamed == ()
        assert not diff.is_empty

    def test_size_change_counts_as_modified(self):
        diff = diff_indexes([rec("a", size=1)], [rec("a", size=2)])
        assert len(diff.modified) == 1

    def test_rename_pairing(self):
        old = [rec("old.py", sha=SHA_B, mode=MODE_FILE)]
        new = [rec("new.py", sha=SHA_B, mode=MODE_EXECUTABLE)]
        diff = diff_indexes(old, new)
        assert diff.added == diff.removed == ()
        assert diff.renamed == (FileChange(old[0], new[0]),)
        assert diff.renamed[0].mode_changed and not diff.renamed[0].content_changed

    def test_rename_requires_same_size(self):
        diff = diff_indexes([rec("a", size=1)], [rec("b", size=2)])
        assert diff.renamed == ()
        assert len(diff.added) == len(diff.removed) == 1

    def test_duplicate_digests_pair_in_path_order(self):
        old = [rec("z1"), rec("a1"), rec("m1")]
        new = [rec("b2"), rec("y2")]
        diff = diff_indexes(old, new)
        assert [(c.old.path, c.new.path) for c in diff.renamed] == [("a1", "b2"), ("m1", "y2")]
        assert [r.path for r in diff.removed] == ["z1"]
        assert diff.added == ()
        assert diff_indexes(list(reversed(old)), list(reversed(new))) == diff

    def test_detect_renames_disabled(self):
        diff = diff_indexes([rec("a")], [rec("b")], detect_renames=False)
        assert diff.renamed == ()
        assert [r.path for r in diff.added] == ["b"]
        assert [r.path for r in diff.removed] == ["a"]

    @pytest.mark.parametrize(
        ("old", "new", "kwargs"),
        [
            (None, [], {}),
            ([], "abc", {}),
            ([{"path": "a"}], [], {}),
            ([rec("a"), rec("a")], [], {}),
            ([], [], {"detect_renames": 1}),
        ],
    )
    def test_rejects_invalid(self, old, new, kwargs):
        with pytest.raises(DigestIndexError):
            diff_indexes(old, new, **kwargs)


class TestDigestBytes:
    def test_digest(self):
        assert digest_bytes(b"") == hashlib.sha256(b"").hexdigest()
        assert digest_bytes(bytearray(b"a")) == SHA_A

    def test_rejects_text(self):
        with pytest.raises(DigestIndexError):
            digest_bytes("a")


class TestIndexDirectory:
    def test_indexes_tree_with_ignores(self, tmp_path):
        (tmp_path / "src").mkdir()
        (tmp_path / "src" / "a.py").write_bytes(b"a")
        (tmp_path / "empty.txt").write_bytes(b"")
        (tmp_path / "src" / "a.pyc").write_bytes(b"junk")
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "HEAD").write_bytes(b"ref")
        index = index_directory(tmp_path, ignore=["*.pyc", ".git"])
        assert index == (
            FileRecord("empty.txt", hashlib.sha256(b"").hexdigest(), 0, MODE_FILE),
            FileRecord("src/a.py", SHA_A, 1, MODE_FILE),
        )

    @pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and symlinks")
    def test_modes_and_symlinks(self, tmp_path):
        tool = tmp_path / "tool.sh"
        tool.write_bytes(b"b")
        tool.chmod(0o755)
        (tmp_path / "sub").mkdir()
        os.symlink("tool.sh", tmp_path / "link")
        os.symlink("sub", tmp_path / "dirlink")
        index = {r.path: r for r in index_directory(tmp_path)}
        assert index["tool.sh"] == FileRecord("tool.sh", SHA_B, 1, MODE_EXECUTABLE)
        assert index["link"] == FileRecord("link", hashlib.sha256(b"tool.sh").hexdigest(), 7, MODE_SYMLINK)
        assert index["dirlink"].mode == MODE_SYMLINK
        assert sorted(index) == ["dirlink", "link", "tool.sh"]

    def test_empty_directory(self, tmp_path):
        assert index_directory(tmp_path) == ()

    def test_rejects_missing_root(self, tmp_path):
        with pytest.raises(DigestIndexError):
            index_directory(tmp_path / "missing")
        (tmp_path / "f").write_bytes(b"")
        with pytest.raises(DigestIndexError):
            index_directory(tmp_path / "f")
