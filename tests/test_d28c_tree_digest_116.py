from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from repo_ready.d28c_tree_digest_116 import (
    FileEntry,
    ManifestDiff,
    TreeDigestError,
    TreeManifest,
    build_manifest,
    diff_manifests,
    parse_manifest,
)

EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write(root: Path, relative: str, data: bytes) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _entry(path: str, data: bytes = b"x") -> FileEntry:
    return FileEntry(path, len(data), _sha(data))


# --- build_manifest -------------------------------------------------------


def test_build_manifest_records_sorted_entries(tmp_path: Path) -> None:
    _write(tmp_path, "b.txt", b"bee")
    _write(tmp_path, "a/z.txt", b"zed")
    _write(tmp_path, "a/b c.txt", b"")

    manifest = build_manifest(tmp_path)

    assert manifest.entries == (
        FileEntry("a/b c.txt", 0, EMPTY_SHA),
        FileEntry("a/z.txt", 3, _sha(b"zed")),
        FileEntry("b.txt", 3, _sha(b"bee")),
    )
    assert manifest.total_size == 6


def test_build_manifest_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    manifest = build_manifest(tmp_path)

    assert manifest.entries == ()
    assert manifest.to_text() == ""
    assert manifest.digest == EMPTY_SHA


def test_build_manifest_accepts_str_root(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"data")

    assert build_manifest(str(tmp_path)) == build_manifest(tmp_path)


def test_build_manifest_hashes_large_file_across_chunks(tmp_path: Path) -> None:
    data = bytes(range(256)) * 800
    _write(tmp_path, "big.bin", data)

    (entry,) = build_manifest(tmp_path).entries

    assert entry == FileEntry("big.bin", len(data), _sha(data))


def test_digest_is_deterministic_and_content_sensitive(tmp_path: Path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    for root in (first, second):
        _write(root, "x/y.txt", b"same")
        _write(root, "z.txt", b"same")

    assert build_manifest(first).digest == build_manifest(second).digest

    _write(second, "z.txt", b"different")
    assert build_manifest(first).digest != build_manifest(second).digest


def test_digest_matches_canonical_text(tmp_path: Path) -> None:
    _write(tmp_path, "a", b"1")

    manifest = build_manifest(tmp_path)

    assert manifest.to_text() == f"{_sha(b'1')} 1 a\n"
    assert manifest.digest == _sha(manifest.to_text().encode("utf-8"))


def test_exclude_matches_files_and_prunes_directories(tmp_path: Path) -> None:
    _write(tmp_path, "keep.py", b"k")
    _write(tmp_path, "skip.pyc", b"s")
    _write(tmp_path, "pkg/deep.pyc", b"s")
    _write(tmp_path, ".git/HEAD", b"ref")
    _write(tmp_path, "build/out.txt", b"o")

    manifest = build_manifest(tmp_path, exclude=["*.pyc", ".git", "build"])

    assert [entry.path for entry in manifest.entries] == ["keep.py"]


def test_exclude_is_case_sensitive(tmp_path: Path) -> None:
    _write(tmp_path, "README.MD", b"r")

    manifest = build_manifest(tmp_path, exclude=("*.md",))

    assert [entry.path for entry in manifest.entries] == ["README.MD"]


def test_exclude_accepts_generator(tmp_path: Path) -> None:
    _write(tmp_path, "a.log", b"l")
    _write(tmp_path, "b.txt", b"t")

    manifest = build_manifest(tmp_path, exclude=(p for p in ["*.log"]))

    assert [entry.path for entry in manifest.entries] == ["b.txt"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_symlinked_file_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "real.txt", b"r")
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")

    with pytest.raises(TreeDigestError, match="symbolic link"):
        build_manifest(tmp_path)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_symlinked_directory_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "loop").symlink_to(tmp_path / "real", target_is_directory=True)

    with pytest.raises(TreeDigestError, match="'sub/loop'"):
        build_manifest(tmp_path)


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_excluded_symlink_is_skipped(tmp_path: Path) -> None:
    _write(tmp_path, "real.txt", b"r")
    (tmp_path / "link.txt").symlink_to(tmp_path / "real.txt")

    manifest = build_manifest(tmp_path, exclude=["link.txt"])

    assert [entry.path for entry in manifest.entries] == ["real.txt"]


@pytest.mark.skipif(not hasattr(os, "symlink"), reason="symlinks unavailable")
def test_symlink_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)

    with pytest.raises(TreeDigestError, match="root must not be a symbolic link"):
        build_manifest(tmp_path / "alias")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="fifos unavailable")
def test_special_file_is_rejected(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "pipe")

    with pytest.raises(TreeDigestError, match="unsupported file type"):
        build_manifest(tmp_path)


def test_missing_root_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(TreeDigestError, match="existing directory"):
        build_manifest(tmp_path / "missing")


def test_file_root_is_rejected(tmp_path: Path) -> None:
    _write(tmp_path, "f", b"")

    with pytest.raises(TreeDigestError, match="existing directory"):
        build_manifest(tmp_path / "f")


@pytest.mark.parametrize("root", [None, 3, b"bytes"])
def test_non_path_root_is_rejected(root: object) -> None:
    with pytest.raises(TreeDigestError, match="root must be a path"):
        build_manifest(root)  # type: ignore[arg-type]


@pytest.mark.parametrize("exclude", ["*.pyc", b"*.pyc", 5, None])
def test_invalid_exclude_container_is_rejected(tmp_path: Path, exclude: object) -> None:
    with pytest.raises(TreeDigestError, match="exclude must be an iterable"):
        build_manifest(tmp_path, exclude=exclude)  # type: ignore[arg-type]


@pytest.mark.parametrize("pattern", ["", None, 7])
def test_invalid_exclude_pattern_is_rejected(tmp_path: Path, pattern: object) -> None:
    with pytest.raises(TreeDigestError, match="non-empty strings"):
        build_manifest(tmp_path, exclude=[pattern])  # type: ignore[list-item]


# --- FileEntry / TreeManifest validation ---------------------------------


@pytest.mark.parametrize(
    "path",
    ["", "/abs", "a//b", "a/", "./a", "a/../b", "..", "a\\b", "a\nb", "a\rb", "a\x00b", "\udcff"],
)
def test_file_entry_rejects_bad_paths(path: str) -> None:
    with pytest.raises(TreeDigestError):
        FileEntry(path, 0, EMPTY_SHA)


def test_file_entry_rejects_non_string_path() -> None:
    with pytest.raises(TreeDigestError, match="non-empty string"):
        FileEntry(1, 0, EMPTY_SHA)  # type: ignore[arg-type]


@pytest.mark.parametrize("size", [-1, True, 1.0, "1", None])
def test_file_entry_rejects_bad_sizes(size: object) -> None:
    with pytest.raises(TreeDigestError, match="size"):
        FileEntry("a", size, EMPTY_SHA)  # type: ignore[arg-type]


@pytest.mark.parametrize("sha256", ["", "0" * 63, "0" * 65, "A" * 64, "g" * 64, None])
def test_file_entry_rejects_bad_digests(sha256: object) -> None:
    with pytest.raises(TreeDigestError, match="sha256"):
        FileEntry("a", 0, sha256)  # type: ignore[arg-type]


def test_file_entry_accepts_boundary_values() -> None:
    entry = FileEntry("é/ü with space", 0, "f" * 64)

    assert entry.to_line() == f"{'f' * 64} 0 é/ü with space"


def test_manifest_sorts_entries_given_in_any_order() -> None:
    entries = [_entry("b"), _entry("a/c"), _entry("a b")]

    manifest = TreeManifest(entries)  # type: ignore[arg-type]

    assert [entry.path for entry in manifest.entries] == ["a b", "a/c", "b"]
    assert isinstance(manifest.entries, tuple)
    assert manifest == TreeManifest(tuple(reversed(entries)))


def test_manifest_rejects_duplicate_paths() -> None:
    with pytest.raises(TreeDigestError, match="duplicate"):
        TreeManifest((_entry("a", b"1"), _entry("a", b"2")))


def test_manifest_rejects_file_used_as_directory() -> None:
    with pytest.raises(TreeDigestError, match="also a directory"):
        TreeManifest((_entry("a"), _entry("a/b/c")))


@pytest.mark.parametrize("entries", ["abc", 5, [("a", 0, EMPTY_SHA)]])
def test_manifest_rejects_malformed_entries(entries: object) -> None:
    with pytest.raises(TreeDigestError, match="entries must be"):
        TreeManifest(entries)  # type: ignore[arg-type]


# --- parse_manifest -------------------------------------------------------


def test_parse_round_trips_built_manifest(tmp_path: Path) -> None:
    _write(tmp_path, "dir/with space.txt", b"spaced")
    _write(tmp_path, "z", b"")

    manifest = build_manifest(tmp_path)

    assert parse_manifest(manifest.to_text()) == manifest


def test_parse_empty_text_returns_empty_manifest() -> None:
    assert parse_manifest("") == TreeManifest()


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (f"{EMPTY_SHA} 0 a", "end with a newline"),
        ("\n", "line 1: expected"),
        (f"{EMPTY_SHA} 0 a\n\n", "line 2: expected"),
        (f"{EMPTY_SHA} 0\n", "line 1: expected"),
        (f"{EMPTY_SHA} 01 a\n", "line 1: size"),
        (f"{EMPTY_SHA} -1 a\n", "line 1: size"),
        (f"{EMPTY_SHA} +1 a\n", "line 1: size"),
        (f"{EMPTY_SHA}  0 a\n", "line 1: size"),
        (f"{EMPTY_SHA.upper()} 0 a\n", "line 1: sha256"),
        (f"{EMPTY_SHA} 0 /a\n", "line 1: entry path must be relative"),
        (f"{EMPTY_SHA} 0 a\r\n", "line 1: entry path contains"),
        (f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} 0 a\n", "duplicate"),
    ],
)
def test_parse_rejects_malformed_records(text: str, message: str) -> None:
    with pytest.raises(TreeDigestError, match=message):
        parse_manifest(text)


def test_parse_rejects_non_string() -> None:
    with pytest.raises(TreeDigestError, match="must be a string"):
        parse_manifest(b"")  # type: ignore[arg-type]


def test_parse_accepts_unsorted_input_and_canonicalizes() -> None:
    text = f"{EMPTY_SHA} 0 b\n{EMPTY_SHA} 0 a\n"

    manifest = parse_manifest(text)

    assert manifest.to_text() == f"{EMPTY_SHA} 0 a\n{EMPTY_SHA} 0 b\n"


# --- diff_manifests -------------------------------------------------------


def test_diff_reports_added_removed_and_changed_sorted() -> None:
    a = TreeManifest((_entry("same"), _entry("gone2"), _entry("gone1"), _entry("edit", b"old")))
    b = TreeManifest((_entry("same"), _entry("new2"), _entry("new1"), _entry("edit", b"new!")))

    diff = diff_manifests(a, b)

    assert diff == ManifestDiff(
        added=(_entry("new1"), _entry("new2")),
        removed=(_entry("gone1"), _entry("gone2")),
        changed=((_entry("edit", b"old"), _entry("edit", b"new!")),),
    )
    assert not diff.is_empty


def test_diff_detects_same_size_content_change() -> None:
    diff = diff_manifests(TreeManifest((_entry("f", b"aa"),)), TreeManifest((_entry("f", b"bb"),)))

    assert [(old.path, new.path) for old, new in diff.changed] == [("f", "f")]


def test_diff_of_identical_and_empty_manifests_is_empty(tmp_path: Path) -> None:
    _write(tmp_path, "a", b"1")
    manifest = build_manifest(tmp_path)

    assert diff_manifests(manifest, manifest).is_empty
    assert diff_manifests(TreeManifest(), TreeManifest()).is_empty


def test_diff_against_empty_manifest() -> None:
    manifest = TreeManifest((_entry("a"), _entry("b")))

    assert diff_manifests(TreeManifest(), manifest).added == manifest.entries
    assert diff_manifests(manifest, TreeManifest()).removed == manifest.entries


@pytest.mark.parametrize("bad", [None, "text", ()])
def test_diff_rejects_non_manifests(bad: object) -> None:
    with pytest.raises(TreeDigestError, match="two TreeManifest"):
        diff_manifests(TreeManifest(), bad)  # type: ignore[arg-type]
    with pytest.raises(TreeDigestError, match="two TreeManifest"):
        diff_manifests(bad, TreeManifest())  # type: ignore[arg-type]
