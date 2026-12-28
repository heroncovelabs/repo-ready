from __future__ import annotations

from pathlib import Path

import pytest

from repo_ready.d28a_lockfile_audit_183 import (
    DuplicatePackage,
    LockAuditReport,
    LockEntry,
    LockfileParseError,
    audit_entries,
    audit_lock_lines,
    normalize_name,
    parse_lock_lines,
)

SHA256 = "sha256:" + "a" * 64
SHA512 = "sha512:" + "b" * 128


def test_parses_pinned_hashed_requirement() -> None:
    (entry,) = parse_lock_lines([f"Foo_Bar==1.2.3 --hash={SHA256}"])
    assert entry == LockEntry(
        name="Foo_Bar",
        normalized_name="foo-bar",
        version="1.2.3",
        hashes=(SHA256,),
        line=1,
    )
    assert entry.is_pinned and entry.is_hashed


def test_skips_blank_and_comment_lines_and_keeps_line_numbers() -> None:
    entries = parse_lock_lines(["# header", "", "   ", "a==1  # trailing", "b===2.0"])
    assert [(e.name, e.version, e.line) for e in entries] == [("a", "1", 4), ("b", "2.0", 5)]


def test_continuation_lines_are_joined_and_report_start_line() -> None:
    lines = ["x", "pkg==1.0 \\", f"    --hash={SHA256} \\", f"    --hash={SHA512}"]
    (_, entry) = parse_lock_lines(lines)
    assert entry.line == 2
    assert entry.hashes == (SHA256, SHA512)


def test_extras_and_markers_are_accepted() -> None:
    (entry,) = parse_lock_lines([f'req[socks, security]==2.31.0 ; python_version >= "3.11" --hash={SHA256}'])
    assert entry.name == "req"
    assert entry.version == "2.31.0"
    assert entry.hashes == (SHA256,)


def test_hash_digest_is_lowercased() -> None:
    (entry,) = parse_lock_lines(["a==1 --hash=sha256:" + "AB" * 32])
    assert entry.hashes == ("sha256:" + "ab" * 32,)


def test_trailing_newlines_are_tolerated() -> None:
    entries = parse_lock_lines(["a==1\n", "b==2\r\n"])
    assert [e.version for e in entries] == ["1", "2"]


@pytest.mark.parametrize("spec", ["a", "a>=1.0", "a==1.*", "a~=1.0", "a==1,<2", "a!=1", "a<2"])
def test_non_exact_specifiers_are_unpinned(spec: str) -> None:
    (entry,) = parse_lock_lines([spec])
    assert entry.version is None
    assert not entry.is_pinned


def test_audit_reports_unpinned_duplicates_and_coverage() -> None:
    report = audit_lock_lines(
        [
            f"zeta==1 --hash={SHA256}",
            "alpha>=2",
            f"Foo.Bar==1 --hash={SHA256}",
            "beta",
            "foo_bar==2",
            f"ZETA==1 --hash={SHA512}",
        ]
    )
    assert report.total == 6
    assert [(e.normalized_name, e.line) for e in report.unpinned] == [("alpha", 2), ("beta", 4)]
    assert report.duplicates == (
        DuplicatePackage("foo-bar", (3, 5)),
        DuplicatePackage("zeta", (1, 6)),
    )
    assert report.hashed_count == 3
    assert report.hash_coverage == pytest.approx(0.5)
    assert [e.line for e in report.entries] == [1, 2, 3, 4, 5, 6]


def test_audit_full_and_zero_coverage_boundaries() -> None:
    assert audit_lock_lines([f"a==1 --hash={SHA256}"]).hash_coverage == 1.0
    assert audit_lock_lines(["a==1"]).hash_coverage == 0.0


def test_empty_input_produces_empty_report() -> None:
    report = audit_lock_lines([])
    assert report == LockAuditReport(entries=(), unpinned=(), duplicates=(), hashed_count=0, hash_coverage=0.0)
    assert report.total == 0
    assert audit_lock_lines(["# only comments", ""]) == report


def test_audit_is_deterministic() -> None:
    lines = ["b==1", "a", "B==2", "c>=1", "a==3"]
    assert audit_lock_lines(lines) == audit_lock_lines(list(lines))
    assert audit_lock_lines(tuple(lines)) == audit_lock_lines(lines)


def test_audit_entries_accepts_parsed_entries() -> None:
    entries = parse_lock_lines(["a==1", "a==2"])
    assert audit_entries(entries).duplicates == (DuplicatePackage("a", (1, 2)),)


def test_repository_lock_file_is_fully_pinned_and_hashed() -> None:
    lock = Path(__file__).resolve().parents[1] / "requirements.lock"
    report = audit_lock_lines(lock.read_text(encoding="utf-8").splitlines())
    assert report.total > 0
    assert report.unpinned == ()
    assert report.duplicates == ()
    assert report.hash_coverage == 1.0


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Foo", "foo"), ("a_b.c--d", "a-b-c-d"), ("  x  ", "x")],
)
def test_normalize_name(name: str, expected: str) -> None:
    assert normalize_name(name) == expected


def test_normalize_name_rejects_invalid_input() -> None:
    with pytest.raises(TypeError, match="must be a str"):
        normalize_name(3)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_name("  ")


@pytest.mark.parametrize("value", ["a==1", b"a==1", None, 5, {"a==1"}])
def test_parse_rejects_non_sequence_input(value: object) -> None:
    with pytest.raises(TypeError, match="sequence of str"):
        parse_lock_lines(value)  # type: ignore[arg-type]


def test_parse_rejects_non_str_line() -> None:
    with pytest.raises(TypeError, match="line 2 must be a str"):
        parse_lock_lines(["a==1", b"b==2"])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("-e ./local", "unsupported option"),
        ("--index-url https://example.invalid/simple", "unsupported option"),
        (f"--hash={SHA256}", "without a requirement"),
        (f"a==1 --hash={SHA256} b", "must precede"),
        ("a==1 --hash=md5:" + "0" * 32, "algorithm in sha256"),
        ("a==1 --hash=" + "0" * 64, "algorithm in sha256"),
        ("a==1 --hash=sha256:" + "0" * 63, "64 hex characters"),
        ("a==1 --hash=sha256:" + "z" * 64, "64 hex characters"),
        ("@bad==1", "malformed requirement"),
        ("a[extra==1", "malformed requirement"),
    ],
)
def test_parse_rejects_malformed_records(line: str, message: str) -> None:
    with pytest.raises(LockfileParseError, match=message) as excinfo:
        parse_lock_lines(["ok==1", line])
    assert str(excinfo.value).startswith("line 2:")


def test_error_messages_do_not_echo_line_content() -> None:
    secret_url = "https://user:" + "hunter2" + "@example.invalid/simple"
    with pytest.raises(LockfileParseError) as excinfo:
        parse_lock_lines([f"--extra-index-url {secret_url}"])
    assert "hunter2" not in str(excinfo.value)


def test_parse_rejects_dangling_continuation() -> None:
    with pytest.raises(LockfileParseError, match="line 2: line continuation at end of input"):
        parse_lock_lines(["a==1", "b==2 \\"])


def test_parse_rejects_embedded_newline() -> None:
    with pytest.raises(LockfileParseError, match="embedded newline"):
        parse_lock_lines(["a==1\nb==2"])


def test_parse_error_is_value_error() -> None:
    assert issubclass(LockfileParseError, ValueError)


def test_audit_entries_rejects_invalid_input() -> None:
    with pytest.raises(TypeError, match="sequence of LockEntry"):
        audit_entries("a==1")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"entries\[0\] must be a LockEntry"):
        audit_entries(["a==1"])  # type: ignore[list-item]
