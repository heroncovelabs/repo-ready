from __future__ import annotations

import pytest

from repo_ready.d28a_lockfile_audit_163 import (
    DuplicatePackage,
    LockAuditReport,
    LockEntry,
    LockfileParseError,
    audit_lock_lines,
    normalize_name,
    parse_lock_line,
    parse_lock_lines,
)

SHA256 = "ab" * 32
SHA512 = "cd" * 64


def test_parse_pinned_hashed_line() -> None:
    entry = parse_lock_line(f"pytest==9.1.1 --hash=sha256:{SHA256}", 3)

    assert entry == LockEntry(
        line_number=3,
        name="pytest",
        normalized_name="pytest",
        specifier="==9.1.1",
        hashes=(f"sha256:{SHA256}",),
    )
    assert entry.pinned_version == "9.1.1"
    assert entry.is_pinned
    assert entry.is_hashed


def test_parse_multiple_hashes_lowercases_digest() -> None:
    entry = parse_lock_line(f"Foo_Bar[extra]===1.0 --hash=sha256:{SHA256.upper()} --hash=sha512:{SHA512}")

    assert entry is not None
    assert entry.name == "Foo_Bar"
    assert entry.normalized_name == "foo-bar"
    assert entry.pinned_version == "1.0"
    assert entry.hashes == (f"sha256:{SHA256}", f"sha512:{SHA512}")


@pytest.mark.parametrize("line", ["", "   ", "# comment", "   # indented comment", "\n"])
def test_blank_and_comment_lines_return_none(line: str) -> None:
    assert parse_lock_line(line) is None


def test_inline_comment_is_stripped() -> None:
    entry = parse_lock_line("pluggy==1.6.0  # pinned for CI")

    assert entry is not None
    assert entry.specifier == "==1.6.0"
    assert entry.hashes == ()


@pytest.mark.parametrize(
    "specifier",
    ["", ">=1.0", "~=1.0", "==1.*", "!=2.0", "==1.0,<2", "<3"],
)
def test_unpinned_specifiers(specifier: str) -> None:
    entry = parse_lock_line(f"requests{specifier}")

    assert entry is not None
    assert entry.pinned_version is None
    assert not entry.is_pinned


@pytest.mark.parametrize(
    ("name", "expected"),
    [("Foo.Bar", "foo-bar"), ("foo__bar", "foo-bar"), ("A-_.b", "a-b"), ("six", "six")],
)
def test_normalize_name(name: str, expected: str) -> None:
    assert normalize_name(name) == expected


def test_normalize_name_rejects_invalid_input() -> None:
    with pytest.raises(TypeError, match="name must be a str"):
        normalize_name(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        normalize_name("  ")


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("-e ./local", "line 7: malformed requirement"),
        ("--index-url https://example.invalid/simple", "line 7: malformed requirement"),
        ("foo==1.0 --no-binary", "line 7: unexpected option"),
        ("foo == 1.0", "line 7: unexpected option"),
        ("foo==1.0 --hash=md5:" + "0" * 32, "line 7: hash algorithm must be one of"),
        ("foo==1.0 --hash=sha256", "line 7: hash algorithm must be one of"),
        ("foo==1.0 --hash=sha256:abc", "line 7: sha256 digest must be 64 hexadecimal"),
        ("foo==1.0 --hash=sha256:" + "z" * 64, "line 7: sha256 digest must be 64 hexadecimal"),
        ("_foo==1.0", "line 7: malformed requirement"),
    ],
)
def test_malformed_lines_raise(line: str, message: str) -> None:
    with pytest.raises(LockfileParseError, match=message):
        parse_lock_line(line, 7)


def test_error_message_does_not_echo_raw_line() -> None:
    with pytest.raises(LockfileParseError) as excinfo:
        parse_lock_line("--index-url https://user:hunter2@example.invalid/simple")

    assert "hunter2" not in str(excinfo.value)


def test_parse_lock_line_validates_arguments() -> None:
    with pytest.raises(TypeError, match="line must be a str"):
        parse_lock_line(b"foo==1.0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="line_number must be an int"):
        parse_lock_line("foo==1.0", True)
    with pytest.raises(TypeError, match="line_number must be an int"):
        parse_lock_line("foo==1.0", 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="line_number must be >= 1, got 0"):
        parse_lock_line("foo==1.0", 0)


def test_parse_lock_lines_tracks_line_numbers_and_continuations() -> None:
    lines = [
        "# header\n",
        "\n",
        "foo==1.0 \\\n",
        f"    --hash=sha256:{SHA256}\n",
        "bar>=2\n",
    ]

    entries = parse_lock_lines(lines)

    assert [(entry.line_number, entry.name) for entry in entries] == [(3, "foo"), (5, "bar")]
    assert entries[0].hashes == (f"sha256:{SHA256}",)


def test_parse_lock_lines_accepts_generator() -> None:
    entries = parse_lock_lines(line for line in ["a==1", "b==2"])

    assert [entry.name for entry in entries] == ["a", "b"]


def test_parse_lock_lines_rejects_dangling_continuation() -> None:
    with pytest.raises(LockfileParseError, match="line 2: line continuation at end of input"):
        parse_lock_lines(["a==1", "b==2 \\"])


def test_parse_lock_lines_validates_input_types() -> None:
    with pytest.raises(TypeError, match="not a single string"):
        parse_lock_lines("foo==1.0")
    with pytest.raises(TypeError, match="not a single string"):
        parse_lock_lines(b"foo==1.0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="line 2 must be a str, got int"):
        parse_lock_lines(["foo==1.0", 5])  # type: ignore[list-item]


def test_audit_empty_input() -> None:
    report = audit_lock_lines([])

    assert report == LockAuditReport(entries=(), unpinned=(), duplicates=(), hashed_count=0)
    assert report.total == 0
    assert report.hash_coverage == 0.0


def test_audit_comment_only_input_is_empty() -> None:
    report = audit_lock_lines(["# only comments", ""])

    assert report.total == 0
    assert report.hash_coverage == 0.0


def test_audit_full_coverage() -> None:
    report = audit_lock_lines([f"a==1 --hash=sha256:{SHA256}", f"b==2 --hash=sha512:{SHA512}"])

    assert report.unpinned == ()
    assert report.duplicates == ()
    assert report.hashed_count == 2
    assert report.hash_coverage == 1.0


def test_audit_reports_unpinned_duplicates_and_coverage() -> None:
    lines = [
        f"zeta==1.0 --hash=sha256:{SHA256}",
        "Alpha>=2",
        f"alpha==2.1 --hash=sha256:{SHA256}",
        "Zeta==1.1",
        "beta",
        "ZETA==1.2",
    ]

    report = audit_lock_lines(lines)

    assert report.total == 6
    assert [(entry.line_number, entry.name) for entry in report.unpinned] == [(2, "Alpha"), (5, "beta")]
    assert report.duplicates == (
        DuplicatePackage(normalized_name="alpha", line_numbers=(2, 3)),
        DuplicatePackage(normalized_name="zeta", line_numbers=(1, 4, 6)),
    )
    assert report.hashed_count == 2
    assert report.hash_coverage == pytest.approx(2 / 6)


def test_audit_duplicates_use_normalized_names() -> None:
    report = audit_lock_lines(["Foo.Bar==1", "foo_bar==1", "foo-bar==1"])

    assert report.duplicates == (DuplicatePackage(normalized_name="foo-bar", line_numbers=(1, 2, 3)),)


def test_audit_is_deterministic() -> None:
    lines = ["b==1", "a>=1", "b==2", f"c==3 --hash=sha256:{SHA256}"]

    assert audit_lock_lines(lines) == audit_lock_lines(list(lines))


def test_audit_does_not_mutate_input() -> None:
    lines = ["a==1", "a==2"]
    snapshot = list(lines)

    audit_lock_lines(lines)

    assert lines == snapshot


def test_audit_propagates_parse_errors() -> None:
    with pytest.raises(LockfileParseError, match="line 2: malformed requirement"):
        audit_lock_lines(["a==1", "-r other.txt"])
