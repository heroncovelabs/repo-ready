from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d28a_lockfile_audit_173 import (
    LockAuditReport,
    LockEntry,
    LockfileParseError,
    audit_entries,
    audit_lock_lines,
    normalize_name,
    parse_lock_line,
    parse_lock_lines,
)

SHA256 = "a" * 64
HASH = f"--hash=sha256:{SHA256}"


def test_parse_pinned_hashed_line() -> None:
    entry = parse_lock_line(f"pytest==9.1.1 {HASH}", 3)
    assert entry == LockEntry("pytest", "==9.1.1", "9.1.1", (f"sha256:{SHA256}",), 3)
    assert entry.pinned and entry.hashed


def test_parse_multiple_hashes_keeps_order_and_lowercases() -> None:
    entry = parse_lock_line(f"pkg==1.0 --hash=sha512:{'B' * 128} {HASH}")
    assert entry is not None
    assert entry.hashes == (f"sha512:{'b' * 128}", f"sha256:{SHA256}")


def test_parse_normalises_name_extras_and_marker() -> None:
    entry = parse_lock_line(f'Foo_Bar.Baz[extra1, extra2] === 2.0 ; python_version >= "3.11" {HASH}')
    assert entry is not None
    assert entry.name == "foo-bar-baz"
    assert entry.specifier == "===2.0"
    assert entry.version == "2.0"


@pytest.mark.parametrize(
    ("text", "specifier"),
    [
        ("pkg", ""),
        ("pkg>=1.0", ">=1.0"),
        ("pkg>=1.0, <2", ">=1.0,<2"),
        ("pkg==1.*", "==1.*"),
        ("pkg~=1.4", "~=1.4"),
        ("pkg==1.0,!=1.0.1", "==1.0,!=1.0.1"),
    ],
)
def test_unpinned_specifiers(text: str, specifier: str) -> None:
    entry = parse_lock_line(text)
    assert entry is not None
    assert entry.specifier == specifier
    assert entry.version is None
    assert not entry.pinned
    assert not entry.hashed


@pytest.mark.parametrize("text", ["", "   ", "# comment", "  # indented comment"])
def test_blank_and_comment_lines_return_none(text: str) -> None:
    assert parse_lock_line(text) is None


def test_trailing_comment_is_stripped() -> None:
    entry = parse_lock_line(f"pkg==1.0 {HASH}  # pinned by tool")
    assert entry is not None and entry.hashed


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("--index-url https://example.invalid/simple", "expected a requirement before option '--index-url'"),
        ("-e .", "expected a requirement before option '-e'"),
        ("pkg==1.0 --no-binary", "unsupported option '--no-binary'"),
        ("pkg==1.0 --hash", "malformed --hash value"),
        ("pkg==1.0 --hash=sha256", "malformed --hash value"),
        ("pkg==1.0 --hash=sha256:xyz", "malformed --hash value"),
        ("pkg==1.0 --hash=md5:" + "a" * 32, "unsupported hash algorithm 'md5'"),
        ("pkg==1.0 --hash=sha256:" + "a" * 63, "sha256 digest must have 64 hex characters, got 63"),
        ("pkg 1.0", "invalid version specifier '1.0'"),
        ("pkg==", "invalid version specifier '=='"),
        ("pkg>=1,", "invalid version specifier ''"),
        ("pkg[bad extra]==1.0", "invalid extra 'bad extra'"),
        ("pkg[]==1.0", "invalid extra ''"),
        ("_pkg==1.0", "invalid package name"),
    ],
)
def test_malformed_lines_raise(text: str, reason: str) -> None:
    with pytest.raises(LockfileParseError) as excinfo:
        parse_lock_line(text, 7)
    assert excinfo.value.line == 7
    assert reason in excinfo.value.reason
    assert str(excinfo.value).startswith("line 7: ")
    assert isinstance(excinfo.value, ValueError)


def test_parse_lock_line_validates_arguments() -> None:
    with pytest.raises(TypeError, match="text must be a str"):
        parse_lock_line(b"pkg==1.0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="line must be an int"):
        parse_lock_line("pkg==1.0", True)
    with pytest.raises(TypeError, match="line must be an int"):
        parse_lock_line("pkg==1.0", 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="line must be >= 1, got 0"):
        parse_lock_line("pkg==1.0", 0)


def test_parse_lock_lines_tracks_line_numbers_and_continuations() -> None:
    lines = [
        "# header",
        "",
        "alpha==1.0 \\",
        f"    {HASH}",
        "beta>=2",
    ]
    entries = parse_lock_lines(lines)
    assert [(e.name, e.line, e.hashed) for e in entries] == [("alpha", 3, True), ("beta", 5, False)]


def test_parse_lock_lines_reports_malformed_line_number() -> None:
    with pytest.raises(LockfileParseError, match="^line 2: invalid version specifier"):
        parse_lock_lines(["ok==1.0", "bad 1.0"])


def test_parse_lock_lines_rejects_unterminated_continuation() -> None:
    with pytest.raises(LockfileParseError, match="^line 2: unterminated line continuation"):
        parse_lock_lines(["ok==1.0", "pkg==1.0 \\"])


def test_parse_lock_lines_validates_input_types() -> None:
    with pytest.raises(TypeError, match="not a single string"):
        parse_lock_lines("pkg==1.0")
    with pytest.raises(TypeError, match="not a single string"):
        parse_lock_lines(b"pkg==1.0")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="line 2: expected str, got int"):
        parse_lock_lines(["pkg==1.0", 5])  # type: ignore[list-item]


def test_empty_input_report() -> None:
    report = audit_lock_lines([])
    assert report == LockAuditReport(total=0, hashed=0, unpinned=(), duplicates=())
    assert report.hash_coverage == 1.0
    assert report.ok


def test_fully_compliant_lockfile() -> None:
    report = audit_lock_lines([f"a==1 {HASH}", f"b==2 {HASH}"])
    assert report.total == 2
    assert report.hash_coverage == 1.0
    assert report.ok


def test_audit_detects_unpinned_duplicates_and_coverage() -> None:
    lines = [
        f"zeta==1.0 {HASH}",
        "Alpha>=1",
        f"alpha==2.0 {HASH}",
        "beta",
        f"ZETA==1.1 {HASH}",
        "beta",
    ]
    report = audit_lock_lines(lines)
    assert report.total == 6
    assert report.hashed == 3
    assert report.hash_coverage == 0.5
    assert report.unpinned == ("alpha", "beta")
    assert report.duplicates == ("alpha", "beta", "zeta")
    assert not report.ok


def test_zero_hash_coverage() -> None:
    report = audit_lock_lines(["a==1", "b==2"])
    assert report.hash_coverage == 0.0
    assert report.unpinned == ()
    assert not report.ok


def test_audit_output_is_order_independent() -> None:
    lines = ["c", "a>=1", "b==1", "a==2", "c==3"]
    assert audit_lock_lines(lines) == audit_lock_lines(list(reversed(lines)))


def test_audit_entries_validates_items() -> None:
    with pytest.raises(TypeError, match="entries must be LockEntry instances, got str"):
        audit_entries(["pkg==1.0"])  # type: ignore[list-item]


def test_audit_entries_accepts_generator() -> None:
    entries = parse_lock_lines(["a==1", "b"])
    report = audit_entries(entry for entry in entries)
    assert report.total == 2
    assert report.unpinned == ("b",)


def test_audit_of_repository_lock_format() -> None:
    lines = [
        "# Hash-pinned test-time dependency lock.",
        f"iniconfig==2.3.0 {HASH}",
        f"pytest==9.1.1 {HASH}",
    ]
    report = audit_lock_lines(lines)
    assert report.ok and report.total == 2


def test_dataclasses_are_frozen() -> None:
    entry = parse_lock_line("pkg==1.0")
    report = audit_lock_lines([])
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.name = "other"  # type: ignore[misc, union-attr]
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.total = 1  # type: ignore[misc]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Foo", "foo"), ("foo_bar", "foo-bar"), ("Foo.-_Bar", "foo-bar"), (" pkg ", "pkg")],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


def test_normalize_name_validation() -> None:
    with pytest.raises(TypeError, match="name must be a str, got NoneType"):
        normalize_name(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="name must not be empty"):
        normalize_name("  ")
