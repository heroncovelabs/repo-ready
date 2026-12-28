"""Tests for repo_ready.d28a_lockfile_audit_143."""

from __future__ import annotations

import dataclasses

import pytest

from repo_ready.d28a_lockfile_audit_143 import (
    LockAudit,
    LockEntry,
    LockfileParseError,
    audit_lock_lines,
    normalize_name,
    parse_lock_lines,
)

SHA_A = "sha256:" + "a" * 64
SHA_B = "sha256:" + "b" * 64


def test_parses_hash_pinned_records() -> None:
    entries = parse_lock_lines(
        [
            "# header comment",
            "",
            f"pytest==9.1.1 --hash={SHA_B} --hash={SHA_A}",
            f"Py_Gments.Lib===2.21.0 --hash={SHA_A}  # trailing comment",
        ]
    )
    assert entries == (
        LockEntry(line=3, name="pytest", specifier="==9.1.1", version="9.1.1", hashes=(SHA_A, SHA_B)),
        LockEntry(line=4, name="py-gments-lib", specifier="===2.21.0", version="2.21.0", hashes=(SHA_A,)),
    )
    assert all(entry.pinned and entry.hashed for entry in entries)


def test_entries_are_frozen() -> None:
    (entry,) = parse_lock_lines(["pkg==1.0"])
    with pytest.raises(dataclasses.FrozenInstanceError):
        entry.name = "other"  # type: ignore[misc]


def test_extras_markers_and_continuations() -> None:
    entries = parse_lock_lines(
        [
            'requests[socks, security] == 2.0 ; python_version < "3.12" \\',
            f"    --hash={SHA_A} \\",
            f"    --hash={SHA_A}",
            "tail==1",
        ]
    )
    assert entries[0] == LockEntry(line=1, name="requests", specifier="==2.0", version="2.0", hashes=(SHA_A,))
    assert entries[1].line == 4


def test_audit_reports_unpinned_duplicates_and_coverage() -> None:
    audit = audit_lock_lines(
        [
            f"zeta==1.0 --hash={SHA_A}",
            "alpha>=1.0",
            "ZETA==2.0",
            f"beta==1.* --hash={SHA_B}",
            "alpha",
            "gamma>=1,<2",
        ]
    )
    assert audit.total == 6
    assert audit.unpinned == ("alpha", "beta", "gamma")
    assert audit.duplicates == ("alpha", "zeta")
    assert audit.hashed_count == 2
    assert audit.hash_coverage == pytest.approx(2 / 6)


def test_audit_of_repository_lockfile_style() -> None:
    audit = audit_lock_lines(
        [
            "# Hash-pinned lock.",
            f"iniconfig==2.3.0 --hash={SHA_A}",
            f"pytest==9.1.1 --hash={SHA_B}",
        ]
    )
    assert audit.unpinned == ()
    assert audit.duplicates == ()
    assert audit.hash_coverage == 1.0
    assert audit.meets_hash_coverage(1.0)


@pytest.mark.parametrize("lines", [[], ["", "   ", "# only comments", "\n"]])
def test_empty_input(lines: list[str]) -> None:
    audit = audit_lock_lines(lines)
    assert audit == LockAudit(entries=(), unpinned=(), duplicates=(), hashed_count=0)
    assert audit.total == 0
    assert audit.hash_coverage == 1.0
    assert audit.meets_hash_coverage(1)


def test_accepts_any_iterable_and_trailing_newlines() -> None:
    lines = (line for line in ["a==1\n", "b==2\r\n"])
    assert [entry.name for entry in parse_lock_lines(lines)] == ["a", "b"]


def test_output_is_deterministic_regardless_of_order() -> None:
    lines = ["b>=1", "a", "c==1", "a==2", "b==3"]
    first = audit_lock_lines(lines)
    second = audit_lock_lines(list(reversed(lines)))
    assert first.unpinned == second.unpinned == ("a", "b")
    assert first.duplicates == second.duplicates == ("a", "b")
    assert [entry.line for entry in first.entries] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("minimum", "expected"),
    [(0, True), (0.0, True), (0.5, True), (0.5000001, False), (1.0, False)],
)
def test_meets_hash_coverage_boundaries(minimum: float, expected: bool) -> None:
    audit = audit_lock_lines([f"a==1 --hash={SHA_A}", "b==1"])
    assert audit.meets_hash_coverage(minimum) is expected


@pytest.mark.parametrize("minimum", [-0.01, 1.01, float("nan")])
def test_meets_hash_coverage_rejects_out_of_range(minimum: float) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        audit_lock_lines([]).meets_hash_coverage(minimum)


@pytest.mark.parametrize("minimum", [True, "0.5", None])
def test_meets_hash_coverage_rejects_non_numbers(minimum: object) -> None:
    with pytest.raises(TypeError, match="minimum must be a number"):
        audit_lock_lines([]).meets_hash_coverage(minimum)  # type: ignore[arg-type]


def test_normalize_name() -> None:
    assert normalize_name("Foo__Bar.-baz") == "foo-bar-baz"


@pytest.mark.parametrize("lines", ["pkg==1.0", b"pkg==1.0", 42, None])
def test_rejects_non_iterable_or_string_input(lines: object) -> None:
    with pytest.raises(TypeError, match="lines must be an iterable of strings"):
        parse_lock_lines(lines)  # type: ignore[arg-type]


def test_rejects_non_string_items() -> None:
    with pytest.raises(TypeError, match="line 2: expected str, got int"):
        parse_lock_lines(["pkg==1", 3])  # type: ignore[list-item]


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        (["ok==1", "a==1\nb==2"], "line 2: embedded line break"),
        (["--index-url https://example.invalid/simple"], "line 1: pip options are not supported"),
        (["-e ./local"], "line 1: pip options are not supported"),
        (["==1.0"], "line 1: invalid package name"),
        (["pkg[bad extra]==1"], "line 1: invalid extras"),
        (["pkg==1 ;"], "line 1: empty environment marker"),
        (["pkg ^1.0"], "line 1: invalid version specifier"),
        (["pkg==1,"], "line 1: invalid version specifier"),
        (["pkg @ https://example.invalid/pkg.whl"], "line 1: invalid version specifier"),
        (["pkg==1 --no-deps"], "line 1: expected only --hash=algorithm:hexdigest options"),
        (["pkg==1 --hash=sha256"], "line 1: expected only --hash=algorithm:hexdigest options"),
        ([f"pkg==1 --hash=md5:{'a' * 32}"], "line 1: unsupported hash algorithm 'md5'"),
        (["pkg==1 --hash=sha256:abc"], "line 1: sha256 digest must be 64 hex characters"),
        (["ok==1", "", "pkg==1 \\"], "line 3: unterminated line continuation"),
    ],
)
def test_malformed_records_raise(lines: list[str], message: str) -> None:
    with pytest.raises(LockfileParseError, match=message) as excinfo:
        parse_lock_lines(lines)
    assert isinstance(excinfo.value, ValueError)
    assert "example.invalid" not in str(excinfo.value)


def test_parse_error_exposes_line_and_reason() -> None:
    with pytest.raises(LockfileParseError) as excinfo:
        audit_lock_lines(["ok==1", "", "pkg ~"])
    assert excinfo.value.line == 3
    assert excinfo.value.reason == "invalid version specifier"
