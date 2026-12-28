from __future__ import annotations

import pytest

from repo_ready.d28a_lockfile_audit_013 import (
    LockAuditReport,
    LockEntry,
    audit_lock_lines,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lock_line,
    parse_lock_lines,
)

SHA256 = "a" * 64
SHA512 = "b" * 128


def test_parse_pinned_hashed_line() -> None:
    entry = parse_lock_line(f"Py_Test==9.1.1 --hash=sha256:{SHA256.upper()}", 3)

    assert entry == LockEntry(
        name="Py_Test",
        normalized_name="py-test",
        specifier="==9.1.1",
        version="9.1.1",
        hashes=(f"sha256:{SHA256}",),
        line=3,
    )
    assert entry.pinned and entry.hashed


def test_parse_extras_marker_and_multiple_hashes() -> None:
    entry = parse_lock_line(
        f'requests[socks] === 2.0 ; python_version >= "3.11" --hash=sha256:{SHA256} --hash=sha512:{SHA512}'
    )

    assert entry is not None
    assert entry.version == "2.0"
    assert entry.hashes == (f"sha256:{SHA256}", f"sha512:{SHA512}")


@pytest.mark.parametrize("line", ["", "   ", "# comment", "  # indented comment"])
def test_blank_and_comment_lines_return_none(line: str) -> None:
    assert parse_lock_line(line) is None


def test_trailing_comment_is_ignored() -> None:
    entry = parse_lock_line("pluggy==1.6.0  # via pytest")

    assert entry is not None
    assert entry.version == "1.6.0"
    assert entry.hashes == ()


@pytest.mark.parametrize(
    ("line", "specifier"),
    [
        ("pytest", ""),
        ("pytest>=9", ">=9"),
        ("pytest~=9.1", "~=9.1"),
        ("pytest==9.*", "==9.*"),
        ("pytest==9.1, !=9.1.0", "==9.1,!=9.1.0"),
        ("pytest!=9.0", "!=9.0"),
    ],
)
def test_unpinned_specifiers(line: str, specifier: str) -> None:
    entry = parse_lock_line(line)

    assert entry is not None
    assert entry.specifier == specifier
    assert entry.version is None
    assert not entry.pinned


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("-r other.txt", "line 1: unsupported option record"),
        ("--index-url x", "line 1: unsupported option record"),
        ("!!bad", "line 1: malformed requirement"),
        ("pytest=9.1", "malformed version specifier"),
        ("pytest==", "malformed version specifier"),
        ("pytest @ https://example.invalid/p.whl", "malformed version specifier"),
        ("pytest==1 --no-deps", "unsupported or malformed option '--no-deps'"),
        ("pytest==1 --hash=sha256", "unsupported or malformed option '--hash'"),
        (f"pytest==1 --hash=md5:{'c' * 32}", "unsupported hash algorithm 'md5'"),
        ("pytest==1 --hash=sha256:abc", "sha256 digest must be 64 hex characters, got 3"),
        (f"pytest==1 --hash=sha256:{'z' * 64}", "unsupported or malformed option"),
    ],
)
def test_malformed_lines_raise_value_error(line: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_lock_line(line)


def test_error_message_reports_line_number() -> None:
    with pytest.raises(ValueError, match="^line 7: "):
        parse_lock_line("pytest=1", 7)


@pytest.mark.parametrize(
    ("args", "error", "message"),
    [
        ((None,), TypeError, "line must be a str, got NoneType"),
        (("x", "1"), TypeError, "lineno must be an int, got str"),
        (("x", True), TypeError, "lineno must be an int, got bool"),
        (("x", 0), ValueError, "lineno must be >= 1, got 0"),
    ],
)
def test_parse_lock_line_argument_validation(args: tuple, error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        parse_lock_line(*args)


def test_parse_lock_lines_joins_continuations_and_keeps_order() -> None:
    lines = [
        "# header",
        "zeta==1.0 \\",
        f"    --hash=sha256:{SHA256}",
        "",
        "alpha>=2",
    ]

    entries = parse_lock_lines(lines)

    assert [(e.name, e.line, e.hashed) for e in entries] == [("zeta", 2, True), ("alpha", 5, False)]


def test_parse_lock_lines_empty_input() -> None:
    assert parse_lock_lines([]) == []


def test_parse_lock_lines_rejects_dangling_continuation() -> None:
    with pytest.raises(ValueError, match="line 2: line continuation at end of input"):
        parse_lock_lines(["a==1", "b==2 \\"])


def test_parse_lock_lines_reports_original_line_number() -> None:
    with pytest.raises(ValueError, match="^line 3: malformed version specifier"):
        parse_lock_lines(["a==1", "", "b=2"])


@pytest.mark.parametrize(("lines", "message"), [("a==1", "not a single string"), (b"a==1", "not a single string")])
def test_parse_lock_lines_rejects_string_input(lines: object, message: str) -> None:
    with pytest.raises(TypeError, match=message):
        parse_lock_lines(lines)  # type: ignore[arg-type]


def test_parse_lock_lines_rejects_non_str_items() -> None:
    with pytest.raises(TypeError, match="line 2: expected str, got int"):
        parse_lock_lines(["a==1", 5])  # type: ignore[list-item]


def test_normalize_name() -> None:
    assert normalize_name("Foo.Bar__baz-Qux") == "foo-bar-baz-qux"
    with pytest.raises(ValueError, match="invalid package name: '-x'"):
        normalize_name("-x")
    with pytest.raises(TypeError, match="name must be a str"):
        normalize_name(1)  # type: ignore[arg-type]


def test_audit_report_detects_all_problems_with_sorted_output() -> None:
    report = audit_lock_lines(
        [
            f"zope.interface==6.0 --hash=sha256:{SHA256}",
            "Zope_Interface==6.1",
            "beta>=1",
            "alpha",
            f"alpha==2 --hash=sha256:{SHA256}",
        ]
    )

    assert report.total == 5
    assert report.unpinned == ("alpha", "beta")
    assert report.duplicates == ("alpha", "zope-interface")
    assert report.hashed_count == 2
    assert report.hash_coverage == pytest.approx(0.4)
    assert not report.ok


def test_audit_clean_lock_is_ok() -> None:
    report = audit_lock_lines([f"a==1 --hash=sha256:{SHA256}", f"b==2 --hash=sha512:{SHA512}"])

    assert report.ok
    assert report.hash_coverage == 1.0
    assert report.unpinned == () and report.duplicates == ()


def test_audit_empty_input() -> None:
    assert audit_lock_lines(["", "# only comments"]) == LockAuditReport(
        entries=(), unpinned=(), duplicates=(), hashed_count=0, hash_coverage=0.0
    )


def test_audit_is_deterministic() -> None:
    lines = ["b>=1", "a", "c==1", "a==2"]

    assert audit_lock_lines(lines) == audit_lock_lines(list(lines))


def test_helpers_accept_entries_and_validate_types() -> None:
    entries = parse_lock_lines(["x==1", f"y==1 --hash=sha256:{SHA256}", "x>=1"])

    assert hash_coverage(entries) == pytest.approx(1 / 3)
    assert hash_coverage([]) == 0.0
    assert find_unpinned(entries) == ("x",)
    assert find_duplicates(entries) == ("x",)
    for helper in (hash_coverage, find_unpinned, find_duplicates):
        with pytest.raises(TypeError, match=r"entries\[0\] must be a LockEntry, got str"):
            helper(["x==1"])  # type: ignore[list-item]


def test_parses_repository_lock_format() -> None:
    line = "pytest==9.1.1 --hash=sha256:37a86b45efb9a47a61a36449063e8e18d0cab3161329fc099eb21783169c4f0c"

    report = audit_lock_lines(["# Hash-pinned lock", line])

    assert report.ok
    assert report.entries[0].version == "9.1.1"
