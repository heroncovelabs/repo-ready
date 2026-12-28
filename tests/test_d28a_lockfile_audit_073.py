import dataclasses

import pytest

from repo_ready.d28a_lockfile_audit_073 import (
    LockAudit,
    LockEntry,
    LockfileParseError,
    audit_lock_lines,
    canonical_name,
    parse_lock_line,
    parse_lock_lines,
)

SHA256 = "sha256:" + "a" * 64
SHA512 = "sha512:" + "b" * 128
HASH = "--hash=" + SHA256


class TestCanonicalName:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [("Requests", "requests"), ("zope.interface", "zope-interface"), ("A__b-.C", "a-b-c"), ("x", "x")],
    )
    def test_normalizes(self, raw: str, expected: str) -> None:
        assert canonical_name(raw) == expected

    @pytest.mark.parametrize("raw", ["", "-x", "x-", "a b", "pkg!"])
    def test_rejects_invalid_names(self, raw: str) -> None:
        with pytest.raises(ValueError, match="valid package name"):
            canonical_name(raw)

    def test_rejects_non_str(self) -> None:
        with pytest.raises(TypeError, match="got int"):
            canonical_name(3)  # type: ignore[arg-type]


class TestParseLockLine:
    def test_pinned_hashed_requirement(self) -> None:
        entry = parse_lock_line(f"Foo_Bar==1.2.3 {HASH}", 7)
        assert entry == LockEntry(line=7, name="foo-bar", specifier="==1.2.3", version="1.2.3", hashes=(SHA256,))
        assert entry.pinned and entry.hashed

    def test_hashes_are_sorted_and_deduplicated(self) -> None:
        entry = parse_lock_line(f"pkg==1 --hash={SHA512} {HASH} {HASH}")
        assert entry is not None
        assert entry.hashes == (SHA256, SHA512)

    def test_triple_equals_is_pinned(self) -> None:
        entry = parse_lock_line("pkg===1.0+local")
        assert entry is not None
        assert entry.version == "1.0+local"

    def test_whitespace_extras_and_marker(self) -> None:
        entry = parse_lock_line(f'  pkg [a, b] == 2.0 ; python_version < "3.12" {HASH}  # note')
        assert entry is not None
        assert (entry.name, entry.specifier, entry.version) == ("pkg", "==2.0", "2.0")
        assert entry.marker == 'python_version < "3.12"'
        assert entry.hashes == (SHA256,)

    @pytest.mark.parametrize(
        ("line", "specifier"),
        [
            ("pkg", ""),
            ("pkg>=1.0", ">=1.0"),
            ("pkg>=1, <2", ">=1,<2"),
            ("pkg==1.*", "==1.*"),
            ("pkg~=1.4", "~=1.4"),
            ("pkg!=1.0", "!=1.0"),
            ("pkg==1.0,==1.0", "==1.0,==1.0"),
        ],
    )
    def test_unpinned_specifiers(self, line: str, specifier: str) -> None:
        entry = parse_lock_line(line)
        assert entry is not None
        assert entry.specifier == specifier
        assert entry.version is None and not entry.pinned
        assert entry.hashes == () and not entry.hashed

    @pytest.mark.parametrize("line", ["", "   ", "# comment", "--index-url https://example.invalid/simple", "-r other.txt"])
    def test_skips_non_requirements(self, line: str) -> None:
        assert parse_lock_line(line) is None

    @pytest.mark.parametrize(
        ("line", "reason"),
        [
            ("==1.0", "invalid package name"),
            ("pkg[a b]==1", "invalid extras"),
            ("pkg==", "invalid version specifier"),
            ("pkg=1.0", "invalid version specifier"),
            ("pkg>=1,", "invalid version specifier"),
            ("pkg @ https://example.invalid/pkg.whl", "direct references"),
            ("pkg==1.0 ;", "empty environment marker"),
            ("pkg==1.0 --index-url=https://example.invalid", "only --hash="),
            ("pkg==1.0 --hash=", "--hash=<algorithm>"),
            ("pkg==1.0 --hash=sha256:" + "A" * 64, "--hash=<algorithm>"),
            ("pkg==1.0 --hash=md5:" + "a" * 32, "unsupported hash algorithm 'md5'"),
            ("pkg==1.0 --hash=sha256:" + "a" * 63, "64 hex characters"),
            ("pkg==1.0 --hash=sha512:" + "a" * 129, "128 hex characters"),
            ("pkg==1.0\npkg==2.0", "line break"),
        ],
    )
    def test_malformed_lines(self, line: str, reason: str) -> None:
        with pytest.raises(LockfileParseError, match=reason) as excinfo:
            parse_lock_line(line, 4)
        assert excinfo.value.line == 4
        assert str(excinfo.value).startswith("line 4: ")

    def test_error_does_not_echo_line(self) -> None:
        secret = "hunter2"
        with pytest.raises(LockfileParseError) as excinfo:
            parse_lock_line(f"pkg==1.0 --extra-index-url=https://user:{secret}@example.invalid")
        assert secret not in str(excinfo.value)

    def test_parse_error_is_value_error(self) -> None:
        assert issubclass(LockfileParseError, ValueError)

    @pytest.mark.parametrize("line", [None, b"pkg==1", 1])
    def test_rejects_non_str_line(self, line: object) -> None:
        with pytest.raises(TypeError, match="line must be a str"):
            parse_lock_line(line)  # type: ignore[arg-type]

    @pytest.mark.parametrize("lineno", [0, -1, True, 1.0, "1"])
    def test_rejects_invalid_lineno(self, lineno: object) -> None:
        with pytest.raises(ValueError, match="positive int"):
            parse_lock_line("pkg==1", lineno)  # type: ignore[arg-type]


class TestParseLockLines:
    def test_empty_input(self) -> None:
        assert parse_lock_lines([]) == ()

    def test_preserves_order_and_line_numbers(self) -> None:
        entries = parse_lock_lines(["# header", "b==1", "", "a==2"])
        assert [(entry.line, entry.name) for entry in entries] == [(2, "b"), (4, "a")]

    def test_joins_continuations_at_first_line(self) -> None:
        entries = parse_lock_lines(["# header", "pkg==1.0 \\", f"    {HASH} \\", f"    --hash={SHA512}", "z==2"])
        assert [(entry.line, entry.name, entry.hashes) for entry in entries] == [
            (2, "pkg", (SHA256, SHA512)),
            (5, "z", ()),
        ]

    def test_accepts_any_iterable(self) -> None:
        assert parse_lock_lines(line for line in ["pkg==1"])[0].name == "pkg"

    def test_reports_physical_line_of_error(self) -> None:
        with pytest.raises(LockfileParseError, match="^line 3: "):
            parse_lock_lines(["a==1", "", "b=="])

    def test_dangling_continuation(self) -> None:
        with pytest.raises(LockfileParseError, match="line 2: line continuation"):
            parse_lock_lines(["a==1", "b==1 \\"])

    @pytest.mark.parametrize("lines", ["pkg==1", b"pkg==1", None, 5])
    def test_rejects_non_iterable_or_string(self, lines: object) -> None:
        with pytest.raises(TypeError, match="iterable of str"):
            parse_lock_lines(lines)  # type: ignore[arg-type]

    def test_rejects_non_str_item(self) -> None:
        with pytest.raises(TypeError, match="line 2 must be a str, got NoneType"):
            parse_lock_lines(["a==1", None])  # type: ignore[list-item]


class TestAuditLockLines:
    def test_empty_lock(self) -> None:
        audit = audit_lock_lines([])
        assert audit == LockAudit(
            entries=(), unpinned=(), unhashed=(), duplicates=(), hashed_count=0, hash_coverage=1.0
        )
        assert audit.total == 0

    def test_fully_pinned_and_hashed(self) -> None:
        audit = audit_lock_lines([f"a==1 {HASH}", f"b==2 {HASH}"])
        assert (audit.unpinned, audit.unhashed, audit.duplicates) == ((), (), ())
        assert (audit.hashed_count, audit.total, audit.hash_coverage) == (2, 2, 1.0)

    def test_mixed_lock(self) -> None:
        lines = [
            "# generated",
            f"zeta==1.0 {HASH}",
            "Alpha>=2",
            f"alpha==2.1 {HASH}",
            "beta",
            "--index-url https://example.invalid/simple",
        ]
        audit = audit_lock_lines(lines)
        assert [entry.name for entry in audit.entries] == ["zeta", "alpha", "alpha", "beta"]
        assert audit.unpinned == ("alpha", "beta")
        assert audit.unhashed == ("alpha", "beta")
        assert audit.duplicates == ("alpha",)
        assert audit.hashed_count == 2
        assert audit.hash_coverage == 0.5

    def test_duplicates_use_canonical_names_and_sorted_order(self) -> None:
        audit = audit_lock_lines(["Zope.Interface==1", "zope_interface==1", "b==1", "B==2", "b==3", "c==1"])
        assert audit.duplicates == ("b", "zope-interface")

    def test_no_hashes(self) -> None:
        audit = audit_lock_lines(["a==1", "b==1", "c==1"])
        assert audit.hash_coverage == 0.0
        assert audit.unhashed == ("a", "b", "c")

    def test_fractional_coverage(self) -> None:
        audit = audit_lock_lines([f"a==1 {HASH}", f"b==1 {HASH}", "c==1"])
        assert audit.hash_coverage == pytest.approx(2 / 3)

    def test_comments_only(self) -> None:
        audit = audit_lock_lines(["# only", "", "   "])
        assert audit.total == 0 and audit.hash_coverage == 1.0

    def test_deterministic_and_order_independent_summary(self) -> None:
        lines = ["c>=1", "a", f"b==1 {HASH}", "a==1"]
        first = audit_lock_lines(lines)
        second = audit_lock_lines(list(reversed(lines)))
        assert first == audit_lock_lines(lines)
        assert (first.unpinned, first.unhashed, first.duplicates) == (
            second.unpinned,
            second.unhashed,
            second.duplicates,
        )

    def test_does_not_mutate_input(self) -> None:
        lines = ["a==1", "b"]
        audit_lock_lines(lines)
        assert lines == ["a==1", "b"]

    def test_results_are_frozen(self) -> None:
        audit = audit_lock_lines(["a==1"])
        with pytest.raises(dataclasses.FrozenInstanceError):
            audit.hashed_count = 3  # type: ignore[misc]
        with pytest.raises(dataclasses.FrozenInstanceError):
            audit.entries[0].name = "b"  # type: ignore[misc]

    def test_propagates_parse_errors(self) -> None:
        with pytest.raises(LockfileParseError, match="line 2"):
            audit_lock_lines(["a==1", "b==1 --hash=sha256:zz"])

    def test_rejects_string_input(self) -> None:
        with pytest.raises(TypeError):
            audit_lock_lines("a==1")  # type: ignore[arg-type]
