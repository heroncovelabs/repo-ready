import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_133 import (
    DuplicateGroup,
    LockEntry,
    LockfileAuditError,
    LockfileReport,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lock_line,
    parse_lockfile,
)

H64A = "a" * 64
H64B = "b" * 64
HASH_A = f"--hash=sha256:{H64A}"
HASH_B = f"--hash=sha256:{H64B}"


def _entry(name: str, version: str | None = "1.0", hashes: tuple[str, ...] = (), line: int = 1) -> LockEntry:
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        specifier=f"=={version}" if version else "",
        version=version,
        hashes=hashes,
        line_number=line,
    )


class TestNormalizeName(unittest.TestCase):
    def test_lowercases_and_collapses_separators(self) -> None:
        self.assertEqual(normalize_name("Foo_Bar.baz--qux"), "foo-bar-baz-qux")

    def test_single_char_name_is_valid(self) -> None:
        self.assertEqual(normalize_name("a"), "a")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(None)  # type: ignore[arg-type]

    def test_rejects_invalid_name(self) -> None:
        for bad in ("", "-foo", "foo bar", "foo/bar", "_x"):
            with self.subTest(name=bad), self.assertRaises(LockfileAuditError):
                normalize_name(bad)


class TestParseLockLine(unittest.TestCase):
    def test_pinned_with_one_hash(self) -> None:
        entry = parse_lock_line(f"pytest==9.1.1 {HASH_A}", 3)
        assert entry is not None
        self.assertEqual(entry.name, "pytest")
        self.assertEqual(entry.version, "9.1.1")
        self.assertEqual(entry.specifier, "==9.1.1")
        self.assertEqual(entry.hashes, (HASH_A.removeprefix("--hash="),))
        self.assertEqual(entry.line_number, 3)
        self.assertTrue(entry.is_pinned)
        self.assertTrue(entry.has_hashes)

    def test_arbitrary_equality_operator_is_pinned(self) -> None:
        entry = parse_lock_line("pkg===1.0.0a1")
        assert entry is not None
        self.assertEqual(entry.version, "1.0.0a1")

    def test_multiple_hashes_keep_order(self) -> None:
        entry = parse_lock_line(f"pkg==1.0 {HASH_B} {HASH_A}")
        assert entry is not None
        self.assertEqual(entry.hashes, (f"sha256:{H64B}", f"sha256:{H64A}"))

    def test_sha512_length_checked(self) -> None:
        digest = "c" * 128
        entry = parse_lock_line(f"pkg==1.0 --hash=sha512:{digest}")
        assert entry is not None
        self.assertEqual(entry.hashes, (f"sha512:{digest}",))

    def test_extras_are_stripped_from_name(self) -> None:
        entry = parse_lock_line("requests[socks,security]==2.31.0")
        assert entry is not None
        self.assertEqual(entry.name, "requests")
        self.assertEqual(entry.version, "2.31.0")

    def test_environment_marker_is_ignored(self) -> None:
        entry = parse_lock_line('colorama==0.4.6; sys_platform == "win32"')
        assert entry is not None
        self.assertEqual(entry.version, "0.4.6")

    def test_inline_comment_is_ignored(self) -> None:
        entry = parse_lock_line("pkg==1.0  # pinned for CI")
        assert entry is not None
        self.assertEqual(entry.version, "1.0")

    def test_blank_and_comment_lines_return_none(self) -> None:
        for line in ("", "   ", "# comment", "    # indented comment"):
            with self.subTest(line=line):
                self.assertIsNone(parse_lock_line(line))

    def test_unpinned_range_has_no_version(self) -> None:
        entry = parse_lock_line("pkg>=1.0,<2")
        assert entry is not None
        self.assertIsNone(entry.version)
        self.assertFalse(entry.is_pinned)
        self.assertEqual(entry.specifier, ">=1.0,<2")

    def test_wildcard_equality_is_unpinned(self) -> None:
        entry = parse_lock_line("pkg==1.*")
        assert entry is not None
        self.assertFalse(entry.is_pinned)

    def test_bare_name_is_unpinned_without_hashes(self) -> None:
        entry = parse_lock_line("pkg")
        assert entry is not None
        self.assertFalse(entry.is_pinned)
        self.assertFalse(entry.has_hashes)
        self.assertEqual(entry.specifier, "")

    def test_compatible_release_is_unpinned(self) -> None:
        entry = parse_lock_line("pkg~=1.4")
        assert entry is not None
        self.assertFalse(entry.is_pinned)

    def test_entry_is_frozen(self) -> None:
        entry = _entry("pkg")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.version = "2.0"  # type: ignore[misc]

    def test_rejects_non_str_line(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_line(b"pkg==1.0")  # type: ignore[arg-type]

    def test_rejects_invalid_line_number(self) -> None:
        for bad in (0, -1, True, "1", 1.5):
            with self.subTest(line_number=bad), self.assertRaises(LockfileAuditError):
                parse_lock_line("pkg==1.0", bad)  # type: ignore[arg-type]

    def test_rejects_option_lines(self) -> None:
        for line in ("--index-url https://example.invalid/simple", "-r other.txt", "-e ."):
            with self.subTest(line=line), self.assertRaises(LockfileAuditError) as ctx:
                parse_lock_line(line, 7)
            self.assertIn("line 7", str(ctx.exception))
            self.assertNotIn("example.invalid", str(ctx.exception))

    def test_rejects_unsupported_option_after_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "unsupported option '--foo'"):
            parse_lock_line("pkg==1.0 --foo=bar")

    def test_rejects_malformed_hash(self) -> None:
        for bad in ("--hash=md5:abc", "--hash=sha256:xyz", "--hash=sha256", "--hash="):
            with self.subTest(option=bad), self.assertRaisesRegex(LockfileAuditError, "malformed hash"):
                parse_lock_line(f"pkg==1.0 {bad}", 2)

    def test_rejects_wrong_digest_length(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "sha256 digest has wrong length"):
            parse_lock_line("pkg==1.0 --hash=sha256:abcd", 4)

    def test_rejects_hash_without_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "options are not supported"):
            parse_lock_line(f"{HASH_A}")

    def test_rejects_marker_without_requirement(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "missing requirement"):
            parse_lock_line('; sys_platform == "win32"', 6)

    def test_rejects_malformed_requirement_name(self) -> None:
        with self.assertRaises(LockfileAuditError):
            parse_lock_line("-bad==1.0")

    def test_rejects_malformed_specifier(self) -> None:
        for bad in ("pkg==", "pkg foo", "pkg[extra", "pkg 1.0", "pkg==1.0,"):
            with self.subTest(line=bad), self.assertRaisesRegex(LockfileAuditError, "line 9"):
                parse_lock_line(bad, 9)

    def test_error_message_does_not_echo_raw_line(self) -> None:
        secret = "https://user:token@example.invalid/x"
        with self.assertRaises(LockfileAuditError) as ctx:
            parse_lock_line(f"pkg==1.0 --hash=md5:{secret}", 5)
        self.assertNotIn("token", str(ctx.exception))


class TestParseLockfile(unittest.TestCase):
    def test_empty_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_lockfile(""), ())

    def test_comment_only_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_lockfile("# a\n\n# b\n"), ())

    def test_file_order_and_line_numbers_preserved(self) -> None:
        text = f"# header\nzeta==1.0 {HASH_A}\n\nalpha==2.0\n"
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])
        self.assertEqual([e.line_number for e in entries], [2, 4])

    def test_backslash_continuation_joins_lines(self) -> None:
        text = f"pkg==1.0 \\\n    {HASH_A} \\\n    {HASH_B}\nother==2.0\n"
        entries = parse_lockfile(text)
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(entries[0].hashes), 2)
        self.assertEqual(entries[0].line_number, 1)
        self.assertEqual(entries[1].line_number, 4)

    def test_trailing_continuation_at_eof_is_processed(self) -> None:
        entries = parse_lockfile("pkg==1.0 \\")
        self.assertEqual(entries[0].name, "pkg")

    def test_crlf_line_endings(self) -> None:
        entries = parse_lockfile("a==1.0\r\nb==2.0\r\n")
        self.assertEqual([e.name for e in entries], ["a", "b"])

    def test_malformed_line_reports_its_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line 3"):
            parse_lockfile("a==1.0\nb==2.0\nc==\n")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile(None)  # type: ignore[arg-type]


class TestFindUnpinned(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_all_pinned(self) -> None:
        self.assertEqual(find_unpinned([_entry("a"), _entry("b")]), ())

    def test_sorted_by_normalized_name_then_line(self) -> None:
        entries = [
            _entry("Zed", None, line=1),
            _entry("alpha_one", None, line=5),
            _entry("alpha-one", None, line=2),
            _entry("beta", "1.0", line=3),
        ]
        result = find_unpinned(entries)
        self.assertEqual([(e.name, e.line_number) for e in result],
                         [("alpha-one", 2), ("alpha_one", 5), ("Zed", 1)])

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned(["pkg"])  # type: ignore[list-item]


class TestFindDuplicates(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates([_entry("a"), _entry("b")]), ())

    def test_normalized_names_collide(self) -> None:
        entries = [_entry("Foo_Bar", "1.0", line=1), _entry("foo-bar", "1.0", line=2)]
        groups = find_duplicates(entries)
        self.assertEqual(len(groups), 1)
        self.assertIsInstance(groups[0], DuplicateGroup)
        self.assertEqual(groups[0].normalized_name, "foo-bar")
        self.assertEqual([e.line_number for e in groups[0].entries], [1, 2])

    def test_groups_sorted_by_name(self) -> None:
        entries = [
            _entry("zz", line=1), _entry("aa", line=2), _entry("zz", line=3), _entry("aa", line=4),
        ]
        self.assertEqual([g.normalized_name for g in find_duplicates(entries)], ["aa", "zz"])

    def test_differing_versions_still_reported(self) -> None:
        entries = [_entry("pkg", "1.0", line=1), _entry("pkg", "2.0", line=2)]
        self.assertEqual(len(find_duplicates(entries)[0].entries), 2)

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates([None])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(hash_coverage([]), 0.0)

    def test_none_hashed_is_zero(self) -> None:
        self.assertEqual(hash_coverage([_entry("a"), _entry("b")]), 0.0)

    def test_all_hashed_is_one(self) -> None:
        self.assertEqual(hash_coverage([_entry("a", hashes=(H64A,))]), 1.0)

    def test_partial_ratio(self) -> None:
        entries = [_entry("a", hashes=(H64A,)), _entry("b"), _entry("c", hashes=(H64B,)), _entry("d")]
        self.assertEqual(hash_coverage(entries), 0.5)

    def test_multiple_hashes_count_once(self) -> None:
        self.assertEqual(hash_coverage([_entry("a", hashes=(H64A, H64B))]), 1.0)

    def test_unpinned_entries_count_toward_denominator(self) -> None:
        entries = [_entry("a", None, hashes=(H64A,)), _entry("b", None)]
        self.assertEqual(hash_coverage(entries), 0.5)

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage([1])  # type: ignore[list-item]


class TestAuditLockfile(unittest.TestCase):
    def test_empty_text(self) -> None:
        report = audit_lockfile("")
        self.assertIsInstance(report, LockfileReport)
        self.assertEqual(report.entries, ())
        self.assertEqual(report.unpinned, ())
        self.assertEqual(report.duplicates, ())
        self.assertEqual(report.hashed_count, 0)
        self.assertEqual(report.hash_coverage, 0.0)

    def test_mixed_report(self) -> None:
        text = "\n".join([
            "# lock",
            f"Requests==2.31.0 {HASH_A}",
            "requests==2.31.0",
            "idna>=3",
            f"pytest==9.1.1 {HASH_B}",
        ])
        report = audit_lockfile(text)
        self.assertEqual(len(report.entries), 4)
        self.assertEqual([e.name for e in report.unpinned], ["idna"])
        self.assertEqual(len(report.duplicates), 1)
        self.assertEqual(report.duplicates[0].normalized_name, "requests")
        self.assertEqual(report.hashed_count, 2)
        self.assertEqual(report.hash_coverage, 0.5)

    def test_is_deterministic(self) -> None:
        text = f"b==1\na==1 {HASH_A}\nb==2\n"
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))

    def test_propagates_parse_error(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line 2"):
            audit_lockfile("a==1.0\n--index-url x\n")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            audit_lockfile(1)  # type: ignore[arg-type]


class TestRepositoryLockfile(unittest.TestCase):
    def test_repo_requirements_lock_is_fully_pinned_and_hashed(self) -> None:
        from pathlib import Path

        text = (Path(__file__).resolve().parent.parent / "requirements.lock").read_text(encoding="utf-8")
        report = audit_lockfile(text)
        self.assertTrue(report.entries)
        self.assertEqual(report.unpinned, ())
        self.assertEqual(report.duplicates, ())
        self.assertEqual(report.hash_coverage, 1.0)


if __name__ == "__main__":
    unittest.main()
