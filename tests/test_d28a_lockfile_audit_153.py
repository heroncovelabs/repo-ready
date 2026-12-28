import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_153 import (
    DuplicateGroup,
    HashCoverage,
    LockEntry,
    LockfileFormatError,
    audit_lock_text,
    canonical_name,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    parse_lock_lines,
    parse_lock_text,
)

H = "--hash=sha256:" + "a" * 64


class TestParsePinnedLines(unittest.TestCase):
    def test_pinned_hashed_line(self) -> None:
        (entry,) = parse_lock_lines([f"pytest==9.1.1 {H}"])
        self.assertEqual(entry.name, "pytest")
        self.assertEqual(entry.version, "9.1.1")
        self.assertEqual(entry.specifier, "==9.1.1")
        self.assertEqual(entry.hashes, ("sha256:" + "a" * 64,))
        self.assertEqual(entry.line, 1)

    def test_triple_equals_is_exact(self) -> None:
        (entry,) = parse_lock_lines(["foo===1.0"])
        self.assertEqual(entry.version, "1.0")

    def test_multiple_hashes_keep_file_order(self) -> None:
        h2 = "--hash=sha512:" + "B" * 128
        (entry,) = parse_lock_lines([f"foo==1.0 {H} {h2}"])
        self.assertEqual(entry.hashes, ("sha256:" + "a" * 64, "sha512:" + "B" * 128))

    def test_backslash_continuation_joins_hash_lines(self) -> None:
        lines = ["foo==1.0 \\", f"    {H} \\", "    --hash=sha256:" + "b" * 64]
        (entry,) = parse_lock_lines(lines)
        self.assertEqual(len(entry.hashes), 2)
        self.assertEqual(entry.line, 1)

    def test_continuation_then_next_record_line_numbers(self) -> None:
        lines = ["foo==1.0 \\", f"    {H}", "bar==2.0"]
        entries = parse_lock_lines(lines)
        self.assertEqual([e.line for e in entries], [1, 3])

    def test_marker_is_ignored_for_version(self) -> None:
        (entry,) = parse_lock_lines([f'colorama==0.4.6 ; sys_platform == "win32" {H}'])
        self.assertEqual(entry.version, "0.4.6")
        self.assertEqual(len(entry.hashes), 1)

    def test_inline_comment_is_stripped(self) -> None:
        (entry,) = parse_lock_lines(["foo==1.0  # via bar"])
        self.assertEqual(entry.version, "1.0")
        self.assertEqual(entry.hashes, ())

    def test_comments_and_blank_lines_are_skipped(self) -> None:
        lines = ["# header", "", "   ", "    # indented comment", "foo==1.0"]
        entries = parse_lock_lines(lines)
        self.assertEqual([e.name for e in entries], ["foo"])
        self.assertEqual(entries[0].line, 5)

    def test_crlf_line_endings(self) -> None:
        entries = parse_lock_text("foo==1.0\r\nbar==2.0\r\n")
        self.assertEqual([e.name for e in entries], ["foo", "bar"])

    def test_empty_inputs_give_no_entries(self) -> None:
        self.assertEqual(parse_lock_lines([]), ())
        self.assertEqual(parse_lock_text(""), ())
        self.assertEqual(parse_lock_text("\n# only comments\n"), ())


class TestParseUnpinnedLines(unittest.TestCase):
    def test_range_specifier_is_unpinned(self) -> None:
        (entry,) = parse_lock_lines(["foo>=1.0,<2"])
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, ">=1.0,<2")

    def test_compatible_release_is_unpinned(self) -> None:
        (entry,) = parse_lock_lines(["foo~=1.4"])
        self.assertIsNone(entry.version)

    def test_wildcard_equals_is_unpinned(self) -> None:
        (entry,) = parse_lock_lines(["foo==1.0.*"])
        self.assertIsNone(entry.version)

    def test_bare_name_is_unpinned_with_empty_specifier(self) -> None:
        (entry,) = parse_lock_lines(["foo"])
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, "")

    def test_not_equal_is_unpinned(self) -> None:
        (entry,) = parse_lock_lines(["foo!=1.0"])
        self.assertIsNone(entry.version)


class TestMalformedRecords(unittest.TestCase):
    def assertFormatError(self, lines: list[str], fragment: str) -> None:
        with self.assertRaises(LockfileFormatError) as ctx:
            parse_lock_lines(lines)
        self.assertIn(fragment, str(ctx.exception))

    def test_non_string_line_rejected_with_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 2: expected str, not int"):
            parse_lock_lines(["foo==1.0", 5])  # type: ignore[list-item]

    def test_single_string_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "not a single string"):
            parse_lock_lines("foo==1.0")  # type: ignore[arg-type]

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(LockfileFormatError):
            parse_lock_lines(None)  # type: ignore[arg-type]

    def test_parse_text_rejects_non_str(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "lock text must be str"):
            parse_lock_text(b"foo==1.0")  # type: ignore[arg-type]

    def test_option_line_rejected(self) -> None:
        self.assertFormatError(["--index-url https://u:p@example.com/simple"], "option lines")

    def test_missing_name_rejected(self) -> None:
        self.assertFormatError(["==1.0"], "line 1: missing or invalid package name")

    def test_invalid_leading_punctuation_name_rejected(self) -> None:
        self.assertFormatError(["_foo==1.0"], "missing or invalid package name")

    def test_unknown_option_rejected(self) -> None:
        self.assertFormatError(["foo==1.0 --global-option=x"], "unsupported option on package 'foo'")

    def test_malformed_hash_rejected(self) -> None:
        self.assertFormatError(["foo==1.0 --hash=sha256"], "unsupported option on package 'foo'")

    def test_specifier_after_hash_rejected(self) -> None:
        self.assertFormatError([f"foo {H} ==1.0"], "specifier after options on package 'foo'")

    def test_garbage_specifier_rejected(self) -> None:
        self.assertFormatError(["foo 1.0"], "invalid version specifier for package 'foo'")

    def test_error_message_does_not_echo_url(self) -> None:
        secret = "https://user:hunter2@example.com/simple"
        with self.assertRaises(LockfileFormatError) as ctx:
            parse_lock_lines([f"--index-url {secret}"])
        self.assertNotIn("hunter2", str(ctx.exception))


class TestCanonicalName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(canonical_name("Foo_Bar.baz--qux"), "foo-bar-baz-qux")

    def test_already_canonical_is_unchanged(self) -> None:
        self.assertEqual(canonical_name("pytest"), "pytest")

    def test_rejects_non_str(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "must be str"):
            canonical_name(3)  # type: ignore[arg-type]

    def test_rejects_empty(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "invalid package name"):
            canonical_name("")

    def test_rejects_trailing_separator(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "invalid package name"):
            canonical_name("foo-")


class TestFindUnpinned(unittest.TestCase):
    def test_reports_only_unpinned_in_sorted_order(self) -> None:
        entries = parse_lock_lines(["zeta>=1", "alpha==1.0", "Beta", "gamma~=2"])
        self.assertEqual([e.name for e in find_unpinned(entries)], ["Beta", "gamma", "zeta"])

    def test_empty_input(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_all_pinned(self) -> None:
        self.assertEqual(find_unpinned(parse_lock_lines(["a==1", "b==2"])), ())

    def test_rejects_non_entry(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "expected LockEntry, not str"):
            find_unpinned(["foo==1.0"])  # type: ignore[list-item]

    def test_rejects_single_string(self) -> None:
        with self.assertRaises(LockfileFormatError):
            find_unpinned("foo")  # type: ignore[arg-type]


class TestFindDuplicates(unittest.TestCase):
    def test_detects_pep503_equivalent_names(self) -> None:
        entries = parse_lock_lines(["Foo_Bar==1.0", "foo-bar==1.0", "other==2.0"])
        self.assertEqual(
            find_duplicates(entries),
            (DuplicateGroup(canonical="foo-bar", lines=(1, 2)),),
        )

    def test_groups_sorted_by_name_and_lines(self) -> None:
        entries = parse_lock_lines(["b==1", "a==1", "b==2", "a==2", "a==3"])
        groups = find_duplicates(entries)
        self.assertEqual([g.canonical for g in groups], ["a", "b"])
        self.assertEqual(groups[0].lines, (2, 4, 5))
        self.assertEqual(groups[1].lines, (1, 3))

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates(parse_lock_lines(["a==1", "b==1"])), ())

    def test_empty_input(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(LockfileFormatError):
            find_duplicates([None])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_partial_coverage_ratio(self) -> None:
        entries = parse_lock_lines([f"a==1 {H}", "b==1", "c==1", f"d==1 {H}"])
        self.assertEqual(hash_coverage(entries), HashCoverage(total=4, hashed=2, ratio=0.5))

    def test_full_coverage(self) -> None:
        entries = parse_lock_lines([f"a==1 {H}", f"b==1 {H}"])
        self.assertEqual(hash_coverage(entries).ratio, 1.0)

    def test_zero_coverage(self) -> None:
        self.assertEqual(hash_coverage(parse_lock_lines(["a==1"])).ratio, 0.0)

    def test_empty_lock_is_full_coverage(self) -> None:
        self.assertEqual(hash_coverage([]), HashCoverage(total=0, hashed=0, ratio=1.0))

    def test_ratio_is_float_for_thirds(self) -> None:
        entries = parse_lock_lines([f"a==1 {H}", "b==1", "c==1"])
        self.assertAlmostEqual(hash_coverage(entries).ratio, 1 / 3)

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(LockfileFormatError):
            hash_coverage([1])  # type: ignore[list-item]


class TestAuditLockText(unittest.TestCase):
    def test_clean_lock_is_ok(self) -> None:
        audit = audit_lock_text(f"a==1.0 {H}\nb==2.0 {H}\n")
        self.assertTrue(audit.ok)
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.coverage.ratio, 1.0)

    def test_reports_all_problem_kinds_with_issues(self) -> None:
        text = f"Foo_Bar>=1\nfoo-bar==2.0 {H}\nbaz==3.0\n"
        audit = audit_lock_text(text)
        self.assertFalse(audit.ok)
        self.assertEqual([e.line for e in audit.unpinned], [1])
        self.assertEqual(audit.duplicates, (DuplicateGroup(canonical="foo-bar", lines=(1, 2)),))
        self.assertEqual(audit.coverage, HashCoverage(total=3, hashed=1, ratio=1 / 3))
        self.assertIn("line 1: package 'Foo_Bar' is not pinned to an exact version", audit.issues)
        self.assertIn("duplicate package 'foo-bar' at lines 1, 2", audit.issues)
        self.assertIn("line 3: package 'baz' has no --hash", audit.issues)

    def test_empty_text(self) -> None:
        audit = audit_lock_text("")
        self.assertTrue(audit.ok)
        self.assertEqual(audit.entries, ())

    def test_malformed_text_raises(self) -> None:
        with self.assertRaises(LockfileFormatError):
            audit_lock_text("--index-url x")

    def test_deterministic_output(self) -> None:
        text = "b==1\na>=1\nb==2\n"
        self.assertEqual(audit_lock_text(text), audit_lock_text(text))

    def test_entry_order_is_file_order(self) -> None:
        audit = audit_lock_text("zeta==1\nalpha==1\n")
        self.assertEqual([e.name for e in audit.entries], ["zeta", "alpha"])


class TestDataclasses(unittest.TestCase):
    def test_entries_are_frozen(self) -> None:
        (entry,) = parse_lock_lines(["foo==1"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.version = "2"  # type: ignore[misc]

    def test_entry_properties(self) -> None:
        pinned, loose = parse_lock_lines([f"Foo_Bar==1 {H}", "baz>=1"])
        self.assertEqual(pinned.canonical, "foo-bar")
        self.assertTrue(pinned.is_pinned)
        self.assertTrue(pinned.is_hashed)
        self.assertFalse(loose.is_pinned)
        self.assertFalse(loose.is_hashed)

    def test_entry_is_constructible_directly(self) -> None:
        entry = LockEntry(name="x", version=None, specifier="", hashes=(), line=7)
        self.assertEqual(entry.line, 7)


if __name__ == "__main__":
    unittest.main()
