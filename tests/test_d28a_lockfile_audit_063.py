import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_063 import (
    DuplicateGroup,
    HashCoverage,
    LockAudit,
    LockEntry,
    LockfileFormatError,
    audit_lock_text,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lock_text,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


class TestParseHappyPath(unittest.TestCase):
    def test_pinned_entry_with_hashes(self) -> None:
        text = f"requests==2.31.0 \\\n    --hash={H1} \\\n    --hash={H2}\n"
        (entry,) = parse_lock_text(text)
        self.assertEqual(entry.name, "requests")
        self.assertEqual(entry.version, "2.31.0")
        self.assertEqual(entry.specifier, "==2.31.0")
        self.assertEqual(entry.hashes, (H1, H2))
        self.assertEqual(entry.line, 1)
        self.assertTrue(entry.is_pinned)

    def test_triple_equals_pin_is_exact(self) -> None:
        (entry,) = parse_lock_text("foo===1.0.0\n")
        self.assertEqual(entry.version, "1.0.0")

    def test_extras_and_markers_are_ignored_for_version(self) -> None:
        (entry,) = parse_lock_text("uvicorn[standard]==0.30.1; python_version >= '3.9'\n")
        self.assertEqual(entry.name, "uvicorn")
        self.assertEqual(entry.version, "0.30.1")
        self.assertEqual(entry.specifier, "==0.30.1")

    def test_comments_and_blank_lines_skipped_with_line_numbers(self) -> None:
        text = "# header\n\n   \nclick==8.1.7  # pinned\n  # indented comment\nrich==13.7.1\n"
        entries = parse_lock_text(text)
        self.assertEqual([e.name for e in entries], ["click", "rich"])
        self.assertEqual([e.line for e in entries], [4, 6])

    def test_hash_after_inline_comment_is_kept_in_order(self) -> None:
        text = f"pkg==1.0 --hash={H1} # note\n"
        (entry,) = parse_lock_text(text)
        self.assertEqual(entry.hashes, (H1,))

    def test_crlf_line_endings(self) -> None:
        entries = parse_lock_text("a==1\r\nb==2\r\n")
        self.assertEqual([(e.name, e.version) for e in entries], [("a", "1"), ("b", "2")])

    def test_continuation_reports_first_physical_line(self) -> None:
        text = f"\n# c\npkg==1 \\\n  --hash={H1}\n"
        (entry,) = parse_lock_text(text)
        self.assertEqual(entry.line, 3)

    def test_entries_are_frozen_dataclasses(self) -> None:
        (entry,) = parse_lock_text("a==1\n")
        self.assertIsInstance(entry, LockEntry)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.name = "other"  # type: ignore[misc]


class TestUnpinned(unittest.TestCase):
    def test_range_wildcard_and_multi_clause_are_unpinned(self) -> None:
        text = "a>=1.0\nb==1.*\nc==1.0,<2\nd~=2.1\ne\n"
        entries = parse_lock_text(text)
        self.assertEqual([e.name for e in find_unpinned(entries)], ["a", "b", "c", "d", "e"])

    def test_pin_is_not_reported(self) -> None:
        self.assertEqual(find_unpinned(parse_lock_text("a==1.0\n")), ())

    def test_not_equal_is_unpinned(self) -> None:
        (entry,) = parse_lock_text("a!=1.0\n")
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, "!=1.0")

    def test_direct_url_reference_is_unpinned_and_url_not_stored(self) -> None:
        (entry,) = parse_lock_text("pkg @ https://user:secret@example.com/pkg.whl\n")
        self.assertEqual(entry.name, "pkg")
        self.assertIsNone(entry.version)
        self.assertNotIn("secret", repr(entry))

    def test_unpinned_sorted_by_line(self) -> None:
        entries = parse_lock_text("z>=1\na==1\nm\n")
        self.assertEqual([e.line for e in find_unpinned(entries)], [1, 3])


class TestDuplicates(unittest.TestCase):
    def test_duplicate_names_grouped_with_normalization(self) -> None:
        text = "Foo_Bar==1.0\nfoo-bar==1.0\nbaz==2\n"
        groups = find_duplicates(parse_lock_text(text))
        self.assertEqual(groups, (DuplicateGroup(name="foo-bar", lines=(1, 2)),))

    def test_no_duplicates_returns_empty_tuple(self) -> None:
        self.assertEqual(find_duplicates(parse_lock_text("a==1\nb==1\n")), ())

    def test_groups_sorted_by_name(self) -> None:
        text = "zeta==1\nzeta==2\nalpha==1\nalpha==2\n"
        names = [g.name for g in find_duplicates(parse_lock_text(text))]
        self.assertEqual(names, ["alpha", "zeta"])

    def test_three_way_duplicate_lists_all_lines(self) -> None:
        (group,) = find_duplicates(parse_lock_text("a==1\nb==1\na==2\na==3\n"))
        self.assertEqual(group.lines, (1, 3, 4))


class TestHashCoverage(unittest.TestCase):
    def test_ratio_counts_hashed_entries(self) -> None:
        text = f"a==1 --hash={H1}\nb==1\nc==1 --hash={H2}\nd==1\n"
        cov = hash_coverage(parse_lock_text(text))
        self.assertEqual(cov, HashCoverage(total=4, hashed=2, ratio=0.5))

    def test_empty_input_has_zero_ratio(self) -> None:
        self.assertEqual(hash_coverage(()), HashCoverage(total=0, hashed=0, ratio=0.0))

    def test_full_coverage_is_exactly_one(self) -> None:
        cov = hash_coverage(parse_lock_text(f"a==1 --hash={H1}\n"))
        self.assertEqual(cov.ratio, 1.0)

    def test_no_hashes_is_zero(self) -> None:
        self.assertEqual(hash_coverage(parse_lock_text("a==1\n")).ratio, 0.0)


class TestAuditLockText(unittest.TestCase):
    def test_combined_audit(self) -> None:
        text = f"B==1 --hash={H1}\nb>=2\nlonely\n"
        result = audit_lock_text(text)
        self.assertIsInstance(result, LockAudit)
        self.assertEqual(len(result.entries), 3)
        self.assertEqual([e.name for e in result.unpinned], ["b", "lonely"])
        self.assertEqual(result.duplicates, (DuplicateGroup(name="b", lines=(1, 2)),))
        self.assertEqual(result.coverage.hashed, 1)
        self.assertEqual(result.coverage.total, 3)

    def test_empty_text_produces_empty_audit(self) -> None:
        result = audit_lock_text("")
        self.assertEqual(result.entries, ())
        self.assertEqual(result.unpinned, ())
        self.assertEqual(result.duplicates, ())
        self.assertEqual(result.coverage, HashCoverage(total=0, hashed=0, ratio=0.0))

    def test_only_comments_is_empty(self) -> None:
        self.assertEqual(audit_lock_text("# nothing\n\n").entries, ())

    def test_output_is_deterministic(self) -> None:
        text = "b==1\na==1\nb==2\na>=1\n"
        self.assertEqual(audit_lock_text(text), audit_lock_text(text))


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Zope.Interface__X-y"), "zope-interface-x-y")

    def test_surrounding_whitespace_is_trimmed(self) -> None:
        self.assertEqual(normalize_name("  Django "), "django")

    def test_empty_name_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "must not be empty"):
            normalize_name("   ")

    def test_non_str_name_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "must be a str"):
            normalize_name(3)  # type: ignore[arg-type]


class TestInvalidInput(unittest.TestCase):
    def test_non_str_text_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "lock text must be a str"):
            parse_lock_text(b"a==1")  # type: ignore[arg-type]

    def test_none_text_rejected(self) -> None:
        with self.assertRaises(LockfileFormatError):
            audit_lock_text(None)  # type: ignore[arg-type]

    def test_option_line_rejected_with_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 2: option lines"):
            parse_lock_text("a==1\n--index-url https://x\n")

    def test_editable_line_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 1"):
            parse_lock_text("-e ./local\n")

    def test_missing_name_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 3: missing or invalid"):
            parse_lock_text("a==1\n\n==2.0\n")

    def test_invalid_name_character_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 1: missing or invalid"):
            parse_lock_text("bad$name==1\n")

    def test_malformed_hash_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "line 1: malformed --hash"):
            parse_lock_text("a==1 --hash=sha256:zz-not-hex\n")

    def test_hash_without_digest_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "malformed --hash"):
            parse_lock_text("a==1 --hash=\n")

    def test_stray_token_after_hash_rejected(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "unsupported option"):
            parse_lock_text(f"a==1 --hash={H1} extra\n")

    def test_error_message_does_not_echo_url(self) -> None:
        with self.assertRaises(LockfileFormatError) as ctx:
            parse_lock_text("--extra-index-url https://user:pw@host/simple\n")
        self.assertNotIn("pw", str(ctx.exception))

    def test_entries_must_be_sequence_not_str(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "tuple or list"):
            find_unpinned("a==1")  # type: ignore[arg-type]

    def test_entries_must_contain_lock_entries(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "only LockEntry"):
            find_duplicates(["a==1"])  # type: ignore[list-item]

    def test_hash_coverage_rejects_non_entries(self) -> None:
        with self.assertRaisesRegex(LockfileFormatError, "only LockEntry"):
            hash_coverage([None])  # type: ignore[list-item]

    def test_lock_format_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LockfileFormatError, ValueError))


if __name__ == "__main__":
    unittest.main()
