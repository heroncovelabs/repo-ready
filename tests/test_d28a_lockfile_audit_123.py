import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_lockfile_audit_123 import (
    DuplicateGroup,
    LockEntry,
    LockfileAudit,
    LockfileError,
    audit_lockfile,
    hash_coverage_ratio,
    normalize_name,
    parse_lock_line,
    parse_lockfile,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64
H512 = "sha512:" + "c" * 128
H384 = "sha384:" + "d" * 96


class TestParseLockLine(unittest.TestCase):
    def test_pinned_line_with_hash(self) -> None:
        entry = parse_lock_line(f"pytest==9.1.1 --hash={H1}", 3)
        self.assertEqual(
            entry,
            LockEntry(
                name="pytest",
                normalized_name="pytest",
                version="9.1.1",
                specifier="==9.1.1",
                hashes=(H1,),
                line_number=3,
            ),
        )
        self.assertTrue(entry.is_pinned)
        self.assertTrue(entry.is_hashed)

    def test_multiple_hashes_kept_in_order(self) -> None:
        entry = parse_lock_line(f"x==1.0 --hash={H1} --hash={H512}")
        self.assertEqual(entry.hashes, (H1, H512))

    def test_sha384_accepted(self) -> None:
        entry = parse_lock_line(f"x==1.0 --hash={H384}")
        self.assertEqual(entry.hashes, (H384,))

    def test_uppercase_hex_digest_is_lowercased(self) -> None:
        entry = parse_lock_line("x==1.0 --hash=sha256:" + "A" * 64)
        self.assertEqual(entry.hashes, ("sha256:" + "a" * 64,))

    def test_unhashed_pin(self) -> None:
        entry = parse_lock_line("six==1.16.0")
        self.assertEqual(entry.hashes, ())
        self.assertFalse(entry.is_hashed)
        self.assertTrue(entry.is_pinned)

    def test_bare_name_is_unpinned(self) -> None:
        entry = parse_lock_line("requests")
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, "")
        self.assertFalse(entry.is_pinned)

    def test_range_specifier_is_unpinned(self) -> None:
        entry = parse_lock_line("requests>=2.0")
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, ">=2.0")
        self.assertFalse(entry.is_pinned)

    def test_compatible_release_is_unpinned(self) -> None:
        self.assertFalse(parse_lock_line("django~=4.2").is_pinned)

    def test_wildcard_equals_is_unpinned(self) -> None:
        entry = parse_lock_line("numpy==1.*")
        self.assertIsNone(entry.version)
        self.assertEqual(entry.specifier, "==1.*")

    def test_arbitrary_equal_is_pinned(self) -> None:
        entry = parse_lock_line("weird===1.0")
        self.assertEqual(entry.version, "1.0")
        self.assertTrue(entry.is_pinned)

    def test_extras_are_dropped_from_name(self) -> None:
        entry = parse_lock_line("requests[socks,security]==2.31.0")
        self.assertEqual(entry.name, "requests")
        self.assertEqual(entry.version, "2.31.0")

    def test_environment_marker_is_ignored(self) -> None:
        entry = parse_lock_line('colorama==0.4.6 ; sys_platform == "win32"')
        self.assertEqual(entry.version, "0.4.6")

    def test_marker_before_hash_keeps_hash(self) -> None:
        entry = parse_lock_line(f'colorama==0.4.6 ; sys_platform == "win32" --hash={H1}')
        self.assertEqual(entry.hashes, (H1,))

    def test_inline_comment_is_stripped(self) -> None:
        entry = parse_lock_line(f"x==1.0 --hash={H1}  # pinned by hand")
        self.assertEqual(entry.hashes, (H1,))

    def test_blank_and_comment_lines_return_none(self) -> None:
        self.assertIsNone(parse_lock_line(""))
        self.assertIsNone(parse_lock_line("    "))
        self.assertIsNone(parse_lock_line("# just a comment"))
        self.assertIsNone(parse_lock_line("   # indented comment"))

    def test_entry_is_frozen(self) -> None:
        entry = parse_lock_line("x==1.0")
        with self.assertRaises(FrozenInstanceError):
            entry.version = "2.0"  # type: ignore[misc]

    def test_non_str_line_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_line(None)  # type: ignore[arg-type]

    def test_bool_line_number_is_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_line("x==1", True)  # type: ignore[arg-type]

    def test_zero_line_number_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            parse_lock_line("x==1", 0)

    def test_option_line_is_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lock_line("--index-url https://example.invalid", 7)
        self.assertIn("line 7", str(ctx.exception))

    def test_missing_name_is_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("==1.0")

    def test_invalid_name_is_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lock_line("bad name==1.0", 2)
        self.assertIn("line 2", str(ctx.exception))

    def test_name_with_leading_punctuation_is_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("-x==1.0")

    def test_unterminated_extras_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("requests[socks==1.0")

    def test_empty_extras_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("requests[]==1.0")

    def test_trailing_garbage_after_extras_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("requests[socks]junk==1.0")

    def test_invalid_operator_text_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("x==1.0 extra-words")

    def test_empty_version_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("x==")

    def test_invalid_version_characters_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("x==1.0$")

    def test_hash_without_colon_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lock_line("x==1.0 --hash=deadbeef", 4)
        self.assertIn("line 4", str(ctx.exception))

    def test_unsupported_hash_algorithm_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lock_line("x==1.0 --hash=md5:" + "a" * 32)
        self.assertIn("md5", str(ctx.exception))

    def test_short_sha256_digest_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lock_line("x==1.0 --hash=sha256:abc")
        self.assertIn("64", str(ctx.exception))

    def test_non_hex_digest_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("x==1.0 --hash=sha256:" + "g" * 64)

    def test_empty_hash_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line("x==1.0 --hash=")

    def test_hash_with_space_inside_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_lock_line(f"x==1.0 --hash={H1} extra --hash={H2}")


class TestNormalizeName(unittest.TestCase):
    def test_lowercases_and_collapses_separators(self) -> None:
        self.assertEqual(normalize_name("Zope.Interface_x"), "zope-interface-x")
        self.assertEqual(normalize_name("a__b..c--d"), "a-b-c-d")

    def test_single_char_name_is_valid(self) -> None:
        self.assertEqual(normalize_name("A"), "a")

    def test_invalid_names_rejected(self) -> None:
        for bad in ("", "-x", "x-", "a b", "a/b"):
            with self.subTest(name=bad), self.assertRaises(LockfileError):
                normalize_name(bad)

    def test_non_str_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(3)  # type: ignore[arg-type]


class TestHashCoverageRatio(unittest.TestCase):
    def test_fraction(self) -> None:
        self.assertEqual(hash_coverage_ratio(1, 4), 0.25)

    def test_full_and_zero_boundaries(self) -> None:
        self.assertEqual(hash_coverage_ratio(3, 3), 1.0)
        self.assertEqual(hash_coverage_ratio(0, 3), 0.0)

    def test_empty_is_zero(self) -> None:
        self.assertEqual(hash_coverage_ratio(0, 0), 0.0)

    def test_hashed_exceeding_total_rejected(self) -> None:
        with self.assertRaises(ValueError):
            hash_coverage_ratio(2, 1)

    def test_negative_rejected(self) -> None:
        with self.assertRaises(ValueError):
            hash_coverage_ratio(-1, 1)
        with self.assertRaises(ValueError):
            hash_coverage_ratio(0, -1)

    def test_non_int_rejected(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage_ratio(1.0, 2)  # type: ignore[arg-type]

    def test_bool_rejected(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage_ratio(True, 2)  # type: ignore[arg-type]


class TestParseLockfile(unittest.TestCase):
    def test_empty_text_gives_no_entries(self) -> None:
        self.assertEqual(parse_lockfile(""), ())

    def test_only_comments_and_blanks(self) -> None:
        self.assertEqual(parse_lockfile("# header\n\n   \n# more\n"), ())

    def test_file_order_and_line_numbers(self) -> None:
        text = "# header\n\nb==2.0\na==1.0\n"
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["b", "a"])
        self.assertEqual([e.line_number for e in entries], [3, 4])

    def test_backslash_continuation_joins_hashes(self) -> None:
        text = f"requests==2.31.0 \\\n    --hash={H1} \\\n    --hash={H2}\nsix==1.16.0\n"
        entries = parse_lockfile(text)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].hashes, (H1, H2))
        self.assertEqual(entries[0].line_number, 1)
        self.assertEqual(entries[1].line_number, 4)

    def test_trailing_continuation_at_eof_is_kept(self) -> None:
        entries = parse_lockfile(f"x==1.0 \\\n  --hash={H1}\\")
        self.assertEqual(entries[0].hashes, (H1,))

    def test_crlf_line_endings(self) -> None:
        entries = parse_lockfile("a==1.0\r\nb==2.0\r\n")
        self.assertEqual([e.name for e in entries], ["a", "b"])

    def test_malformed_line_reports_its_number(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile("a==1.0\n\nb==2.0 --hash=bogus\n")
        self.assertIn("line 3", str(ctx.exception))

    def test_non_str_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_lockfile(b"a==1.0")  # type: ignore[arg-type]


class TestAuditLockfile(unittest.TestCase):
    def test_empty_input(self) -> None:
        audit = audit_lockfile("")
        self.assertEqual(
            audit,
            LockfileAudit(
                entries=(),
                unpinned=(),
                duplicates=(),
                hashed_count=0,
                total_count=0,
                hash_coverage=0.0,
            ),
        )

    def test_fully_hashed_and_pinned(self) -> None:
        text = f"a==1.0 --hash={H1}\nb==2.0 --hash={H2}\n"
        audit = audit_lockfile(text)
        self.assertEqual(audit.unpinned, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.hashed_count, 2)
        self.assertEqual(audit.total_count, 2)
        self.assertEqual(audit.hash_coverage, 1.0)

    def test_hash_coverage_partial(self) -> None:
        text = f"a==1.0 --hash={H1}\nb==2.0\nc==3.0\nd==4.0 --hash={H2}\n"
        audit = audit_lockfile(text)
        self.assertEqual(audit.hashed_count, 2)
        self.assertEqual(audit.total_count, 4)
        self.assertEqual(audit.hash_coverage, 0.5)

    def test_unpinned_sorted_by_normalized_name_then_line(self) -> None:
        text = "Zed>=1\nalpha\nBeta.Gamma~=2\nalpha==1.0\nalpha>=0.5\n"
        audit = audit_lockfile(text)
        self.assertEqual(
            [(e.normalized_name, e.line_number) for e in audit.unpinned],
            [("alpha", 2), ("alpha", 5), ("beta-gamma", 3), ("zed", 1)],
        )

    def test_unpinned_entries_are_still_in_entries(self) -> None:
        audit = audit_lockfile("requests\nsix==1.16.0\n")
        self.assertEqual(len(audit.entries), 2)
        self.assertEqual([e.name for e in audit.unpinned], ["requests"])

    def test_duplicates_detected_with_pep503_names(self) -> None:
        text = "Foo_Bar==1.0\nfoo-bar==1.1\nfoo.bar==1.0\nbaz==2\n"
        audit = audit_lockfile(text)
        self.assertEqual(
            audit.duplicates,
            (
                DuplicateGroup(
                    normalized_name="foo-bar",
                    line_numbers=(1, 2, 3),
                    versions=("1.0", "1.1", "1.0"),
                ),
            ),
        )

    def test_duplicate_groups_sorted_by_name(self) -> None:
        text = "b==1\nb==2\na>=1\na\n"
        audit = audit_lockfile(text)
        self.assertEqual([g.normalized_name for g in audit.duplicates], ["a", "b"])
        self.assertEqual(audit.duplicates[0].versions, (">=1", None))

    def test_duplicate_is_not_flagged_for_distinct_names(self) -> None:
        audit = audit_lockfile("foo==1\nfoo-bar==1\n")
        self.assertEqual(audit.duplicates, ())

    def test_output_independent_of_repeat_runs(self) -> None:
        text = f"b>=1\na==1 --hash={H1}\nb==2\n"
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))

    def test_non_str_text_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_lockfile(None)  # type: ignore[arg-type]

    def test_malformed_input_propagates_error(self) -> None:
        with self.assertRaises(LockfileError):
            audit_lockfile("a==1.0\n@@@\n")


if __name__ == "__main__":
    unittest.main()
