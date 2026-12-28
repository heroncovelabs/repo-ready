import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_113 import (
    DuplicatePackage,
    LockEntry,
    LockfileAudit,
    LockfileParseError,
    audit_lockfile_text,
    normalize_name,
    parse_lock_line,
    parse_lock_text,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


class TestParseLockLine(unittest.TestCase):
    def test_pinned_with_hash(self) -> None:
        entry = parse_lock_line(f"requests==2.31.0 --hash={H1}", 3)
        self.assertEqual(entry.name, "requests")
        self.assertEqual(entry.normalized_name, "requests")
        self.assertEqual(entry.version, "2.31.0")
        self.assertEqual(entry.hashes, (H1,))
        self.assertEqual(entry.line_number, 3)
        self.assertTrue(entry.pinned)
        self.assertTrue(entry.hashed)

    def test_triple_equals_pin(self) -> None:
        entry = parse_lock_line("pkg===1.0.0rc1")
        self.assertEqual(entry.version, "1.0.0rc1")

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        self.assertIsNone(parse_lock_line(""))
        self.assertIsNone(parse_lock_line("   \t  "))
        self.assertIsNone(parse_lock_line("# just a comment"))

    def test_inline_comment_is_removed(self) -> None:
        entry = parse_lock_line("six==1.16.0  # pinned for py2 shim")
        self.assertEqual(entry.version, "1.16.0")

    def test_environment_marker_is_ignored(self) -> None:
        entry = parse_lock_line('colorama==0.4.6 ; sys_platform == "win32"')
        self.assertEqual(entry.version, "0.4.6")

    def test_extras_are_accepted(self) -> None:
        entry = parse_lock_line("httpx[http2,socks]==0.27.0")
        self.assertEqual(entry.name, "httpx")
        self.assertEqual(entry.version, "0.27.0")

    def test_bare_name_is_unpinned(self) -> None:
        entry = parse_lock_line("requests")
        self.assertIsNone(entry.version)
        self.assertFalse(entry.pinned)

    def test_range_operators_are_unpinned(self) -> None:
        for spec in ("foo>=1.0", "foo~=1.2", "foo!=2.0", "foo<3", "foo==1.0,<2"):
            with self.subTest(spec=spec):
                self.assertFalse(parse_lock_line(spec).pinned)

    def test_direct_url_is_unpinned(self) -> None:
        entry = parse_lock_line("mylib @ https://example.invalid/mylib.whl")
        self.assertIsNone(entry.version)

    def test_hash_digest_is_lowercased_and_deduplicated(self) -> None:
        upper = "sha256:" + "A" * 64
        entry = parse_lock_line(f"foo==1 --hash={upper} --hash={upper.lower()}")
        self.assertEqual(entry.hashes, (H1,))

    def test_sha384_and_sha512_digests_are_valid(self) -> None:
        h384 = "sha384:" + "c" * 96
        h512 = "sha512:" + "d" * 128
        entry = parse_lock_line(f"foo==1 --hash={h384} --hash={h512}")
        self.assertEqual(entry.hashes, (h384, h512))

    def test_entry_is_frozen_dataclass(self) -> None:
        entry = parse_lock_line("foo==1")
        self.assertIsInstance(entry, LockEntry)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            entry.version = "2"  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_line(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_lock_line(b"foo==1")  # type: ignore[arg-type]

    def test_rejects_invalid_line_number(self) -> None:
        for bad in (0, -1, True, "1", 1.0):
            with self.subTest(line_number=bad):
                with self.assertRaises(ValueError):
                    parse_lock_line("foo==1", bad)  # type: ignore[arg-type]

    def test_rejects_overlong_line(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("a" * 5000)

    def test_rejects_control_characters(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1\x00")
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1\x07")

    def test_rejects_leading_marker_only_line(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("; python_version > '3'")

    def test_rejects_invalid_name(self) -> None:
        for bad in ("-foo==1", "foo bar==1", "fo$o==1", "_x==1"):
            with self.subTest(line=bad):
                with self.assertRaises(LockfileParseError):
                    parse_lock_line(bad)

    def test_rejects_option_lines(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("--index-url https://example.invalid/simple")

    def test_rejects_equals_without_version(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==")
        with self.assertRaises(LockfileParseError):
            parse_lock_line(f"foo== --hash={H1}")

    def test_rejects_unknown_trailing_token(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 --no-binary")
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 stray")

    def test_rejects_bad_hash_algorithm(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 --hash=md5:" + "a" * 32)

    def test_rejects_hash_without_separator(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 --hash=sha256" + "a" * 64)

    def test_rejects_wrong_digest_length(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 --hash=sha256:" + "a" * 63)

    def test_rejects_non_hex_digest(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1 --hash=sha256:" + "z" * 64)

    def test_error_messages_name_line_and_hide_raw_text(self) -> None:
        secret = "https://user:hunter2@example.invalid/simple"
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_line(f"--index-url {secret}", 7)
        message = str(ctx.exception)
        self.assertIn("line 7", message)
        self.assertNotIn("hunter2", message)


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Foo_Bar.baz"), "foo-bar-baz")
        self.assertEqual(normalize_name("a--__..b"), "a-b")

    def test_rejects_non_string_and_invalid(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            normalize_name("")
        with self.assertRaises(ValueError):
            normalize_name("bad name")


class TestParseLockText(unittest.TestCase):
    def test_empty_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_lock_text(""), ())

    def test_only_comments_yields_no_entries(self) -> None:
        self.assertEqual(parse_lock_text("# a\n\n# b\n"), ())

    def test_entries_keep_line_order_and_numbers(self) -> None:
        text = f"# header\nzeta==1 --hash={H1}\n\nalpha==2\n"
        entries = parse_lock_text(text)
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])
        self.assertEqual([e.line_number for e in entries], [2, 4])

    def test_backslash_continuation_joins_record(self) -> None:
        text = f"pkg==3 \\\n    --hash={H1} \\\n    --hash={H2}\n"
        entries = parse_lock_text(text)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].line_number, 1)
        self.assertEqual(entries[0].hashes, (H1, H2))

    def test_trailing_continuation_at_eof_is_parsed(self) -> None:
        entries = parse_lock_text("pkg==3 \\")
        self.assertEqual(entries[0].version, "3")

    def test_crlf_line_endings(self) -> None:
        entries = parse_lock_text("a==1\r\nb==2\r\n")
        self.assertEqual([e.name for e in entries], ["a", "b"])

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_text(None)  # type: ignore[arg-type]

    def test_malformed_line_reports_its_number(self) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_text("a==1\n-bad\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_malformed_continuation_reports_start_line(self) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_text("ok==1\nfoo==1 \\\n  --hash=md5:abc\n")
        self.assertIn("line 2", str(ctx.exception))

    def test_overlong_physical_line_rejected(self) -> None:
        with self.assertRaises(LockfileParseError):
            parse_lock_text("a" * 5000 + "\n")


class TestAuditLockfileText(unittest.TestCase):
    def test_empty_text_has_zero_coverage_and_no_findings(self) -> None:
        result = audit_lockfile_text("")
        self.assertIsInstance(result, LockfileAudit)
        self.assertEqual(result.entries, ())
        self.assertEqual(result.unpinned, ())
        self.assertEqual(result.duplicates, ())
        self.assertEqual(result.hash_coverage, 0.0)

    def test_full_coverage_when_every_entry_hashed(self) -> None:
        result = audit_lockfile_text(f"a==1 --hash={H1}\nb==2 --hash={H2}\n")
        self.assertEqual(result.hash_coverage, 1.0)

    def test_partial_coverage_ratio(self) -> None:
        result = audit_lockfile_text(f"a==1 --hash={H1}\nb==2\nc==3\nd==4\n")
        self.assertAlmostEqual(result.hash_coverage, 0.25)

    def test_zero_coverage_when_nothing_hashed(self) -> None:
        result = audit_lockfile_text("a==1\nb==2\n")
        self.assertEqual(result.hash_coverage, 0.0)

    def test_unpinned_entries_reported_in_line_order(self) -> None:
        result = audit_lockfile_text("z>=1\na==1\nm\n")
        self.assertEqual([e.name for e in result.unpinned], ["z", "m"])
        self.assertEqual([e.line_number for e in result.unpinned], [1, 3])

    def test_no_unpinned_when_all_exact(self) -> None:
        self.assertEqual(audit_lockfile_text("a==1\nb===2\n").unpinned, ())

    def test_duplicates_detected_across_normalized_names(self) -> None:
        result = audit_lockfile_text("Foo_Bar==1\nfoo-bar==1\nbaz==2\n")
        self.assertEqual(
            result.duplicates,
            (DuplicatePackage(normalized_name="foo-bar", line_numbers=(1, 2)),),
        )

    def test_duplicates_sorted_by_name_with_all_lines(self) -> None:
        text = "b==1\na==1\nb==2\na==2\nb==3\n"
        result = audit_lockfile_text(text)
        self.assertEqual(
            result.duplicates,
            (
                DuplicatePackage(normalized_name="a", line_numbers=(2, 4)),
                DuplicatePackage(normalized_name="b", line_numbers=(1, 3, 5)),
            ),
        )

    def test_no_duplicates_for_unique_names(self) -> None:
        self.assertEqual(audit_lockfile_text("a==1\nb==1\n").duplicates, ())

    def test_output_is_deterministic(self) -> None:
        text = f"x==1 --hash={H1}\nX==2\ny\n"
        self.assertEqual(audit_lockfile_text(text), audit_lockfile_text(text))

    def test_hash_coverage_counts_entries_not_hash_tokens(self) -> None:
        result = audit_lockfile_text(f"a==1 --hash={H1} --hash={H2}\nb==1\n")
        self.assertAlmostEqual(result.hash_coverage, 0.5)

    def test_malformed_input_propagates_parse_error(self) -> None:
        with self.assertRaises(LockfileParseError):
            audit_lockfile_text("a==1\nfoo==1 --hash=sha1:" + "a" * 40 + "\n")

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            audit_lockfile_text(["a==1"])  # type: ignore[arg-type]

    def test_lockfile_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LockfileParseError, ValueError))


if __name__ == "__main__":
    unittest.main()
