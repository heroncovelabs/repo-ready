import unittest

from repo_ready.d28a_lockfile_audit_093 import (
    DuplicateGroup,
    LockEntry,
    LockfileParseError,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage_ratio,
    normalize_name,
    parse_lock_line,
    parse_lockfile,
)

H64 = "a" * 64
H64B = "b" * 64


def entry(name, version=None, hashes=(), line=1):
    return LockEntry(name=name, version=version, hashes=tuple(hashes), line_number=line)


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self):
        self.assertEqual(normalize_name("Foo_Bar.baz"), "foo-bar-baz")

    def test_collapses_separator_runs(self):
        self.assertEqual(normalize_name("a--__..b"), "a-b")

    def test_rejects_non_str(self):
        with self.assertRaises(TypeError):
            normalize_name(3)

    def test_rejects_invalid_name(self):
        for bad in ("", "-foo", "foo bar", "foo/bar"):
            with self.subTest(name=bad):
                with self.assertRaises(LockfileParseError):
                    normalize_name(bad)


class TestParseLockLineHappyPath(unittest.TestCase):
    def test_pinned_with_hash(self):
        e = parse_lock_line(f"pytest==9.1.1 --hash=sha256:{H64}", 4)
        self.assertEqual(e.name, "pytest")
        self.assertEqual(e.version, "9.1.1")
        self.assertEqual(e.hashes, (("sha256", H64),))
        self.assertEqual(e.line_number, 4)
        self.assertTrue(e.is_pinned)
        self.assertTrue(e.has_hashes)

    def test_multiple_hashes_keep_order(self):
        e = parse_lock_line(f"x==1.0 --hash=sha256:{H64} --hash=sha256:{H64B}")
        self.assertEqual(e.hashes, (("sha256", H64), ("sha256", H64B)))

    def test_hash_digest_lowercased(self):
        e = parse_lock_line(f"x==1.0 --hash=sha256:{'A' * 64}")
        self.assertEqual(e.hashes, (("sha256", "a" * 64),))

    def test_sha512_digest_length(self):
        e = parse_lock_line(f"x==1.0 --hash=sha512:{'c' * 128}")
        self.assertEqual(e.hashes[0][0], "sha512")

    def test_extras_are_accepted(self):
        e = parse_lock_line("requests[socks,security]==2.31.0")
        self.assertEqual(e.name, "requests")
        self.assertEqual(e.version, "2.31.0")

    def test_environment_marker_ignored(self):
        e = parse_lock_line('tomli==2.0.1 ; python_version < "3.11"')
        self.assertEqual(e.version, "2.0.1")

    def test_inline_comment_stripped(self):
        e = parse_lock_line("pluggy==1.6.0  # pinned")
        self.assertEqual(e.version, "1.6.0")

    def test_whitespace_around_operator(self):
        e = parse_lock_line("pkg == 1.0")
        self.assertEqual(e.version, "1.0")

    def test_bare_name_is_unpinned(self):
        e = parse_lock_line("requests")
        self.assertIsNone(e.version)
        self.assertFalse(e.is_pinned)
        self.assertFalse(e.has_hashes)

    def test_range_specifier_is_unpinned(self):
        for spec in ("foo>=1.0", "foo~=1.0", "foo!=1.0", "foo>1,<2", "foo===1.0"):
            with self.subTest(spec=spec):
                self.assertIsNone(parse_lock_line(spec).version)

    def test_wildcard_pin_is_unpinned_or_rejected(self):
        # "==1.*" is not an exact pin, so it must not count as pinned.
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1.*")

    def test_blank_and_comment_lines_return_none(self):
        for line in ("", "   ", "# comment", "   # indented comment"):
            with self.subTest(line=line):
                self.assertIsNone(parse_lock_line(line))


class TestParseLockLineErrors(unittest.TestCase):
    def test_rejects_non_str_line(self):
        with self.assertRaises(TypeError):
            parse_lock_line(b"foo==1.0")

    def test_rejects_bad_line_number(self):
        for bad in (0, -1, True, "1"):
            with self.subTest(line_number=bad):
                with self.assertRaises(ValueError):
                    parse_lock_line("foo==1.0", bad)

    def test_rejects_missing_name(self):
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_line("==1.0", 7)
        self.assertEqual(ctx.exception.line_number, 7)
        self.assertIn("line 7", str(ctx.exception))

    def test_rejects_unknown_specifier(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo 1.0")

    def test_rejects_empty_pin_version(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==")

    def test_rejects_invalid_pinned_version(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1.0/evil")

    def test_rejects_malformed_extras(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo[bar==1.0")

    def test_rejects_unsupported_option(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("-e git+https://example.invalid/x.git")
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1.0 --index-url https://example.invalid")

    def test_rejects_malformed_hash(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1.0 --hash=sha256")

    def test_rejects_non_hex_hash(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line(f"foo==1.0 --hash=sha256:{'z' * 64}")

    def test_rejects_unsupported_hash_algorithm(self):
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_line(f"foo==1.0 --hash=md5:{'a' * 32}")
        self.assertIn("unsupported hash algorithm", str(ctx.exception))

    def test_rejects_wrong_digest_length(self):
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lock_line("foo==1.0 --hash=sha256:" + "a" * 63)
        self.assertIn("64", str(ctx.exception))

    def test_rejects_control_characters(self):
        with self.assertRaises(LockfileParseError):
            parse_lock_line("foo==1.0\x00")


class TestParseLockfile(unittest.TestCase):
    def test_empty_text_gives_empty_tuple(self):
        self.assertEqual(parse_lockfile(""), ())

    def test_comments_only_gives_empty_tuple(self):
        self.assertEqual(parse_lockfile("# a\n\n# b\n"), ())

    def test_preserves_file_order_and_line_numbers(self):
        text = "# header\nzeta==1.0\n\nalpha==2.0\n"
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])
        self.assertEqual([e.line_number for e in entries], [2, 4])

    def test_error_reports_physical_line_number(self):
        text = "foo==1.0\n\nbad line here\n"
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lockfile(text)
        self.assertEqual(ctx.exception.line_number, 3)

    def test_rejects_non_str_text(self):
        with self.assertRaises(TypeError):
            parse_lockfile(None)

    def test_crlf_line_endings(self):
        entries = parse_lockfile("a==1.0\r\nb==2.0\r\n")
        self.assertEqual([e.name for e in entries], ["a", "b"])


class TestFindUnpinned(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(find_unpinned([]), ())

    def test_all_pinned(self):
        self.assertEqual(find_unpinned([entry("a", "1")]), ())

    def test_sorted_by_normalized_name_then_line(self):
        items = [
            entry("Zed", None, line=1),
            entry("alpha_x", None, line=5),
            entry("alpha-x", None, line=2),
            entry("beta", "1.0", line=3),
        ]
        result = find_unpinned(items)
        self.assertEqual([(e.name, e.line_number) for e in result],
                         [("alpha-x", 2), ("alpha_x", 5), ("Zed", 1)])

    def test_rejects_non_entry(self):
        with self.assertRaises(TypeError):
            find_unpinned(["foo==1.0"])


class TestFindDuplicates(unittest.TestCase):
    def test_empty_input(self):
        self.assertEqual(find_duplicates([]), ())

    def test_no_duplicates(self):
        self.assertEqual(find_duplicates([entry("a", "1"), entry("b", "1")]), ())

    def test_same_version_duplicate_detected(self):
        result = find_duplicates([entry("a", "1", line=1), entry("a", "1", line=2)])
        self.assertEqual(len(result), 1)
        self.assertIsInstance(result[0], DuplicateGroup)
        self.assertEqual(result[0].name, "a")
        self.assertEqual([e.line_number for e in result[0].entries], [1, 2])

    def test_normalized_names_match(self):
        result = find_duplicates([entry("Foo_Bar", "1", line=1), entry("foo-bar", "2", line=2)])
        self.assertEqual(result[0].name, "foo-bar")

    def test_groups_sorted_by_name(self):
        items = [
            entry("zeta", "1", line=1), entry("beta", "1", line=2),
            entry("zeta", "2", line=3), entry("beta", "2", line=4),
        ]
        result = find_duplicates(items)
        self.assertEqual([g.name for g in result], ["beta", "zeta"])

    def test_single_entry_is_not_duplicate(self):
        self.assertEqual(find_duplicates([entry("a", "1")]), ())


class TestHashCoverageRatio(unittest.TestCase):
    def test_empty_input_is_zero(self):
        self.assertEqual(hash_coverage_ratio([]), 0.0)

    def test_no_hashes_is_zero(self):
        self.assertEqual(hash_coverage_ratio([entry("a", "1")]), 0.0)

    def test_all_hashed_is_one(self):
        self.assertEqual(hash_coverage_ratio([entry("a", "1", [("sha256", H64)])]), 1.0)

    def test_partial_ratio(self):
        items = [entry("a", "1", [("sha256", H64)]), entry("b", "1")]
        self.assertEqual(hash_coverage_ratio(items), 0.5)

    def test_rejects_non_entry(self):
        with self.assertRaises(TypeError):
            hash_coverage_ratio([None])


class TestAuditLockfile(unittest.TestCase):
    def test_empty_text(self):
        audit = audit_lockfile("")
        self.assertEqual(audit.total, 0)
        self.assertEqual(audit.pinned_count, 0)
        self.assertEqual(audit.unpinned, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.hash_coverage, 0.0)

    def test_combined_report(self):
        text = (
            f"requests==2.31.0 --hash=sha256:{H64}\n"
            "Requests\n"
            "flask>=2\n"
            f"flask==3.0.0 --hash=sha256:{H64B}\n"
        )
        audit = audit_lockfile(text)
        self.assertEqual(audit.total, 4)
        self.assertEqual(audit.pinned_count, 2)
        self.assertEqual([e.name for e in audit.unpinned], ["flask", "Requests"])
        self.assertEqual([g.name for g in audit.duplicates], ["flask", "requests"])
        self.assertEqual(audit.hash_coverage, 0.5)

    def test_repository_lockfile_is_clean(self):
        with open("requirements.lock", encoding="utf-8") as handle:
            audit = audit_lockfile(handle.read())
        self.assertGreater(audit.total, 0)
        self.assertEqual(audit.unpinned, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.hash_coverage, 1.0)

    def test_malformed_record_fails_whole_audit(self):
        with self.assertRaises(LockfileParseError):
            audit_lockfile("ok==1.0\n==broken\n")


if __name__ == "__main__":
    unittest.main()
