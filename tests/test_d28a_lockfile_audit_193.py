import unittest

from repo_ready.d28a_lockfile_audit_193 import (
    DuplicateGroup,
    HashCoverage,
    LockAudit,
    LockEntry,
    LockfileError,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lockfile,
    parse_requirement_line,
)

H64 = "a" * 64
H64B = "b" * 64


def _entry(name: str, version: str | None, line: int, hashes: tuple[str, ...] = ()) -> LockEntry:
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        hashes=hashes,
        line=line,
    )


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Zope.Interface_x"), "zope-interface-x")
        self.assertEqual(normalize_name("a__b..c--d"), "a-b-c-d")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(None)  # type: ignore[arg-type]


class TestParseRequirementLine(unittest.TestCase):
    def test_pinned_with_hash(self) -> None:
        entry = parse_requirement_line(f"Pytest==9.1.1 --hash=sha256:{H64}", 4)
        assert entry is not None
        self.assertEqual(entry.name, "Pytest")
        self.assertEqual(entry.normalized_name, "pytest")
        self.assertEqual(entry.version, "9.1.1")
        self.assertEqual(entry.hashes, (f"sha256:{H64}",))
        self.assertEqual(entry.line, 4)
        self.assertTrue(entry.is_pinned)
        self.assertTrue(entry.has_hash)

    def test_triple_equals_pin(self) -> None:
        entry = parse_requirement_line("foo===1.0+local")
        assert entry is not None
        self.assertEqual(entry.version, "1.0+local")

    def test_space_around_operator_is_pinned(self) -> None:
        entry = parse_requirement_line("foo == 2.0")
        assert entry is not None
        self.assertEqual(entry.version, "2.0")

    def test_extras_and_marker_are_ignored(self) -> None:
        entry = parse_requirement_line('pkg[extra1,extra2]==1.2 ; python_version < "3.12"')
        assert entry is not None
        self.assertEqual(entry.name, "pkg")
        self.assertEqual(entry.version, "1.2")

    def test_multiple_hashes_kept_in_order(self) -> None:
        line = f"foo==1.0 --hash=sha256:{H64} --hash sha256:{H64B}"
        entry = parse_requirement_line(line)
        assert entry is not None
        self.assertEqual(entry.hashes, (f"sha256:{H64}", f"sha256:{H64B}"))

    def test_trailing_comment_stripped(self) -> None:
        entry = parse_requirement_line("foo==1.0  # pinned by CI")
        assert entry is not None
        self.assertEqual(entry.version, "1.0")

    def test_range_is_unpinned(self) -> None:
        for spec in (">=1.0", "~=1.0", "!=1.0", "<2", "==1.*", ">=1,<2"):
            with self.subTest(spec=spec):
                entry = parse_requirement_line(f"foo{spec}")
                assert entry is not None
                self.assertIsNone(entry.version)
                self.assertFalse(entry.is_pinned)

    def test_bare_name_is_unpinned(self) -> None:
        entry = parse_requirement_line("foo")
        assert entry is not None
        self.assertIsNone(entry.version)

    def test_blank_comment_and_option_lines_return_none(self) -> None:
        for line in ("", "   ", "# comment", "   # indented comment", "--index-url https://x", "-e ./pkg"):
            with self.subTest(line=line):
                self.assertIsNone(parse_requirement_line(line))

    def test_rejects_non_str_line(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirement_line(b"foo==1.0")  # type: ignore[arg-type]

    def test_rejects_bool_and_bad_line_number(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirement_line("foo==1", True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            parse_requirement_line("foo==1", "1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            parse_requirement_line("foo==1", 0)

    def test_invalid_name_raises_with_line(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_requirement_line("@bad==1", 7)
        self.assertEqual(ctx.exception.line, 7)
        self.assertIn("line 7", str(ctx.exception))

    def test_name_starting_with_non_alnum_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("_foo==1.0")

    def test_operator_without_version_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==")

    def test_invalid_specifier_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo bar")

    def test_empty_marker_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 ;")

    def test_hash_without_alg_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 --hash=notahash")

    def test_hash_with_non_hex_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 --hash=sha256:zz")

    def test_wrong_sha256_length_rejected(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_requirement_line("foo==1.0 --hash=sha256:abcd")
        self.assertIn("64", ctx.exception.reason)

    def test_unknown_algorithm_length_not_checked(self) -> None:
        entry = parse_requirement_line("foo==1.0 --hash=blake2b:abcd")
        assert entry is not None
        self.assertEqual(entry.hashes, ("blake2b:abcd",))

    def test_hash_option_without_value_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 --hash=")
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 --hash")

    def test_unsupported_option_in_requirement_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            parse_requirement_line("foo==1.0 --no-deps")

    def test_error_message_does_not_echo_raw_line(self) -> None:
        secret = "https://user:hunter2@example.invalid/simple"
        with self.assertRaises(LockfileError) as ctx:
            parse_requirement_line(f"{secret} ==")
        self.assertNotIn("hunter2", str(ctx.exception))


class TestParseLockfile(unittest.TestCase):
    def test_empty_document(self) -> None:
        self.assertEqual(parse_lockfile(""), ())

    def test_only_comments_and_blanks(self) -> None:
        self.assertEqual(parse_lockfile("# a\n\n   \n# b\n"), ())

    def test_file_order_and_line_numbers(self) -> None:
        text = "# header\nzeta==1.0\n\nalpha==2.0\n"
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])
        self.assertEqual([e.line for e in entries], [2, 4])

    def test_backslash_continuation_joins_lines(self) -> None:
        text = f"foo==1.0 \\\n    --hash=sha256:{H64} \\\n    --hash=sha256:{H64B}\nbar==2.0\n"
        entries = parse_lockfile(text)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].line, 1)
        self.assertEqual(len(entries[0].hashes), 2)
        self.assertEqual(entries[1].line, 4)

    def test_trailing_continuation_at_eof(self) -> None:
        entries = parse_lockfile("foo==1.0 \\")
        self.assertEqual(entries[0].version, "1.0")

    def test_malformed_line_reports_physical_line(self) -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile("ok==1.0\n\nbad name==1\n")
        self.assertEqual(ctx.exception.line, 3)

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile(["foo==1.0"])  # type: ignore[arg-type]


class TestFindUnpinned(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_sorted_by_normalized_name_then_line(self) -> None:
        entries = [
            _entry("Zed", None, 1),
            _entry("alpha_x", None, 5),
            _entry("alpha-x", None, 2),
            _entry("pinned", "1.0", 3),
        ]
        result = find_unpinned(entries)
        self.assertEqual([(e.normalized_name, e.line) for e in result],
                         [("alpha-x", 2), ("alpha-x", 5), ("zed", 1)])

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned(["foo"])  # type: ignore[list-item]


class TestFindDuplicates(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates([_entry("a", "1", 1), _entry("b", "1", 2)]), ())

    def test_groups_by_normalized_name(self) -> None:
        entries = [
            _entry("Foo_Bar", "1.0", 9),
            _entry("solo", "1.0", 1),
            _entry("foo-bar", "2.0", 3),
            _entry("foo.bar", None, 6),
        ]
        groups = find_duplicates(entries)
        self.assertEqual(len(groups), 1)
        group = groups[0]
        self.assertIsInstance(group, DuplicateGroup)
        self.assertEqual(group.normalized_name, "foo-bar")
        self.assertEqual([e.line for e in group.entries], [3, 6, 9])

    def test_groups_sorted_by_name(self) -> None:
        entries = [
            _entry("b", "1", 1), _entry("b", "2", 2),
            _entry("a", "1", 3), _entry("a", "1", 4),
        ]
        self.assertEqual([g.normalized_name for g in find_duplicates(entries)], ["a", "b"])

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates([None])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_empty_is_zero_ratio(self) -> None:
        cov = hash_coverage([])
        self.assertEqual(cov, HashCoverage(covered=0, total=0, ratio=0.0))

    def test_partial_coverage(self) -> None:
        entries = [
            _entry("a", "1", 1, (f"sha256:{H64}",)),
            _entry("b", "1", 2),
            _entry("c", "1", 3),
            _entry("d", "1", 4, (f"sha256:{H64}",)),
        ]
        cov = hash_coverage(entries)
        self.assertEqual((cov.covered, cov.total), (2, 4))
        self.assertEqual(cov.ratio, 0.5)

    def test_full_coverage_boundary(self) -> None:
        cov = hash_coverage([_entry("a", "1", 1, (f"sha256:{H64}",))])
        self.assertEqual(cov.ratio, 1.0)

    def test_zero_coverage_boundary(self) -> None:
        cov = hash_coverage([_entry("a", "1", 1)])
        self.assertEqual(cov.ratio, 0.0)

    def test_rejects_non_entry(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage([1])  # type: ignore[list-item]


class TestAuditLockfile(unittest.TestCase):
    def test_empty_document(self) -> None:
        audit = audit_lockfile("")
        self.assertIsInstance(audit, LockAudit)
        self.assertEqual(audit.entries, ())
        self.assertEqual(audit.unpinned, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.coverage.total, 0)

    def test_combined_report_is_deterministic(self) -> None:
        text = (
            "# lock\n"
            f"requests==2.31.0 --hash=sha256:{H64}\n"
            "Flask>=2.0\n"
            "flask==2.3.0\n"
            "urllib3==2.0.0 --hash=sha256:" + H64B + "\n"
        )
        first = audit_lockfile(text)
        second = audit_lockfile(text)
        self.assertEqual(first, second)
        self.assertEqual([e.line for e in first.unpinned], [3])
        self.assertEqual(len(first.duplicates), 1)
        self.assertEqual(first.duplicates[0].normalized_name, "flask")
        self.assertEqual(first.coverage.covered, 2)
        self.assertEqual(first.coverage.total, 4)
        self.assertEqual(first.coverage.ratio, 0.5)

    def test_malformed_document_raises(self) -> None:
        with self.assertRaises(LockfileError):
            audit_lockfile("ok==1\n==2\n")


if __name__ == "__main__":
    unittest.main()
