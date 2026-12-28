import unittest

from repo_ready.d28a_lockfile_audit_083 import (
    DuplicateGroup,
    HashCoverage,
    LockEntry,
    LockfileAudit,
    LockfileParseError,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lockfile_lines,
)

H64 = "a" * 64
H64B = "b" * 64
H96 = "c" * 96
H128 = "d" * 128


def entry(name: str = "pkg", version: str = "1.0", line: int = 1, hashes: tuple[str, ...] = ()) -> LockEntry:
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        operator="==",
        version=version,
        hashes=hashes,
        line_number=line,
    )


class TestParseHappyPath(unittest.TestCase):
    def test_pinned_line_with_hash(self) -> None:
        (e,) = parse_lockfile_lines(f"pytest==9.1.1 --hash=sha256:{H64}")
        self.assertEqual(e.name, "pytest")
        self.assertEqual(e.normalized_name, "pytest")
        self.assertEqual(e.operator, "==")
        self.assertEqual(e.version, "9.1.1")
        self.assertEqual(e.hashes, (f"sha256:{H64}",))
        self.assertEqual(e.line_number, 1)
        self.assertTrue(e.is_pinned)

    def test_multiple_hashes_keep_order(self) -> None:
        (e,) = parse_lockfile_lines(f"x==1 --hash=sha256:{H64} --hash=sha512:{H128}")
        self.assertEqual(e.hashes, (f"sha256:{H64}", f"sha512:{H128}"))

    def test_hash_digest_is_lowercased(self) -> None:
        (e,) = parse_lockfile_lines(f"x==1 --hash=sha256:{'A' * 64}")
        self.assertEqual(e.hashes, (f"sha256:{'a' * 64}",))

    def test_sha384_length_accepted(self) -> None:
        (e,) = parse_lockfile_lines(f"x==1 --hash=sha384:{H96}")
        self.assertEqual(e.hashes, (f"sha384:{H96}",))

    def test_triple_equals_is_pinned(self) -> None:
        (e,) = parse_lockfile_lines("x===1.0")
        self.assertEqual(e.operator, "===")
        self.assertTrue(e.is_pinned)

    def test_line_numbers_count_skipped_lines(self) -> None:
        text = "# header\n\n   \nfoo==1\n# note\nbar==2\n"
        entries = parse_lockfile_lines(text)
        self.assertEqual([(e.name, e.line_number) for e in entries], [("foo", 4), ("bar", 6)])

    def test_surrounding_whitespace_is_ignored(self) -> None:
        (e,) = parse_lockfile_lines("   foo==1.0   \t")
        self.assertEqual((e.name, e.version), ("foo", "1.0"))

    def test_iterable_of_lines_is_accepted(self) -> None:
        entries = parse_lockfile_lines(iter(["a==1", "b==2"]))
        self.assertEqual([e.name for e in entries], ["a", "b"])

    def test_file_order_preserved(self) -> None:
        entries = parse_lockfile_lines("zeta==1\nalpha==2\n")
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])


class TestParseEdgeCases(unittest.TestCase):
    def test_empty_string_gives_no_entries(self) -> None:
        self.assertEqual(parse_lockfile_lines(""), ())

    def test_empty_iterable_gives_no_entries(self) -> None:
        self.assertEqual(parse_lockfile_lines([]), ())

    def test_only_comments_and_blanks(self) -> None:
        self.assertEqual(parse_lockfile_lines("# a\n\n#b\n"), ())

    def test_bare_name_is_unpinned(self) -> None:
        (e,) = parse_lockfile_lines("requests")
        self.assertIsNone(e.operator)
        self.assertIsNone(e.version)
        self.assertFalse(e.is_pinned)

    def test_range_is_unpinned_not_malformed(self) -> None:
        (e,) = parse_lockfile_lines("foo>=1.0,<2")
        self.assertEqual(e.operator, ">=")
        self.assertEqual(e.version, "1.0,<2")
        self.assertFalse(e.is_pinned)

    def test_compatible_release_is_unpinned(self) -> None:
        (e,) = parse_lockfile_lines("foo~=1.4")
        self.assertFalse(e.is_pinned)

    def test_wildcard_pin_is_pinned_only_if_exact_version_text(self) -> None:
        # '==1.*' is not an exact pin; the version token contains '*' which is
        # rejected for == specifiers because it is not a valid exact version.
        with self.assertRaises(LockfileParseError):
            parse_lockfile_lines("foo==1.*")

    def test_name_normalization(self) -> None:
        (e,) = parse_lockfile_lines("Ruamel_YAML.Core==0.1")
        self.assertEqual(e.name, "Ruamel_YAML.Core")
        self.assertEqual(e.normalized_name, "ruamel-yaml-core")

    def test_crlf_line_endings(self) -> None:
        entries = parse_lockfile_lines("a==1\r\nb==2\r\n")
        self.assertEqual([(e.name, e.line_number) for e in entries], [("a", 1), ("b", 2)])


class TestMalformedRecords(unittest.TestCase):
    def assertParseError(self, text: str, fragment: str) -> None:
        with self.assertRaises(LockfileParseError) as ctx:
            parse_lockfile_lines(text)
        self.assertIn(fragment, str(ctx.exception))

    def test_error_reports_line_number(self) -> None:
        self.assertParseError("ok==1\n!!bad==1\n", "line 2")

    def test_invalid_name(self) -> None:
        self.assertParseError("-leading==1", "invalid package name")

    def test_missing_name_before_operator(self) -> None:
        self.assertParseError("==1.0", "invalid package name")

    def test_empty_version_after_operator(self) -> None:
        self.assertParseError("foo==", "invalid version specifier")

    def test_double_operator(self) -> None:
        self.assertParseError("foo==1==2", "invalid version")

    def test_trailing_token_is_not_a_hash(self) -> None:
        self.assertParseError("foo==1.0 bar", "invalid hash option")

    def test_unknown_hash_algorithm(self) -> None:
        self.assertParseError(f"foo==1 --hash=md5:{H64}", "invalid hash option")

    def test_hash_without_algorithm(self) -> None:
        self.assertParseError(f"foo==1 --hash={H64}", "invalid hash option")

    def test_sha256_wrong_length(self) -> None:
        self.assertParseError("foo==1 --hash=sha256:" + "a" * 63, "wrong length 63")

    def test_sha512_wrong_length(self) -> None:
        self.assertParseError("foo==1 --hash=sha512:" + H64, "wrong length 64")

    def test_non_hex_digest(self) -> None:
        self.assertParseError("foo==1 --hash=sha256:" + "g" * 64, "invalid hash option")

    def test_trailing_marker_is_malformed(self) -> None:
        self.assertParseError('foo==1 ; python_version < "3"', "invalid hash option")

    def test_bytes_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile_lines(b"foo==1")

    def test_non_string_element_rejected(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            parse_lockfile_lines(["foo==1", 3])  # type: ignore[list-item]
        self.assertIn("line 2", str(ctx.exception))

    def test_non_iterable_rejected(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile_lines(12)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LockfileParseError, ValueError))


class TestNormalizeName(unittest.TestCase):
    def test_lowercases_and_collapses_separators(self) -> None:
        self.assertEqual(normalize_name("Foo__Bar..baz"), "foo-bar-baz")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(None)  # type: ignore[arg-type]


class TestUnpinned(unittest.TestCase):
    def test_reports_unpinned_sorted_by_name_then_line(self) -> None:
        entries = parse_lockfile_lines("Zed>=1\nalpha\nzed\nok==1\nAlpha~=2\n")
        unpinned = find_unpinned(entries)
        self.assertEqual([(e.name, e.line_number) for e in unpinned], [("alpha", 2), ("Alpha", 5), ("Zed", 1), ("zed", 3)])

    def test_pinned_only_gives_empty(self) -> None:
        self.assertEqual(find_unpinned(parse_lockfile_lines("a==1\nb===2")), ())

    def test_empty_gives_empty(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned(["a==1"])  # type: ignore[list-item]

    def test_rejects_plain_string(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned("a==1")  # type: ignore[arg-type]


class TestDuplicates(unittest.TestCase):
    def test_groups_by_normalized_name_sorted(self) -> None:
        entries = parse_lockfile_lines("Foo_Bar==1\nbaz==1\nfoo-bar==2\nqux==3\nFOO.BAR==1\n")
        self.assertEqual(
            find_duplicates(entries),
            (DuplicateGroup(normalized_name="foo-bar", line_numbers=(1, 3, 5)),),
        )

    def test_multiple_groups_sorted_by_name(self) -> None:
        entries = parse_lockfile_lines("b==1\na==1\nb==2\na==2\n")
        groups = find_duplicates(entries)
        self.assertEqual([g.normalized_name for g in groups], ["a", "b"])

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates(parse_lockfile_lines("a==1\nb==1")), ())

    def test_empty_input(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_same_version_twice_still_duplicate(self) -> None:
        groups = find_duplicates(parse_lockfile_lines("a==1\na==1"))
        self.assertEqual(groups, (DuplicateGroup(normalized_name="a", line_numbers=(1, 2)),))

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates([object()])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_ratio_partial(self) -> None:
        entries = parse_lockfile_lines(f"a==1 --hash=sha256:{H64}\nb==1\nc==1 --hash=sha256:{H64B}\nd==1")
        cov = hash_coverage(entries)
        self.assertEqual(cov, HashCoverage(total=4, with_hashes=2))
        self.assertEqual(cov.ratio, 0.5)

    def test_ratio_full(self) -> None:
        cov = hash_coverage(parse_lockfile_lines(f"a==1 --hash=sha256:{H64}"))
        self.assertEqual(cov.ratio, 1.0)

    def test_ratio_none(self) -> None:
        cov = hash_coverage(parse_lockfile_lines("a==1"))
        self.assertEqual(cov.ratio, 0.0)

    def test_empty_input_ratio_is_zero(self) -> None:
        cov = hash_coverage([])
        self.assertEqual(cov, HashCoverage(total=0, with_hashes=0))
        self.assertEqual(cov.ratio, 0.0)

    def test_ratio_is_exact_for_thirds(self) -> None:
        entries = parse_lockfile_lines(f"a==1 --hash=sha256:{H64}\nb==1\nc==1")
        self.assertAlmostEqual(hash_coverage(entries).ratio, 1 / 3)

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage([None])  # type: ignore[list-item]


class TestAuditLockfile(unittest.TestCase):
    def test_combined_result(self) -> None:
        text = (
            "# lock\n"
            f"requests==2.31.0 --hash=sha256:{H64}\n"
            "Requests==2.32.0\n"
            "click>=8\n"
            "\n"
            f"pyyaml==6.0 --hash=sha256:{H64B}\n"
        )
        result = audit_lockfile(text)
        self.assertIsInstance(result, LockfileAudit)
        self.assertEqual([e.line_number for e in result.entries], [2, 3, 4, 6])
        self.assertEqual([e.name for e in result.unpinned], ["click"])
        self.assertEqual(
            result.duplicates,
            (DuplicateGroup(normalized_name="requests", line_numbers=(2, 3)),),
        )
        self.assertEqual(result.coverage, HashCoverage(total=4, with_hashes=2))

    def test_empty_input(self) -> None:
        result = audit_lockfile("")
        self.assertEqual(result.entries, ())
        self.assertEqual(result.unpinned, ())
        self.assertEqual(result.duplicates, ())
        self.assertEqual(result.coverage, HashCoverage(total=0, with_hashes=0))

    def test_malformed_input_propagates(self) -> None:
        with self.assertRaises(LockfileParseError):
            audit_lockfile("a==1\n-bad==2\n")

    def test_deterministic_across_runs(self) -> None:
        text = "b==1\na==1\nB==2\nA>=1\n"
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))

    def test_is_frozen(self) -> None:
        result = audit_lockfile("a==1")
        with self.assertRaises(AttributeError):
            result.entries = ()  # type: ignore[misc]


class TestDataclassesFrozen(unittest.TestCase):
    def test_lock_entry_is_frozen(self) -> None:
        e = entry()
        with self.assertRaises(AttributeError):
            e.version = "2"  # type: ignore[misc]

    def test_is_pinned_false_for_bare_operator_without_version(self) -> None:
        e = LockEntry(name="x", normalized_name="x", operator="==", version=None, hashes=(), line_number=1)
        self.assertFalse(e.is_pinned)

    def test_is_pinned_false_for_range_operator(self) -> None:
        e = LockEntry(name="x", normalized_name="x", operator=">=", version="1", hashes=(), line_number=1)
        self.assertFalse(e.is_pinned)

    def test_ratio_zero_total_handled_directly(self) -> None:
        self.assertEqual(HashCoverage(total=0, with_hashes=0).ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
