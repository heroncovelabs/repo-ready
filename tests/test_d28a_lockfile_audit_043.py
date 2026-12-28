import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_043 import (
    DuplicateGroup,
    LockEntry,
    LockfileAudit,
    LockfileAuditError,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lock_line,
    parse_lockfile,
)

H64 = "a" * 64
H64B = "b" * 64


def entry(name: str, version: str | None = "1.0", hashes: tuple[str, ...] = (), line_no: int = 1) -> LockEntry:
    return LockEntry(name=name, version=version, hashes=hashes, line_no=line_no)


class TestParseLockLine(unittest.TestCase):
    def test_pinned_with_hash(self) -> None:
        got = parse_lock_line(f"pytest==9.1.1 --hash=sha256:{H64}", 4)
        self.assertEqual(got, LockEntry("pytest", "9.1.1", (f"sha256:{H64}",), 4))

    def test_pinned_without_hash(self) -> None:
        got = parse_lock_line("pluggy==1.6.0")
        self.assertEqual(got, LockEntry("pluggy", "1.6.0", (), 1))

    def test_bare_name_is_unpinned(self) -> None:
        got = parse_lock_line("requests")
        self.assertIsNotNone(got)
        self.assertIsNone(got.version)
        self.assertFalse(got.is_pinned)

    def test_multiple_hashes_kept_in_order(self) -> None:
        got = parse_lock_line(f"x==1 --hash=sha256:{H64} --hash=sha512:{'c' * 128}")
        self.assertEqual(got.hashes, (f"sha256:{H64}", f"sha512:{'c' * 128}"))

    def test_hash_digest_is_lowercased(self) -> None:
        got = parse_lock_line(f"x==1 --hash=sha256:{'A' * 64}")
        self.assertEqual(got.hashes, (f"sha256:{'a' * 64}",))

    def test_inline_comment_is_ignored(self) -> None:
        got = parse_lock_line("six==1.16.0  # transitive")
        self.assertEqual(got.name, "six")

    def test_blank_and_comment_lines_return_none(self) -> None:
        self.assertIsNone(parse_lock_line(""))
        self.assertIsNone(parse_lock_line("   \t "))
        self.assertIsNone(parse_lock_line("# header"))

    def test_entry_is_frozen(self) -> None:
        got = parse_lock_line("x==1")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            got.name = "y"  # type: ignore[misc]

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line must be a str"):
            parse_lock_line(None)  # type: ignore[arg-type]

    def test_rejects_bad_line_no(self) -> None:
        for bad in (0, -1, True, "1", 1.5):
            with self.subTest(bad=bad), self.assertRaisesRegex(LockfileAuditError, "line_no"):
                parse_lock_line("x==1", bad)  # type: ignore[arg-type]

    def test_rejects_empty_version(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line 3: empty version"):
            parse_lock_line("x==", 3)

    def test_rejects_invalid_version_characters(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "invalid version"):
            parse_lock_line("x==1.0*", 2)

    def test_rejects_invalid_name(self) -> None:
        for bad in ("-x", "x,y", "x;python_version<'3'", "pkg[extra]", "a/b"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LockfileAuditError, "invalid package name"):
                parse_lock_line(f"{bad}==1")

    def test_rejects_unsupported_option(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "unsupported option '--index-url=x'"):
            parse_lock_line("x==1 --index-url=x")

    def test_rejects_space_separated_hash_option(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "unsupported option '--hash'"):
            parse_lock_line(f"x==1 --hash sha256:{H64}")

    def test_rejects_hash_without_separator(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "alg:hexdigest"):
            parse_lock_line("x==1 --hash=sha256")

    def test_rejects_unknown_hash_algorithm(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "unsupported hash algorithm 'md5'"):
            parse_lock_line(f"x==1 --hash=md5:{'a' * 32}")

    def test_rejects_wrong_digest_length(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "sha256 digest must be 64"):
            parse_lock_line(f"x==1 --hash=sha256:{'a' * 63}")

    def test_rejects_non_hex_digest(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "sha256 digest must be 64"):
            parse_lock_line(f"x==1 --hash=sha256:{'g' * 64}")

    def test_sha384_and_sha512_lengths(self) -> None:
        self.assertIsNotNone(parse_lock_line(f"x==1 --hash=sha384:{'a' * 96}"))
        with self.assertRaisesRegex(LockfileAuditError, "sha384 digest must be 96"):
            parse_lock_line(f"x==1 --hash=sha384:{'a' * 64}")


class TestParseLockfile(unittest.TestCase):
    def test_parses_in_file_order_with_line_numbers(self) -> None:
        text = f"# header\n\nzeta==2.0\nalpha==1.0 --hash=sha256:{H64}\n"
        got = parse_lockfile(text)
        self.assertEqual([e.name for e in got], ["zeta", "alpha"])
        self.assertEqual([e.line_no for e in got], [3, 4])

    def test_empty_text_gives_empty_tuple(self) -> None:
        self.assertEqual(parse_lockfile(""), ())
        self.assertEqual(parse_lockfile("\n# only comments\n"), ())

    def test_crlf_line_endings(self) -> None:
        got = parse_lockfile("a==1\r\nb==2\r\n")
        self.assertEqual([e.line_no for e in got], [1, 2])

    def test_malformed_line_reports_its_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line 3: invalid package name"):
            parse_lockfile("a==1\nb==2\n!bad==3\n")

    def test_rejects_non_string_text(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "text must be a str, got bytes"):
            parse_lockfile(b"a==1")  # type: ignore[arg-type]


class TestFindUnpinned(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_bare_names_are_reported_sorted_by_normalised_name(self) -> None:
        entries = [
            entry("Zed", None, line_no=1),
            entry("alpha", "1.0", line_no=2),
            entry("beta_x", None, line_no=3),
            entry("Alpha-Ext", None, line_no=4),
        ]
        got = find_unpinned(entries)
        self.assertEqual([e.name for e in got], ["Alpha-Ext", "beta_x", "Zed"])

    def test_pinned_entries_are_not_reported(self) -> None:
        self.assertEqual(find_unpinned([entry("a", "1")]), ())

    def test_rejects_non_iterable_or_string(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "not a string"):
            find_unpinned("a==1")

    def test_rejects_non_entry_items(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "got str"):
            find_unpinned(["a==1"])  # type: ignore[list-item]


class TestFindDuplicates(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates([entry("a"), entry("b")]), ())

    def test_normalised_names_collide(self) -> None:
        entries = [
            entry("Typing_Extensions", "4.0", line_no=2),
            entry("typing-extensions", "4.1", line_no=5),
        ]
        groups = find_duplicates(entries)
        self.assertEqual(len(groups), 1)
        self.assertIsInstance(groups[0], DuplicateGroup)
        self.assertEqual(groups[0].name, "typing-extensions")
        self.assertEqual(groups[0].line_nos, (2, 5))

    def test_groups_sorted_by_name(self) -> None:
        entries = [
            entry("zz", line_no=1), entry("aa", line_no=2),
            entry("zz", line_no=3), entry("aa", line_no=4),
        ]
        self.assertEqual([g.name for g in find_duplicates(entries)], ["aa", "zz"])

    def test_triple_entry_is_one_group(self) -> None:
        entries = [entry("a", line_no=i) for i in (1, 2, 3)]
        groups = find_duplicates(entries)
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0].entries), 3)

    def test_rejects_non_entry_items(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "LockEntry"):
            find_duplicates([None])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_empty_input_is_full_coverage(self) -> None:
        self.assertEqual(hash_coverage([]), 1.0)

    def test_none_hashed(self) -> None:
        self.assertEqual(hash_coverage([entry("a"), entry("b")]), 0.0)

    def test_all_hashed(self) -> None:
        self.assertEqual(hash_coverage([entry("a", hashes=(H64,))]), 1.0)

    def test_partial_ratio(self) -> None:
        entries = [entry("a", hashes=(H64,)), entry("b"), entry("c", hashes=(H64B,)), entry("d")]
        self.assertEqual(hash_coverage(entries), 0.5)

    def test_one_of_three_is_fractional(self) -> None:
        entries = [entry("a", hashes=(H64,)), entry("b"), entry("c")]
        self.assertAlmostEqual(hash_coverage(entries), 1 / 3)

    def test_rejects_non_entry_items(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "got int"):
            hash_coverage([1])  # type: ignore[list-item]


class TestNormalizeName(unittest.TestCase):
    def test_pep503_equivalence(self) -> None:
        self.assertEqual(normalize_name("Typing_Extensions"), "typing-extensions")
        self.assertEqual(normalize_name("a.-_b"), "a-b")

    def test_single_character_name(self) -> None:
        self.assertEqual(normalize_name("X"), "x")

    def test_rejects_empty_and_invalid(self) -> None:
        for bad in ("", "-a", "a-"):
            with self.subTest(bad=bad), self.assertRaisesRegex(LockfileAuditError, "invalid package name"):
                normalize_name(bad)

    def test_rejects_non_string(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "name must be a str"):
            normalize_name(3)  # type: ignore[arg-type]


class TestAuditLockfile(unittest.TestCase):
    def test_empty_lockfile(self) -> None:
        got = audit_lockfile("")
        self.assertIsInstance(got, LockfileAudit)
        self.assertEqual(got.total, 0)
        self.assertEqual(got.hash_coverage, 1.0)
        self.assertTrue(got.is_clean)

    def test_full_report(self) -> None:
        text = "\n".join([
            "# lock",
            f"Pytest==9.1.1 --hash=sha256:{H64}",
            "pytest-cov==5.0",
            "idna",
            f"pytest==9.1.1 --hash=sha256:{H64B}",
        ])
        got = audit_lockfile(text)
        self.assertEqual(got.total, 4)
        self.assertEqual([e.name for e in got.unpinned], ["idna"])
        self.assertEqual([g.name for g in got.duplicates], ["pytest"])
        self.assertEqual(got.hashed_count, 2)
        self.assertEqual(got.hash_coverage, 0.5)
        self.assertFalse(got.is_clean)

    def test_clean_lockfile(self) -> None:
        got = audit_lockfile(f"a==1 --hash=sha256:{H64}\nb==2 --hash=sha256:{H64B}\n")
        self.assertTrue(got.is_clean)
        self.assertEqual(got.unpinned, ())
        self.assertEqual(got.duplicates, ())

    def test_unhashed_pinned_entry_is_not_clean(self) -> None:
        got = audit_lockfile("a==1\n")
        self.assertFalse(got.is_clean)
        self.assertEqual(got.hash_coverage, 0.0)

    def test_propagates_parse_errors(self) -> None:
        with self.assertRaisesRegex(LockfileAuditError, "line 1"):
            audit_lockfile("a==1 --bogus")

    def test_report_is_frozen(self) -> None:
        got = audit_lockfile("")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            got.hashed_count = 9  # type: ignore[misc]

    def test_repository_lockfile_is_hash_complete_for_hashed_lines(self) -> None:
        with open("requirements.lock", encoding="utf-8") as handle:
            got = audit_lockfile(handle.read())
        self.assertEqual(got.total, 5)
        self.assertEqual(got.unpinned, ())
        self.assertEqual(got.duplicates, ())
        self.assertEqual(got.hashed_count, 5)


if __name__ == "__main__":
    unittest.main()
