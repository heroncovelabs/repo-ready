import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_033 import (
    DuplicateGroup,
    HashCoverage,
    LockEntry,
    LockfileAudit,
    LockfileError,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    is_pinned,
    normalize_name,
    parse_lock_line,
    parse_lockfile,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64


def entry(name: str, spec: str = "", hashes: tuple[str, ...] = (), line: int = 1) -> LockEntry:
    specs = tuple(
        (clause[:2] if clause[:2] in ("==", "~=", "!=", "<=", ">=") else clause[:1],
         clause.lstrip("=<>~!"))
        for clause in spec.split(",")
        if clause
    )
    if spec.startswith("==="):
        specs = (("===", spec[3:]),)
    return LockEntry(name=name, specifiers=specs, hashes=hashes, line_number=line)


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Foo_Bar.baz"), "foo-bar-baz")
        self.assertEqual(normalize_name("a--b__c..d"), "a-b-c-d")

    def test_single_character_name(self) -> None:
        self.assertEqual(normalize_name("X"), "x")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(None)  # type: ignore[arg-type]

    def test_rejects_invalid_names(self) -> None:
        for bad in ("", "-foo", "foo-", "foo bar", "foo/bar", "fo\x00o", "foo[extra]"):
            with self.subTest(name=bad):
                with self.assertRaises(LockfileError):
                    normalize_name(bad)


class TestParseLockLine(unittest.TestCase):
    def test_pinned_with_hash(self) -> None:
        got = parse_lock_line(f"requests==2.31.0 --hash={H1}", 7)
        self.assertEqual(
            got,
            LockEntry("requests", (("==", "2.31.0"),), (H1,), 7),
        )

    def test_multiple_hashes_keep_order_and_lowercase(self) -> None:
        upper = "sha256:" + "AB" * 32
        got = parse_lock_line(f"pkg==1.0 --hash={H1} --hash={upper}")
        assert got is not None
        self.assertEqual(got.hashes, (H1, upper.lower()))

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        for line in ("", "   ", "\t", "# comment", "   # indented comment"):
            with self.subTest(line=line):
                self.assertIsNone(parse_lock_line(line))

    def test_trailing_comment_is_stripped(self) -> None:
        got = parse_lock_line("pkg==1.0  # pinned by hand")
        assert got is not None
        self.assertEqual(got.specifiers, (("==", "1.0"),))

    def test_hash_in_comment_is_not_a_hash(self) -> None:
        got = parse_lock_line(f"pkg==1.0 # --hash={H1}")
        assert got is not None
        self.assertEqual(got.hashes, ())

    def test_hash_comment_without_whitespace_is_malformed(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 3"):
            parse_lock_line("pkg==1.0#oops", 3)

    def test_missing_version_is_parsed_as_unpinned(self) -> None:
        got = parse_lock_line("pkg")
        assert got is not None
        self.assertEqual(got.specifiers, ())
        self.assertFalse(is_pinned(got))

    def test_range_specifier_is_parsed(self) -> None:
        got = parse_lock_line("pkg>=1.0,<2.0")
        assert got is not None
        self.assertEqual(got.specifiers, ((">=", "1.0"), ("<", "2.0")))

    def test_arbitrary_equality_is_parsed(self) -> None:
        got = parse_lock_line("pkg===1.0-custom")
        assert got is not None
        self.assertEqual(got.specifiers, (("===", "1.0-custom"),))

    def test_rejects_non_str_and_bad_line_number(self) -> None:
        with self.assertRaises(TypeError):
            parse_lock_line(None)  # type: ignore[arg-type]
        for bad in (0, -1, True, "1", 1.0):
            with self.subTest(line_number=bad):
                with self.assertRaises(ValueError):
                    parse_lock_line("pkg==1", bad)  # type: ignore[arg-type]

    def test_rejects_control_characters(self) -> None:
        for bad in ("pkg==1\x00", "pkg==1\r", "pkg==1\nfoo==2"):
            with self.subTest(line=bad):
                with self.assertRaises(LockfileError):
                    parse_lock_line(bad)

    def test_rejects_invalid_name(self) -> None:
        with self.assertRaisesRegex(LockfileError, "invalid package name"):
            parse_lock_line("==1.0")
        with self.assertRaisesRegex(LockfileError, "invalid package name"):
            parse_lock_line("bad/name==1.0")

    def test_rejects_invalid_version_clause(self) -> None:
        for bad in ("pkg==", "pkg=1.0", "pkg==1.0,", "pkg==1 0", "pkg~>1"):
            with self.subTest(line=bad):
                with self.assertRaisesRegex(LockfileError, "line 4"):
                    parse_lock_line(bad, 4)

    def test_rejects_unsupported_option(self) -> None:
        with self.assertRaisesRegex(LockfileError, "unsupported option"):
            parse_lock_line("pkg==1.0 --index-url=https://example.invalid")

    def test_rejects_bad_hashes(self) -> None:
        bad_hashes = (
            "--hash=md5:" + "a" * 32,
            "--hash=sha256:" + "a" * 63,
            "--hash=sha256:" + "a" * 65,
            "--hash=sha256:" + "g" * 64,
            "--hash=sha256:",
            "--hash=",
        )
        for option in bad_hashes:
            with self.subTest(option=option):
                with self.assertRaisesRegex(LockfileError, "invalid hash"):
                    parse_lock_line(f"pkg==1.0 {option}", 9)


class TestParseLockfile(unittest.TestCase):
    def test_empty_text_yields_no_entries(self) -> None:
        self.assertEqual(parse_lockfile(""), ())
        self.assertEqual(parse_lockfile("# only comments\n\n"), ())

    def test_file_order_and_line_numbers(self) -> None:
        text = f"# header\nzeta==1.0 --hash={H1}\n\nalpha==2.0\n"
        got = parse_lockfile(text)
        self.assertEqual([e.name for e in got], ["zeta", "alpha"])
        self.assertEqual([e.line_number for e in got], [2, 4])

    def test_crlf_line_endings(self) -> None:
        got = parse_lockfile("a==1.0\r\nb==2.0\r\n")
        self.assertEqual([e.name for e in got], ["a", "b"])

    def test_error_reports_real_line_number(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 3"):
            parse_lockfile("a==1.0\n\nb==2.0 --bogus\n")

    def test_rejects_non_str(self) -> None:
        with self.assertRaises(TypeError):
            parse_lockfile(b"a==1.0")  # type: ignore[arg-type]


class TestIsPinned(unittest.TestCase):
    def test_exact_equality_is_pinned(self) -> None:
        self.assertTrue(is_pinned(entry("a", "==1.0")))
        self.assertTrue(is_pinned(entry("a", "===1.0")))

    def test_wildcard_is_not_pinned(self) -> None:
        self.assertFalse(is_pinned(entry("a", "==1.*")))

    def test_ranges_and_missing_are_not_pinned(self) -> None:
        for spec in ("", ">=1.0", "~=1.0", "!=1.0", "==1.0,<2.0", ">1.0"):
            with self.subTest(spec=spec):
                self.assertFalse(is_pinned(entry("a", spec)))

    def test_version_property(self) -> None:
        self.assertEqual(entry("a", "==1.2").version, "1.2")
        self.assertIsNone(entry("a", ">=1.2").version)

    def test_normalized_name_property(self) -> None:
        self.assertEqual(entry("Typing_Extensions").normalized_name, "typing-extensions")


class TestFindUnpinned(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(find_unpinned(()), ())
        self.assertEqual(find_unpinned([]), ())

    def test_sorted_by_normalized_name_then_line(self) -> None:
        items = [
            entry("Zed", ">=1", line=1),
            entry("alpha", "", line=2),
            entry("ALPHA_x", "~=2", line=3),
            entry("alpha", "==1", line=4),
            entry("beta", "==1.*", line=5),
        ]
        got = find_unpinned(items)
        self.assertEqual([(e.name, e.line_number) for e in got],
                         [("alpha", 2), ("ALPHA_x", 3), ("beta", 5), ("Zed", 1)])

    def test_pinned_only_gives_empty(self) -> None:
        self.assertEqual(find_unpinned([entry("a", "==1"), entry("b", "===2")]), ())

    def test_rejects_bad_container_and_items(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned("a==1")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_unpinned(["a==1"])  # type: ignore[list-item]


class TestFindDuplicates(unittest.TestCase):
    def test_empty_and_unique(self) -> None:
        self.assertEqual(find_duplicates(()), ())
        self.assertEqual(find_duplicates([entry("a", "==1"), entry("b", "==1")]), ())

    def test_groups_by_normalized_name_sorted(self) -> None:
        items = [
            entry("Zope_x", "==1", line=1),
            entry("req", "==1", line=2),
            entry("zope-x", "==2", line=3),
            entry("Req", "==3", line=4),
            entry("solo", "==1", line=5),
        ]
        got = find_duplicates(items)
        self.assertEqual(
            got,
            (
                DuplicateGroup("req", (items[1], items[3])),
                DuplicateGroup("zope-x", (items[0], items[2])),
            ),
        )

    def test_exact_duplicate_lines_are_reported(self) -> None:
        got = find_duplicates([entry("a", "==1", line=1), entry("a", "==1", line=2)])
        self.assertEqual(len(got), 1)
        self.assertEqual([e.line_number for e in got[0].entries], [1, 2])

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates(None)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            find_duplicates([object()])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_empty_is_zero_ratio(self) -> None:
        self.assertEqual(hash_coverage(()), HashCoverage(total=0, hashed=0, ratio=0.0))

    def test_partial_coverage(self) -> None:
        items = [entry("a", "==1", (H1,)), entry("b", "==1"), entry("c", "==1", (H2,)), entry("d", "==1")]
        self.assertEqual(hash_coverage(items), HashCoverage(total=4, hashed=2, ratio=0.5))

    def test_full_coverage(self) -> None:
        self.assertEqual(hash_coverage([entry("a", "==1", (H1,))]).ratio, 1.0)

    def test_no_hashes(self) -> None:
        self.assertEqual(hash_coverage([entry("a", "==1")]), HashCoverage(1, 0, 0.0))

    def test_rejects_bad_items(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage({"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            hash_coverage([None])  # type: ignore[list-item]


class TestAuditLockfile(unittest.TestCase):
    TEXT = (
        "# generated\n"
        f"Requests==2.31.0 --hash={H1}\n"
        "requests==2.31.0\n"
        "flask>=2.0\n"
        f"zlib_ng==0.4 --hash={H2}\n"
        "zlib-ng==0.5\n"
    )

    def test_combined_report(self) -> None:
        got = audit_lockfile(self.TEXT)
        self.assertIsInstance(got, LockfileAudit)
        self.assertEqual(len(got.entries), 5)
        self.assertEqual([e.name for e in got.unpinned], ["flask"])
        self.assertEqual([g.name for g in got.duplicates], ["requests", "zlib-ng"])
        self.assertEqual(got.coverage, HashCoverage(total=5, hashed=2, ratio=0.4))

    def test_empty_lockfile(self) -> None:
        got = audit_lockfile("")
        self.assertEqual(got.entries, ())
        self.assertEqual(got.unpinned, ())
        self.assertEqual(got.duplicates, ())
        self.assertEqual(got.coverage.ratio, 0.0)

    def test_deterministic_output(self) -> None:
        self.assertEqual(audit_lockfile(self.TEXT), audit_lockfile(self.TEXT))

    def test_malformed_input_raises(self) -> None:
        with self.assertRaisesRegex(LockfileError, "line 2"):
            audit_lockfile("ok==1\n@@@==2\n")

    def test_results_are_immutable(self) -> None:
        got = audit_lockfile("a==1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            got.coverage = HashCoverage(0, 0, 0.0)  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
