import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_023 import (
    DuplicatePackage,
    HashCoverage,
    LockEntry,
    LockfileAuditError,
    LockfileAuditReport,
    MalformedLine,
    audit_lockfile,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    normalize_name,
    parse_lockfile,
)

H1 = "sha256:" + "a" * 64
H2 = "sha256:" + "b" * 64
H3 = "sha384:" + "c" * 96
H_SHORT = "sha256:" + "a" * 10


def entry(name: str, version: str | None = "1.0", hashes: tuple[str, ...] = (), line: int = 1) -> LockEntry:
    return LockEntry(
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        specifier=f"=={version}" if version else "",
        hashes=hashes,
        line_no=line,
    )


class TestParseHappyPath(unittest.TestCase):
    def test_parses_pinned_line_with_hash(self) -> None:
        entries, malformed = parse_lockfile(f"requests==2.31.0 --hash={H1}\n")
        self.assertEqual(malformed, ())
        self.assertEqual(len(entries), 1)
        e = entries[0]
        self.assertEqual(e.name, "requests")
        self.assertEqual(e.normalized_name, "requests")
        self.assertEqual(e.version, "2.31.0")
        self.assertEqual(e.specifier, "==2.31.0")
        self.assertEqual(e.hashes, (H1,))
        self.assertEqual(e.line_no, 1)
        self.assertTrue(e.is_pinned)
        self.assertTrue(e.has_hashes)

    def test_triple_equals_and_spaces_are_exact_pins(self) -> None:
        entries, _ = parse_lockfile("Foo.Bar === 1.2.3\nbaz == 4.5\n")
        self.assertEqual([(e.name, e.version) for e in entries], [("Foo.Bar", "1.2.3"), ("baz", "4.5")])

    def test_multiple_hashes_are_kept_in_order(self) -> None:
        entries, _ = parse_lockfile(f"pkg==1.0 --hash={H1} --hash={H2}\n")
        self.assertEqual(entries[0].hashes, (H1, H2))

    def test_hash_digest_is_lowercased(self) -> None:
        entries, _ = parse_lockfile(f"pkg==1.0 --hash=sha256:{'A' * 64}\n")
        self.assertEqual(entries[0].hashes, ("sha256:" + "a" * 64,))

    def test_extras_are_accepted_and_excluded_from_name(self) -> None:
        entries, malformed = parse_lockfile("uvicorn[standard]==0.30.0\n")
        self.assertEqual(malformed, ())
        self.assertEqual(entries[0].name, "uvicorn")
        self.assertEqual(entries[0].version, "0.30.0")

    def test_blank_and_comment_lines_are_skipped(self) -> None:
        text = "# header\n\n   \nrequests==2.0  # trailing comment\n# end"
        entries, malformed = parse_lockfile(text)
        self.assertEqual(malformed, ())
        self.assertEqual([(e.name, e.line_no) for e in entries], [("requests", 4)])

    def test_hash_in_comment_is_not_counted(self) -> None:
        entries, _ = parse_lockfile("pkg==1.0  # --hash=" + H1 + "\n")
        self.assertEqual(entries[0].hashes, ())

    def test_crlf_line_endings(self) -> None:
        entries, _ = parse_lockfile("a==1.0\r\nb==2.0\r\n")
        self.assertEqual([e.line_no for e in entries], [1, 2])

    def test_empty_text_gives_no_entries(self) -> None:
        self.assertEqual(parse_lockfile(""), ((), ()))

    def test_comments_only_gives_no_entries(self) -> None:
        self.assertEqual(parse_lockfile("# a\n# b\n"), ((), ()))


class TestUnpinned(unittest.TestCase):
    def test_bare_name_is_unpinned(self) -> None:
        entries, _ = parse_lockfile("flask\n")
        self.assertIsNone(entries[0].version)
        self.assertFalse(entries[0].is_pinned)
        self.assertEqual(entries[0].specifier, "")

    def test_range_specifiers_are_unpinned(self) -> None:
        entries, malformed = parse_lockfile("a>=1.0\nb~=2.1\nc!=3.0\nd<4\ne>=1,<2\n")
        self.assertEqual(malformed, ())
        self.assertEqual([e.version for e in entries], [None] * 5)
        self.assertEqual(len(find_unpinned(entries)), 5)

    def test_wildcard_pin_is_unpinned(self) -> None:
        entries, _ = parse_lockfile("a==1.*\n")
        self.assertIsNone(entries[0].version)

    def test_local_version_and_pin_are_handled(self) -> None:
        entries, _ = parse_lockfile("torch==2.1.0+cu121\n")
        self.assertEqual(entries[0].version, "2.1.0+cu121")

    def test_find_unpinned_sorted_by_name_then_line(self) -> None:
        entries = (
            entry("zeta", None, line=1),
            entry("Alpha_x", None, line=5),
            entry("alpha-x", None, line=2),
            entry("pinned", "1.0", line=3),
        )
        result = find_unpinned(entries)
        self.assertEqual([(e.name, e.line_no) for e in result], [("alpha-x", 2), ("Alpha_x", 5), ("zeta", 1)])

    def test_find_unpinned_empty(self) -> None:
        self.assertEqual(find_unpinned(()), ())


class TestDuplicates(unittest.TestCase):
    def test_same_name_different_spelling_is_duplicate(self) -> None:
        entries, _ = parse_lockfile("Foo_Bar==1.0\nfoo-bar==2.0\n")
        dups = find_duplicates(entries)
        self.assertEqual(
            dups,
            (DuplicatePackage("foo-bar", ("1.0", "2.0"), (1, 2)),),
        )

    def test_same_version_twice_is_still_duplicate(self) -> None:
        entries, _ = parse_lockfile("a==1.0\na==1.0\n")
        self.assertEqual(find_duplicates(entries)[0].line_numbers, (1, 2))

    def test_no_duplicates(self) -> None:
        entries, _ = parse_lockfile("a==1\nb==2\n")
        self.assertEqual(find_duplicates(entries), ())

    def test_duplicates_sorted_by_name(self) -> None:
        entries, _ = parse_lockfile("zz==1\nzz==2\naa==1\naa==3\n")
        self.assertEqual([d.normalized_name for d in find_duplicates(entries)], ["aa", "zz"])

    def test_duplicate_of_unpinned_entry_is_reported(self) -> None:
        entries, _ = parse_lockfile("a\na==1.0\n")
        dup = find_duplicates(entries)[0]
        self.assertEqual(dup.versions, (None, "1.0"))

    def test_find_duplicates_empty(self) -> None:
        self.assertEqual(find_duplicates(()), ())


class TestHashCoverage(unittest.TestCase):
    def test_full_coverage(self) -> None:
        entries, _ = parse_lockfile(f"a==1 --hash={H1}\nb==2 --hash={H2}\n")
        self.assertEqual(hash_coverage(entries), HashCoverage(total=2, hashed=2, ratio=1.0))

    def test_partial_coverage_ratio(self) -> None:
        entries, _ = parse_lockfile(f"a==1 --hash={H1}\nb==2\nc==3\nd==4\n")
        cov = hash_coverage(entries)
        self.assertEqual((cov.total, cov.hashed), (4, 1))
        self.assertEqual(cov.ratio, 0.25)

    def test_no_hashes(self) -> None:
        entries, _ = parse_lockfile("a==1\n")
        self.assertEqual(hash_coverage(entries).ratio, 0.0)

    def test_empty_input_ratio_is_zero(self) -> None:
        self.assertEqual(hash_coverage(()), HashCoverage(total=0, hashed=0, ratio=0.0))

    def test_sha384_and_sha512_accepted(self) -> None:
        h512 = "sha512:" + "d" * 128
        entries, malformed = parse_lockfile(f"a==1 --hash={H3}\nb==1 --hash={h512}\n")
        self.assertEqual(malformed, ())
        self.assertEqual(hash_coverage(entries).hashed, 2)


class TestMalformedLines(unittest.TestCase):
    def assert_malformed(self, text: str, line_no: int = 1) -> MalformedLine:
        entries, malformed = parse_lockfile(text)
        self.assertEqual(entries, ())
        self.assertEqual(len(malformed), 1)
        self.assertEqual(malformed[0].line_no, line_no)
        return malformed[0]

    def test_option_line_is_malformed(self) -> None:
        self.assertIn("option", self.assert_malformed("--index-url https://x\n").reason)

    def test_missing_name_is_malformed(self) -> None:
        self.assert_malformed("==1.0\n")

    def test_bad_hash_prefix_is_malformed(self) -> None:
        self.assert_malformed("a==1 --hash=md5:" + "a" * 32 + "\n")

    def test_hash_without_equals_is_malformed(self) -> None:
        self.assert_malformed("a==1 --hash\n")

    def test_short_hash_digest_is_malformed(self) -> None:
        reason = self.assert_malformed(f"a==1 --hash={H_SHORT}\n").reason
        self.assertIn("wrong length", reason)

    def test_digest_length_boundaries(self) -> None:
        too_long = "sha256:" + "a" * 65
        self.assert_malformed(f"a==1 --hash={too_long}\n")
        exact, malformed = parse_lockfile(f"a==1 --hash={H1}\n")
        self.assertEqual(malformed, ())
        self.assertEqual(len(exact[0].hashes[0].split(":")[1]), 64)

    def test_non_hex_hash_is_malformed(self) -> None:
        self.assert_malformed("a==1 --hash=sha256:" + "z" * 64 + "\n")

    def test_direct_url_is_malformed_and_url_not_echoed(self) -> None:
        secret = "https://user:tok3n@example.com/pkg.whl"
        bad = self.assert_malformed(f"pkg @ {secret}\n")
        self.assertNotIn("tok3n", bad.reason)
        self.assertNotIn("example.com", bad.reason)

    def test_unknown_inline_option_is_malformed(self) -> None:
        self.assert_malformed("a==1 --editable\n")

    def test_unrecognized_specifier_is_malformed(self) -> None:
        self.assert_malformed("a~1.0\n")

    def test_marker_is_malformed(self) -> None:
        self.assert_malformed("a==1.0 ; python_version < '3.8'\n")

    def test_nul_character_is_malformed(self) -> None:
        self.assert_malformed("a\x00==1\n")

    def test_bad_extras_is_malformed(self) -> None:
        self.assert_malformed("a[==1.0\n")

    def test_malformed_does_not_stop_later_lines(self) -> None:
        entries, malformed = parse_lockfile("--bogus\nok==1.0\n==2\n")
        self.assertEqual([e.name for e in entries], ["ok"])
        self.assertEqual([m.line_no for m in malformed], [1, 3])


class TestAuditReport(unittest.TestCase):
    def test_clean_report_is_ok(self) -> None:
        report = audit_lockfile(f"a==1.0 --hash={H1}\nb==2.0 --hash={H2}\n")
        self.assertIsInstance(report, LockfileAuditReport)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())
        self.assertEqual(report.coverage.ratio, 1.0)

    def test_report_collects_every_problem_in_order(self) -> None:
        text = f"Zed\na==1.0\na==2.0 --hash={H1}\n--bogus\n"
        report = audit_lockfile(text)
        self.assertFalse(report.ok)
        self.assertEqual([m.line_no for m in report.malformed], [4])
        self.assertEqual([u.name for u in report.unpinned], ["Zed"])
        self.assertEqual(len(report.duplicates), 1)
        self.assertEqual(report.coverage, HashCoverage(total=3, hashed=1, ratio=1 / 3))
        self.assertEqual(
            report.issues,
            (
                "line 4: option lines are not supported in a lock file",
                "line 1: zed is not pinned with ==",
                "duplicate package a on lines 2, 3",
                "line 1: zed has no --hash",
                "line 2: a has no --hash",
            ),
        )
        self.assertFalse(report.ok)

    def test_empty_audit(self) -> None:
        report = audit_lockfile("")
        self.assertEqual(report.entries, ())
        self.assertEqual(report.coverage.ratio, 0.0)
        self.assertTrue(report.ok)
        self.assertEqual(report.issues, ())

    def test_audit_is_deterministic(self) -> None:
        text = f"b==1\na\na==2 --hash={H1}\n# c\n"
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))

    def test_repo_lock_file_style_text(self) -> None:
        text = (
            "# Hash-pinned lock\n"
            f"iniconfig==2.3.0 --hash={H1}\n"
            f"pluggy==1.6.0 --hash={H2}\n"
        )
        report = audit_lockfile(text)
        self.assertTrue(report.ok)
        self.assertEqual([e.name for e in report.entries], ["iniconfig", "pluggy"])


class TestInputValidation(unittest.TestCase):
    def test_parse_rejects_non_string(self) -> None:
        with self.assertRaises(LockfileAuditError) as ctx:
            parse_lockfile(b"a==1.0")  # type: ignore[arg-type]
        self.assertIn("lock text must be a str", str(ctx.exception))
        self.assertIn("bytes", str(ctx.exception))

    def test_audit_rejects_none(self) -> None:
        with self.assertRaises(LockfileAuditError):
            audit_lockfile(None)  # type: ignore[arg-type]

    def test_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LockfileAuditError, ValueError))

    def test_normalize_name_rejects_non_string(self) -> None:
        with self.assertRaises(LockfileAuditError) as ctx:
            normalize_name(3)  # type: ignore[arg-type]
        self.assertIn("package name must be a string", str(ctx.exception))

    def test_find_unpinned_rejects_non_entries(self) -> None:
        with self.assertRaises(LockfileAuditError) as ctx:
            find_unpinned(["a==1.0"])  # type: ignore[list-item]
        self.assertIn("LockEntry", str(ctx.exception))

    def test_find_duplicates_rejects_non_entries(self) -> None:
        with self.assertRaises(LockfileAuditError):
            find_duplicates([None])  # type: ignore[list-item]

    def test_hash_coverage_rejects_non_entries(self) -> None:
        with self.assertRaises(LockfileAuditError):
            hash_coverage([{"name": "a"}])  # type: ignore[list-item]

    def test_generators_are_accepted_as_entries(self) -> None:
        entries, _ = parse_lockfile("a==1\nb\n")
        self.assertEqual(len(find_unpinned(e for e in entries)), 1)


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Foo_Bar.baz--qux"), "foo-bar-baz-qux")

    def test_already_normal(self) -> None:
        self.assertEqual(normalize_name("pytest"), "pytest")


class TestDataclasses(unittest.TestCase):
    def test_entries_are_immutable(self) -> None:
        e = entry("a", "1.0")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            e.version = "2.0"  # type: ignore[misc]

    def test_report_is_immutable(self) -> None:
        report = audit_lockfile("a==1\n")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            report.entries = ()  # type: ignore[misc]

    def test_outputs_are_tuples(self) -> None:
        report = audit_lockfile("a\na\n")
        self.assertIsInstance(report.entries, tuple)
        self.assertIsInstance(report.unpinned, tuple)
        self.assertIsInstance(report.duplicates, tuple)
        self.assertIsInstance(report.issues, tuple)


if __name__ == "__main__":
    unittest.main()
