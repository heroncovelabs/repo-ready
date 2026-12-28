import dataclasses
import unittest

from repo_ready.d28a_lockfile_audit_003 import (
    MALFORMED,
    UNPINNED,
    DuplicatePackage,
    LockAudit,
    LockEntry,
    LockIssue,
    audit_lock_lines,
    find_duplicates,
    hash_coverage_ratio,
    normalize_name,
)

H64 = "a" * 64
H64B = "b" * 64
H96 = "c" * 96
H128 = "d" * 128


def entry(line: int, name: str, version: str | None, hashes: tuple[str, ...] = ()) -> LockEntry:
    return LockEntry(
        line=line,
        name=name,
        normalized_name=normalize_name(name),
        version=version,
        hashes=hashes,
        marker=None,
    )


class TestHappyPath(unittest.TestCase):
    def test_pinned_hashed_lines_produce_entries(self) -> None:
        audit = audit_lock_lines([
            f"requests==2.31.0 --hash=sha256:{H64}",
            f"urllib3==2.0.7 --hash=sha256:{H64B} --hash=sha512:{H128}",
        ])
        self.assertIsInstance(audit, LockAudit)
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.ignored_option_lines, 0)
        self.assertEqual(
            audit.entries,
            (
                LockEntry(1, "requests", "requests", "2.31.0", (f"sha256:{H64}",), None),
                LockEntry(
                    2, "urllib3", "urllib3", "2.0.7",
                    (f"sha256:{H64B}", f"sha512:{H128}"), None,
                ),
            ),
        )
        self.assertEqual(audit.hash_coverage_ratio, 1.0)

    def test_hash_coverage_counts_hashed_entries(self) -> None:
        audit = audit_lock_lines([
            f"a==1.0 --hash=sha256:{H64}",
            "b==2.0",
            "c==3.0",
            f"d==4.0 --hash=sha384:{H96}",
        ])
        self.assertEqual(audit.hash_coverage_ratio, 0.5)

    def test_marker_is_kept_verbatim(self) -> None:
        audit = audit_lock_lines([f'colorama==0.4.6 ; sys_platform == "win32" --hash=sha256:{H64}'])
        self.assertEqual(audit.entries[0].marker, 'sys_platform == "win32"')
        self.assertEqual(audit.entries[0].version, "0.4.6")

    def test_hash_after_marker_is_not_part_of_marker(self) -> None:
        audit = audit_lock_lines([f'pkg==1.0 ; python_version < "3.12" --hash=sha256:{H64}'])
        self.assertEqual(audit.entries[0].marker, 'python_version < "3.12"')
        self.assertEqual(audit.entries[0].hashes, (f"sha256:{H64}",))
        self.assertEqual(audit.issues, ())

    def test_triple_equals_is_exact_pin(self) -> None:
        audit = audit_lock_lines(["pkg===1.0.0+local"])
        self.assertEqual(audit.entries[0].version, "1.0.0+local")
        self.assertEqual(audit.issues, ())

    def test_extras_and_parenthesized_pin_are_accepted(self) -> None:
        audit = audit_lock_lines(["requests[socks,security] (==2.31.0)"])
        self.assertEqual(audit.entries[0].name, "requests")
        self.assertEqual(audit.entries[0].version, "2.31.0")

    def test_inline_and_full_line_comments_are_ignored(self) -> None:
        audit = audit_lock_lines(["# header", "   ", "pkg==1.0  # pinned for CI"])
        self.assertEqual([e.line for e in audit.entries], [3])
        self.assertEqual(audit.issues, ())

    def test_option_lines_are_counted_not_parsed(self) -> None:
        audit = audit_lock_lines(["--index-url https://example.invalid/simple", "-r base.txt", "pkg==1"])
        self.assertEqual(audit.ignored_option_lines, 2)
        self.assertEqual(len(audit.entries), 1)
        self.assertEqual(audit.issues, ())


class TestEmptyAndBoundaryInputs(unittest.TestCase):
    def test_empty_sequence(self) -> None:
        audit = audit_lock_lines([])
        self.assertEqual(audit.entries, ())
        self.assertEqual(audit.issues, ())
        self.assertEqual(audit.duplicates, ())
        self.assertEqual(audit.hash_coverage_ratio, 0.0)
        self.assertEqual(audit.ignored_option_lines, 0)

    def test_only_comments_and_blanks(self) -> None:
        audit = audit_lock_lines(["", "# a", "   # b", "\t"])
        self.assertEqual(audit.entries, ())
        self.assertEqual(audit.hash_coverage_ratio, 0.0)

    def test_tuple_input_is_accepted(self) -> None:
        audit = audit_lock_lines(("pkg==1",))
        self.assertEqual(len(audit.entries), 1)

    def test_single_line_boundary_is_line_one(self) -> None:
        audit = audit_lock_lines(["pkg"])
        self.assertEqual(audit.issues[0].line, 1)

    def test_hash_length_boundaries(self) -> None:
        self.assertEqual(
            audit_lock_lines([f"p==1 --hash=sha256:{'a' * 63}"]).entries, ()
        )
        self.assertEqual(
            len(audit_lock_lines([f"p==1 --hash=sha256:{'a' * 64}"]).entries), 1
        )
        self.assertEqual(
            len(audit_lock_lines([f"p==1 --hash=sha256:{'a' * 65}"]).entries), 0
        )

    def test_name_length_single_character(self) -> None:
        audit = audit_lock_lines(["a==1"])
        self.assertEqual(audit.entries[0].name, "a")

    def test_wildcard_and_range_pins_are_unpinned(self) -> None:
        for spec in ("p==1.*", "p===1.*", "p>=1.0", "p~=1.0", "p!=1.0", "p>=1,<2", "p==1.0,==1.0"):
            with self.subTest(spec=spec):
                audit = audit_lock_lines([spec])
                self.assertIsNone(audit.entries[0].version)
                self.assertEqual(audit.issues[0].kind, UNPINNED)


class TestUnpinnedDetection(unittest.TestCase):
    def test_bare_name_is_unpinned(self) -> None:
        audit = audit_lock_lines(["requests"])
        self.assertEqual(len(audit.entries), 1)
        self.assertFalse(audit.entries[0].pinned)
        self.assertEqual(audit.issues, (
            LockIssue(1, UNPINNED, "line 1: package 'requests' is not pinned with ==<version>"),
        ))

    def test_range_is_unpinned(self) -> None:
        audit = audit_lock_lines(["requests>=2.0"])
        self.assertEqual(audit.issues[0].kind, UNPINNED)
        self.assertEqual(audit.issues[0].line, 1)

    def test_wildcard_pin_is_unpinned(self) -> None:
        audit = audit_lock_lines(["requests==2.*"])
        self.assertIsNone(audit.entries[0].version)

    def test_unpinned_entry_still_counts_for_hash_coverage(self) -> None:
        audit = audit_lock_lines(["a", f"b==1 --hash=sha256:{H64}"])
        self.assertEqual(audit.hash_coverage_ratio, 0.5)

    def test_unpinned_entry_participates_in_duplicates(self) -> None:
        audit = audit_lock_lines(["Foo", "foo==1.0"])
        self.assertEqual(audit.duplicates[0].versions, (None, "1.0"))


class TestMalformedRecords(unittest.TestCase):
    def assert_malformed(self, line: str, line_no: int = 1) -> LockIssue:
        audit = audit_lock_lines([line])
        self.assertEqual(audit.entries, ())
        self.assertEqual(len(audit.issues), 1)
        issue = audit.issues[0]
        self.assertEqual(issue.kind, MALFORMED)
        self.assertEqual(issue.line, line_no)
        return issue

    def test_name_starting_with_punctuation(self) -> None:
        self.assert_malformed("==1.0")

    def test_invalid_name_characters(self) -> None:
        self.assert_malformed("pkg name==1.0")

    def test_bad_specifier_clause(self) -> None:
        self.assert_malformed("pkg==")

    def test_unknown_hash_algorithm(self) -> None:
        self.assert_malformed(f"pkg==1.0 --hash=md5:{'a' * 32}")

    def test_hash_missing_digest(self) -> None:
        self.assert_malformed("pkg==1.0 --hash=sha256:")

    def test_hash_uppercase_digest_rejected(self) -> None:
        self.assert_malformed(f"pkg==1.0 --hash=sha256:{'A' * 64}")

    def test_hash_without_equals_rejected(self) -> None:
        self.assert_malformed(f"pkg==1.0 --hash sha256:{H64}")

    def test_hash_wrong_length(self) -> None:
        self.assert_malformed(f"pkg==1.0 --hash=sha512:{H64}")

    def test_direct_url_reference_is_malformed_without_echoing_url(self) -> None:
        issue = self.assert_malformed("pkg @ https://user:secret@example.invalid/pkg.whl")
        self.assertNotIn("secret", issue.message)
        self.assertNotIn("example.invalid", issue.message)

    def test_empty_marker(self) -> None:
        self.assert_malformed("pkg==1.0 ;")

    def test_malformed_line_does_not_create_entry_but_others_survive(self) -> None:
        audit = audit_lock_lines(["bad name", "good==1.0"])
        self.assertEqual([e.name for e in audit.entries], ["good"])
        self.assertEqual([i.kind for i in audit.issues], [MALFORMED])
        self.assertEqual(audit.issues[0].line, 1)

    def test_malformed_wins_over_unpinned_for_same_line(self) -> None:
        audit = audit_lock_lines([f"pkg --hash=sha256:xyz"])
        self.assertEqual([i.kind for i in audit.issues], [MALFORMED])
        self.assertEqual(audit.entries, ())


class TestInvalidInputErrors(unittest.TestCase):
    def test_single_string_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_lock_lines("pkg==1.0\n")  # type: ignore[arg-type]

    def test_bytes_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_lock_lines(b"pkg==1.0")  # type: ignore[arg-type]

    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            audit_lock_lines(None)  # type: ignore[arg-type]

    def test_non_string_item_is_rejected_with_line_number(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            audit_lock_lines(["pkg==1", 2])  # type: ignore[list-item]
        self.assertIn("line 2", str(ctx.exception))

    def test_embedded_newline_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            audit_lock_lines(["pkg==1\npkg2==2"])
        self.assertIn("line 1", str(ctx.exception))

    def test_embedded_carriage_return_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            audit_lock_lines(["pkg==1\r"])

    def test_normalize_name_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            normalize_name(None)  # type: ignore[arg-type]

    def test_normalize_name_rejects_empty(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            normalize_name("")
        self.assertIn("invalid distribution name", str(ctx.exception))

    def test_normalize_name_rejects_bad_characters(self) -> None:
        with self.assertRaises(ValueError):
            normalize_name("a b")

    def test_normalize_name_rejects_leading_separator(self) -> None:
        with self.assertRaises(ValueError):
            normalize_name("-abc")

    def test_hash_coverage_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage_ratio(["pkg==1"])  # type: ignore[list-item]

    def test_hash_coverage_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage_ratio("abc")  # type: ignore[arg-type]

    def test_find_duplicates_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates([None])  # type: ignore[list-item]

    def test_find_duplicates_rejects_string(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates("abc")  # type: ignore[arg-type]


class TestDuplicates(unittest.TestCase):
    def test_same_name_different_normalization_is_duplicate(self) -> None:
        audit = audit_lock_lines(["Zope_Interface==5.0", "zope.interface==6.0", "pkg==1"])
        self.assertEqual(
            audit.duplicates,
            (DuplicatePackage("zope-interface", (1, 2), ("5.0", "6.0")),),
        )

    def test_identical_duplicate_lines_are_reported(self) -> None:
        audit = audit_lock_lines(["pkg==1.0", "pkg==1.0"])
        self.assertEqual(audit.duplicates[0].lines, (1, 2))
        self.assertEqual(audit.duplicates[0].versions, ("1.0", "1.0"))

    def test_duplicate_groups_sorted_by_normalized_name(self) -> None:
        audit = audit_lock_lines(["b==1", "a==1", "b==2", "a==2"])
        self.assertEqual([d.normalized_name for d in audit.duplicates], ["a", "b"])
        self.assertEqual(audit.duplicates[0].lines, (2, 4))

    def test_single_occurrence_is_not_duplicate(self) -> None:
        audit = audit_lock_lines(["a==1", "b==2"])
        self.assertEqual(audit.duplicates, ())

    def test_find_duplicates_on_empty(self) -> None:
        self.assertEqual(find_duplicates([]), ())

    def test_find_duplicates_direct(self) -> None:
        entries = [entry(3, "x", "1"), entry(1, "X", "2"), entry(2, "y", "3")]
        self.assertEqual(
            find_duplicates(entries),
            (DuplicatePackage("x", (3, 1), ("1", "2")),),
        )


class TestHashCoverage(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(hash_coverage_ratio([]), 0.0)

    def test_all_hashed_is_one(self) -> None:
        self.assertEqual(hash_coverage_ratio([entry(1, "a", "1", (H64,))]), 1.0)

    def test_none_hashed_is_zero(self) -> None:
        self.assertEqual(hash_coverage_ratio([entry(1, "a", "1")]), 0.0)

    def test_one_third(self) -> None:
        entries = [entry(1, "a", "1", (H64,)), entry(2, "b", "1"), entry(3, "c", "1")]
        self.assertAlmostEqual(hash_coverage_ratio(entries), 1 / 3)


class TestResultTypesAndDeterminism(unittest.TestCase):
    def test_entries_and_issues_are_frozen(self) -> None:
        audit = audit_lock_lines(["pkg==1"])
        with self.assertRaises(dataclasses.FrozenInstanceError):
            audit.entries[0].version = "2"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            audit.hash_coverage_ratio = 1.0  # type: ignore[misc]

    def test_issues_sorted_by_line_then_kind(self) -> None:
        audit = audit_lock_lines(["loose", "bad name", "other>=1"])
        self.assertEqual([i.line for i in audit.issues], [1, 2, 3])
        self.assertEqual([i.kind for i in audit.issues], [UNPINNED, MALFORMED, UNPINNED])

    def test_repeated_calls_are_identical(self) -> None:
        lines = ["b==1", "a", "A==2", f"c==3 --hash=sha256:{H64}", "# x", "bad name"]
        self.assertEqual(audit_lock_lines(lines), audit_lock_lines(list(lines)))

    def test_input_list_is_not_mutated(self) -> None:
        lines = ["pkg==1", "other"]
        snapshot = list(lines)
        audit_lock_lines(lines)
        self.assertEqual(lines, snapshot)

    def test_normalize_name(self) -> None:
        self.assertEqual(normalize_name("Foo_Bar.baz--qux"), "foo-bar-baz-qux")


if __name__ == "__main__":
    unittest.main()
