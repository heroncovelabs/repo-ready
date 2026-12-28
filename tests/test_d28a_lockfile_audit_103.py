import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d28a_lockfile_audit_103 import (
    HASH_LENGTHS,
    DuplicatePackage,
    HashCoverage,
    LockEntry,
    LockfileAudit,
    LockfileError,
    audit_lockfile,
    canonical_name,
    find_duplicates,
    find_unpinned,
    hash_coverage,
    parse_lockfile,
)

H64 = "a" * 64
H64B = "b" * 64
H128 = "c" * 128


def line(name: str, version: str = "1.0", digest: str = H64) -> str:
    return f"{name}=={version} --hash=sha256:{digest}"


class TestParseHappyPath(unittest.TestCase):
    def test_parses_pinned_hashed_lines_in_file_order(self) -> None:
        text = "\n".join(
            [
                "zeta==2.0 --hash=sha256:" + H64,
                "alpha==1.2.3 --hash=sha256:" + H64B + " --hash=sha512:" + H128,
            ]
        )
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["zeta", "alpha"])
        self.assertEqual(entries[0].version, "2.0")
        self.assertEqual(entries[0].operator, "==")
        self.assertEqual(entries[0].line_number, 1)
        self.assertEqual(entries[1].line_number, 2)
        self.assertEqual(entries[1].hashes, (("sha256", H64B), ("sha512", H128)))

    def test_entry_is_frozen_and_typed(self) -> None:
        (entry,) = parse_lockfile(line("pytest", "9.1.1"))
        self.assertIsInstance(entry, LockEntry)
        self.assertIsInstance(entry.hashes, tuple)
        with self.assertRaises(FrozenInstanceError):
            entry.name = "other"  # type: ignore[misc]

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        text = "# header\n\n   \n" + line("a") + "  # trailing note\n#" + line("b") + "\n"
        entries = parse_lockfile(text)
        self.assertEqual([e.name for e in entries], ["a"])
        self.assertEqual(entries[0].line_number, 4)

    def test_crlf_line_endings_and_surrounding_whitespace(self) -> None:
        text = "  " + line("a") + "  \r\n" + line("b") + "\r\n"
        self.assertEqual([e.name for e in parse_lockfile(text)], ["a", "b"])

    def test_spaces_around_operator_and_extra_hash_spacing(self) -> None:
        text = f"pkg == 1.0   --hash=sha256:{H64}"
        (entry,) = parse_lockfile(text)
        self.assertEqual((entry.name, entry.version), ("pkg", "1.0"))
        self.assertTrue(entry.pinned)

    def test_hash_digest_is_lowercased(self) -> None:
        (entry,) = parse_lockfile(f"pkg==1.0 --hash=sha256:{'AB' * 32}")
        self.assertEqual(entry.hashes, (("sha256", "ab" * 32),))

    def test_all_supported_algorithms_accepted(self) -> None:
        for alg, length in HASH_LENGTHS.items():
            with self.subTest(alg=alg):
                (entry,) = parse_lockfile(f"pkg==1.0 --hash={alg}:{'0' * length}")
                self.assertEqual(entry.hashes, ((alg, "0" * length),))

    def test_local_version_and_prerelease_versions(self) -> None:
        text = "\n".join(
            [
                f"pkg==1.0.0rc1+local.2 --hash=sha256:{H64}",
                f"other==2!3.0.post1 --hash=sha256:{H64}",
            ]
        )
        entries = parse_lockfile(text)
        self.assertEqual([e.version for e in entries], ["1.0.0rc1+local.2", "2!3.0.post1"])
        self.assertTrue(all(e.pinned for e in entries))


class TestParseEdgeCases(unittest.TestCase):
    def test_empty_string_yields_no_entries(self) -> None:
        self.assertEqual(parse_lockfile(""), ())

    def test_only_comments_yields_no_entries(self) -> None:
        self.assertEqual(parse_lockfile("# a\n# b\n"), ())

    def test_single_character_name_and_version(self) -> None:
        (entry,) = parse_lockfile("a==1")
        self.assertEqual((entry.name, entry.version), ("a", "1"))

    def test_no_trailing_newline(self) -> None:
        self.assertEqual(len(parse_lockfile(line("a") + "\n" + line("b"))), 2)

    def test_bare_name_is_unpinned_without_hashes(self) -> None:
        (entry,) = parse_lockfile("requests")
        self.assertIsNone(entry.version)
        self.assertIsNone(entry.operator)
        self.assertFalse(entry.pinned)
        self.assertFalse(entry.has_hashes)

    def test_range_operator_is_parsed_as_unpinned(self) -> None:
        (entry,) = parse_lockfile(f"pkg>=1.0 --hash=sha256:{H64}")
        self.assertEqual((entry.operator, entry.version), (">=", "1.0"))
        self.assertFalse(entry.pinned)

    def test_wildcard_pin_is_unpinned(self) -> None:
        (entry,) = parse_lockfile("pkg==1.*")
        self.assertEqual(entry.version, "1.*")
        self.assertFalse(entry.pinned)

    def test_arbitrary_equality_is_not_a_pin(self) -> None:
        (entry,) = parse_lockfile("pkg===1.0")
        self.assertEqual(entry.operator, "===")
        self.assertFalse(entry.pinned)

    def test_hash_digest_boundary_lengths(self) -> None:
        (entry,) = parse_lockfile(f"pkg==1.0 --hash=sha256:{'f' * 64}")
        self.assertEqual(len(entry.hashes[0][1]), 64)

    def test_entries_keep_file_order_with_repeated_names(self) -> None:
        text = "\n".join([line("b"), line("a"), line("b", "2.0")])
        entries = parse_lockfile(text)
        self.assertEqual([(e.name, e.line_number) for e in entries], [("b", 1), ("a", 2), ("b", 3)])


class TestParseErrors(unittest.TestCase):
    def assertMalformed(self, text: str, fragment: str = "") -> None:
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile(text)
        self.assertIn("line ", str(ctx.exception))
        if fragment:
            self.assertIn(fragment, str(ctx.exception))

    def test_non_string_input_raises_type_error(self) -> None:
        for bad in (None, b"pkg==1.0", 3, ["pkg==1.0"]):
            with self.subTest(value=bad), self.assertRaises(TypeError):
                parse_lockfile(bad)  # type: ignore[arg-type]

    def test_operator_without_version(self) -> None:
        self.assertMalformed("pkg==", "line 1")

    def test_name_starting_with_symbol(self) -> None:
        self.assertMalformed("-pkg==1.0", "line 1")

    def test_name_ending_with_separator(self) -> None:
        self.assertMalformed("pkg-==1.0")

    def test_missing_separator_between_name_and_hash(self) -> None:
        self.assertMalformed("pkg--hash=sha256:" + H64)

    def test_unknown_token_after_requirement(self) -> None:
        self.assertMalformed("pkg==1.0 extra", "malformed requirement")

    def test_comma_specifier_is_rejected(self) -> None:
        self.assertMalformed("pkg>=1.0,<2.0")

    def test_double_operator_is_rejected(self) -> None:
        self.assertMalformed("pkg==1.0==2.0")

    def test_unsupported_hash_algorithm(self) -> None:
        self.assertMalformed(f"pkg==1.0 --hash=md5:{'0' * 32}", "unsupported hash algorithm 'md5'")

    def test_hash_missing_digest(self) -> None:
        self.assertMalformed("pkg==1.0 --hash=sha256:", "malformed hash")

    def test_hash_missing_algorithm(self) -> None:
        self.assertMalformed(f"pkg==1.0 --hash={H64}", "malformed hash")

    def test_hash_wrong_length(self) -> None:
        self.assertMalformed(f"pkg==1.0 --hash=sha256:{'a' * 63}", "64 hex characters")
        self.assertMalformed(f"pkg==1.0 --hash=sha512:{'a' * 64}", "128 hex characters")

    def test_hash_non_hex_digest(self) -> None:
        self.assertMalformed(f"pkg==1.0 --hash=sha256:{'g' * 64}", "64 hex characters")

    def test_error_reports_correct_line_number(self) -> None:
        text = line("a") + "\n# comment\n\nbad line here"
        with self.assertRaises(LockfileError) as ctx:
            parse_lockfile(text)
        self.assertIn("line 4", str(ctx.exception))

    def test_lockfile_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(LockfileError, ValueError))


class TestCanonicalName(unittest.TestCase):
    def test_normalises_case_and_separators(self) -> None:
        self.assertEqual(canonical_name("Typing_Extensions"), "typing-extensions")
        self.assertEqual(canonical_name("zope.interface"), "zope-interface")
        self.assertEqual(canonical_name("a--__..b"), "a-b")

    def test_empty_name_rejected(self) -> None:
        with self.assertRaises(LockfileError):
            canonical_name("")

    def test_non_string_rejected(self) -> None:
        with self.assertRaises(TypeError):
            canonical_name(None)  # type: ignore[arg-type]


class TestFindUnpinned(unittest.TestCase):
    def test_reports_only_non_exact_pins_in_file_order(self) -> None:
        text = "\n".join(
            [
                line("good"),
                "bare",
                "ranged>=1.0",
                "wild==2.*",
                "arb===3.0",
            ]
        )
        unpinned = find_unpinned(parse_lockfile(text))
        self.assertEqual([e.name for e in unpinned], ["bare", "ranged", "wild", "arb"])

    def test_all_pinned_yields_empty(self) -> None:
        self.assertEqual(find_unpinned(parse_lockfile(line("a"))), ())

    def test_empty_input_yields_empty(self) -> None:
        self.assertEqual(find_unpinned([]), ())

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned(["pkg==1.0"])  # type: ignore[list-item]

    def test_rejects_string_as_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_unpinned("pkg==1.0")  # type: ignore[arg-type]


class TestFindDuplicates(unittest.TestCase):
    def test_detects_duplicate_names_across_spellings(self) -> None:
        text = "\n".join(
            [
                line("Zope_Interface", "5.0"),
                line("alpha"),
                line("zope-interface", "5.1"),
            ]
        )
        dups = find_duplicates(parse_lockfile(text))
        self.assertEqual(
            dups,
            (
                DuplicatePackage(
                    name="zope-interface",
                    line_numbers=(1, 3),
                    versions=("5.0", "5.1"),
                ),
            ),
        )

    def test_same_name_same_version_is_still_duplicate(self) -> None:
        dups = find_duplicates(parse_lockfile(line("a") + "\n" + line("a")))
        self.assertEqual(dups[0].line_numbers, (1, 2))

    def test_output_sorted_by_canonical_name(self) -> None:
        text = "\n".join(
            [line("b"), line("a"), line("b"), line("a"), line("c")]
        )
        dups = find_duplicates(parse_lockfile(text))
        self.assertEqual([d.name for d in dups], ["a", "b"])
        self.assertEqual(dups[0].line_numbers, (2, 4))

    def test_no_duplicates(self) -> None:
        self.assertEqual(find_duplicates(parse_lockfile(line("a") + "\n" + line("b"))), ())

    def test_empty_input(self) -> None:
        self.assertEqual(find_duplicates(()), ())

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            find_duplicates([None])  # type: ignore[list-item]


class TestHashCoverage(unittest.TestCase):
    def test_partial_coverage_ratio(self) -> None:
        text = "\n".join([line("a"), "b==1.0", line("c"), "d"])
        cov = hash_coverage(parse_lockfile(text))
        self.assertEqual(cov, HashCoverage(total=4, with_hashes=2, ratio=0.5))

    def test_full_coverage(self) -> None:
        cov = hash_coverage(parse_lockfile(line("a") + "\n" + line("b")))
        self.assertEqual(cov.ratio, 1.0)
        self.assertEqual((cov.total, cov.with_hashes), (2, 2))

    def test_zero_coverage(self) -> None:
        self.assertEqual(hash_coverage(parse_lockfile("a==1.0\nb==2.0")).ratio, 0.0)

    def test_empty_input_ratio_is_zero(self) -> None:
        self.assertEqual(hash_coverage(()), HashCoverage(total=0, with_hashes=0, ratio=0.0))

    def test_one_of_three_ratio(self) -> None:
        text = "\n".join([line("a"), "b==1.0", "c==1.0"])
        self.assertAlmostEqual(hash_coverage(parse_lockfile(text)).ratio, 1 / 3)

    def test_rejects_non_entries(self) -> None:
        with self.assertRaises(TypeError):
            hash_coverage(None)  # type: ignore[arg-type]


class TestAuditLockfile(unittest.TestCase):
    def test_combined_report(self) -> None:
        text = "\n".join(
            [
                "# lock",
                line("alpha"),
                "beta",
                line("ALPHA", "2.0"),
            ]
        )
        audit = audit_lockfile(text)
        self.assertIsInstance(audit, LockfileAudit)
        self.assertEqual(len(audit.entries), 3)
        self.assertEqual([e.name for e in audit.unpinned], ["beta"])
        self.assertEqual([d.name for d in audit.duplicates], ["alpha"])
        self.assertEqual(audit.coverage, HashCoverage(total=3, with_hashes=2, ratio=2 / 3))
        self.assertFalse(audit.ok)

    def test_clean_lockfile_is_ok(self) -> None:
        audit = audit_lockfile(line("a") + "\n" + line("b", "2.0"))
        self.assertTrue(audit.ok)
        self.assertEqual(audit.unpinned, ())
        self.assertEqual(audit.duplicates, ())

    def test_empty_lockfile_has_no_findings_and_is_ok(self) -> None:
        audit = audit_lockfile("")
        self.assertEqual(audit.entries, ())
        self.assertEqual(audit.coverage.ratio, 0.0)
        self.assertTrue(audit.ok)

    def test_missing_hash_makes_audit_not_ok(self) -> None:
        self.assertFalse(audit_lockfile("a==1.0").ok)

    def test_malformed_input_propagates_error(self) -> None:
        with self.assertRaises(LockfileError):
            audit_lockfile("a==1.0 --hash=md5:00")

    def test_non_string_propagates_type_error(self) -> None:
        with self.assertRaises(TypeError):
            audit_lockfile(None)  # type: ignore[arg-type]

    def test_deterministic_output(self) -> None:
        text = "\n".join([line("b"), "a", line("a", "2.0"), "c>=1"])
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))


class TestDeterminism(unittest.TestCase):
    def test_duplicate_reports_independent_of_line_order(self) -> None:
        lines = [line("x", "1.0"), line("y"), line("x", "2.0")]
        forward = find_duplicates(parse_lockfile("\n".join(lines)))
        backward = find_duplicates(parse_lockfile("\n".join(reversed(lines))))
        self.assertEqual(forward[0].versions, ("1.0", "2.0"))
        self.assertEqual(backward[0].versions, ("2.0", "1.0"))
        self.assertEqual(forward[0].name, backward[0].name)


if __name__ == "__main__":
    unittest.main()
