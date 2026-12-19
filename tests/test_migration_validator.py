import hashlib
import json
import unittest

from repo_ready.migration_validator import (
    DEFAULT_ROLLBACK,
    ERROR,
    MIGRATION_KEYS,
    RULES,
    STATUSES,
    WARNING,
    Migration,
    MigrationFinding,
    MigrationReport,
    MigrationValidator,
    checksum_sql,
    expected_checksum,
    render_migration_report,
    suggest_migrations,
    validate_migrations,
)


def digest(version: int, sql: str, name: str | None = None) -> str:
    """Expected checksum for a default-named migration."""
    return expected_checksum(version, name or f"migration_{version}", sql)


def applied(version: int, sql: str = "SELECT 1;", rollback: str | None = "SELECT 1;", **extra) -> dict:
    """A fully valid applied migration record."""
    record = {
        "version": version,
        "sql": sql,
        "rollback_sql": rollback,
        "applied": True,
        "checksum": digest(version, sql, extra.get("name")),
    }
    record.update(extra)
    return record


def pending(version: int, sql: str = "SELECT 2;", rollback: str | None = "SELECT 2;", **extra) -> dict:
    """A fully valid pending migration record."""
    record = {"version": version, "sql": sql, "rollback_sql": rollback, "applied": False}
    record.update(extra)
    return record


def bare_pending(version: int, sql: str = "SELECT 2;", **extra) -> dict:
    """A pending migration with no rollback, so rollback_missing warns."""
    record = {"version": version, "sql": sql, "applied": False}
    record.update(extra)
    return record


def pairs(report: MigrationReport) -> list[tuple[str, str]]:
    """Compact (rule, severity) view of a report's findings."""
    return [(finding.rule, finding.severity) for finding in report.findings]


class TestChecksumHelpers(unittest.TestCase):
    def test_checksum_sql_is_sha256_of_utf8_text(self) -> None:
        self.assertEqual(checksum_sql("SELECT 1;"), hashlib.sha256(b"SELECT 1;").hexdigest())
        self.assertEqual(len(checksum_sql("SELECT 1;")), 64)

    def test_checksum_sql_normalizes_line_endings(self) -> None:
        lf = "CREATE TABLE t (id int);\nALTER TABLE t ADD c int;\n"
        crlf = lf.replace("\n", "\r\n")
        cr = lf.replace("\n", "\r")
        self.assertEqual(checksum_sql(lf), checksum_sql(crlf))
        self.assertEqual(checksum_sql(lf), checksum_sql(cr))

    def test_checksum_sql_distinguishes_content(self) -> None:
        self.assertNotEqual(checksum_sql("SELECT 1;"), checksum_sql("SELECT 2;"))
        self.assertNotEqual(checksum_sql("SELECT 1;"), checksum_sql("SELECT 1; "))

    def test_checksum_sql_rejects_non_strings(self) -> None:
        for value in (1, None, b"SELECT 1;", ["SELECT 1;"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    checksum_sql(value)  # type: ignore[arg-type]

    def test_expected_checksum_pins_identity_and_sql(self) -> None:
        first = expected_checksum(1, "init", "SELECT 1;")
        self.assertEqual(first, checksum_sql("0001_init\nSELECT 1;"))
        self.assertEqual(expected_checksum(1, "init", "SELECT 1;"), first)
        self.assertNotEqual(expected_checksum(2, "init", "SELECT 1;"), first)
        self.assertNotEqual(expected_checksum(1, "other", "SELECT 1;"), first)
        self.assertNotEqual(expected_checksum(1, "init", "SELECT 2;"), first)

    def test_expected_checksum_pads_version_to_four_digits(self) -> None:
        self.assertEqual(expected_checksum(7, "n", "x"), checksum_sql("0007_n\nx"))
        self.assertEqual(expected_checksum(12345, "n", "x"), checksum_sql("12345_n\nx"))

    def test_expected_checksum_validates_arguments(self) -> None:
        for version in (0, -1, True, False, 1.0, "1"):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    expected_checksum(version, "n", "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            expected_checksum(1, 2, "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            expected_checksum(1, "n", None)  # type: ignore[arg-type]


class TestCleanSequences(unittest.TestCase):
    def test_empty_sequence_is_valid(self) -> None:
        report = validate_migrations([])
        self.assertTrue(report.valid)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.migrations, ())
        self.assertEqual(report.errors, ())
        self.assertEqual(report.warnings, ())
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 0)
        self.assertEqual(report.versions, ())
        self.assertEqual(report.applied_count, 0)

    def test_none_is_treated_as_empty(self) -> None:
        self.assertTrue(validate_migrations(None).valid)
        self.assertTrue(MigrationValidator().is_valid(None))

    def test_all_applied_with_rollbacks_and_checksums(self) -> None:
        migrations = [
            applied(1, "CREATE TABLE users (id int);", "DROP TABLE users;"),
            applied(2, "ALTER TABLE users ADD COLUMN email text;", "ALTER TABLE users DROP COLUMN email;"),
            applied(3, "CREATE INDEX users_email ON users (email);", "DROP INDEX users_email;"),
        ]
        report = validate_migrations(migrations)
        self.assertTrue(report.valid)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.versions, (1, 2, 3))
        self.assertEqual(report.applied_count, 3)
        self.assertEqual(len(report.migrations), 3)
        self.assertEqual(report.rules(), ())

    def test_applied_prefix_then_pending(self) -> None:
        migrations = [
            applied(1),
            applied(2),
            pending(3),
            pending(4),
        ]
        report = validate_migrations(migrations)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.applied_count, 2)

    def test_pending_without_checksum_is_valid(self) -> None:
        report = validate_migrations([pending(1, rollback="SELECT 1;")])
        self.assertTrue(report.valid)
        self.assertEqual(report.findings, ())

    def test_migration_instances_are_accepted(self) -> None:
        records = [
            Migration(
                version=1,
                name="init",
                sql="SELECT 1;",
                rollback_sql="SELECT 2;",
                applied=True,
                checksum=expected_checksum(1, "init", "SELECT 1;"),
            ),
            Migration(version=2, name="later", sql="SELECT 3;", rollback_sql="SELECT 4;"),
        ]
        report = validate_migrations(records)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.versions, (1, 2))
        self.assertIsInstance(report.migrations[0], Migration)

    def test_plain_strings_are_sql_at_their_position(self) -> None:
        report = validate_migrations(["CREATE TABLE a (id int);", "SELECT 1;"])
        self.assertTrue(report.valid)
        self.assertEqual(report.versions, (1, 2))
        self.assertEqual(report.migrations[0].sql, "CREATE TABLE a (id int);")
        self.assertEqual(report.migrations[0].name, "migration_1")
        # unapplied without rollback is only a warning
        self.assertEqual(pairs(report), [("rollback_missing", WARNING)] * 2)

    def test_status_field_marks_migrations_applied(self) -> None:
        migrations = [
            {"version": 1, "sql": "a", "rollback_sql": "ra", "status": "applied", "checksum": digest(1, "a")},
            {"version": 2, "sql": "b", "rollback_sql": "rb", "status": "pending"},
            {"version": 3, "sql": "c", "rollback_sql": "rc", "status": "failed"},
            {"version": 4, "sql": "d", "rollback_sql": "rd", "status": "rolled_back"},
        ]
        report = validate_migrations(migrations)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual([m.applied for m in report.migrations], [True, False, False, False])
        self.assertEqual(report.applied_count, 1)
        self.assertEqual(STATUSES, ("applied", "pending", "failed", "rolled_back"))

    def test_explicit_applied_flag_wins_over_status(self) -> None:
        record = {"version": 1, "sql": "a", "rollback_sql": "ra", "status": "pending", "applied": True}
        report = validate_migrations([record])
        self.assertTrue(report.migrations[0].applied)
        self.assertEqual(pairs(report), [("checksum_mismatch", ERROR)])

    def test_field_aliases_content_up_sql_down_sql_rollback(self) -> None:
        by_content = validate_migrations(
            [{"version": 1, "content": "x", "down_sql": "y", "applied": True, "checksum": digest(1, "x")}]
        )
        by_aliases = validate_migrations(
            [{"version": 1, "up_sql": "x", "rollback": "y", "applied": True, "checksum": digest(1, "x")}]
        )
        self.assertTrue(by_content.valid, by_content.findings)
        self.assertTrue(by_aliases.valid, by_aliases.findings)
        self.assertEqual(by_content.migrations[0].sql, "x")
        self.assertEqual(by_content.migrations[0].rollback_sql, "y")
        self.assertEqual(by_aliases.migrations[0].rollback_sql, "y")

    def test_sql_prefers_sql_then_content_then_up_sql(self) -> None:
        record = {"version": 1, "sql": "s", "content": "c", "up_sql": "u", "rollback_sql": "r"}
        self.assertEqual(validate_migrations([record]).migrations[0].sql, "s")
        del record["sql"]
        self.assertEqual(validate_migrations([record]).migrations[0].sql, "c")
        del record["content"]
        self.assertEqual(validate_migrations([record]).migrations[0].sql, "u")

    def test_default_name_follows_version(self) -> None:
        report = validate_migrations([{"version": 7, "sql": "x", "rollback_sql": "r"}])
        self.assertEqual(report.migrations[0].name, "migration_7")

    def test_digit_string_version_is_accepted(self) -> None:
        record = applied(2, "x", name="two")
        record["version"] = "2"
        report = validate_migrations([record])
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.migrations[0].version, 2)
        self.assertEqual(report.versions, (2,))

    def test_uppercase_and_whitespace_checksum_matches(self) -> None:
        record = applied(1, "x")
        record["checksum"] = "  " + record["checksum"].upper() + "\n"
        report = validate_migrations([record])
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.migrations[0].checksum, digest(1, "x"))

    def test_crlf_sql_checksum_matches_lf_digest(self) -> None:
        lf = "CREATE TABLE t (id int);\nSELECT 1;\n"
        record = applied(1, lf.replace("\n", "\r\n"))
        record["checksum"] = digest(1, lf)
        self.assertTrue(validate_migrations([record]).valid)

    def test_previous_checksum_that_differs_is_allowed(self) -> None:
        record = applied(1, "x", previous_checksum=checksum_sql("old"))
        report = validate_migrations([record])
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())

    def test_non_empty_extras_are_preserved(self) -> None:
        record = applied(1, "x", author="dev", ticket=42)
        report = validate_migrations([record])
        self.assertEqual(report.migrations[0].extra, {"author": "dev", "ticket": 42})
        self.assertEqual(report.migrations[0].to_dict()["author"], "dev")
        self.assertEqual(report.migrations[0].to_dict()["ticket"], 42)

    def test_input_order_does_not_leak_through_mapping_key_order(self) -> None:
        forward = {"version": 1, "sql": "x", "rollback_sql": "r", "applied": True, "checksum": digest(1, "x")}
        backward = dict(reversed(list(forward.items())))
        self.assertEqual(validate_migrations([forward]), validate_migrations([backward]))
        self.assertEqual(
            render_migration_report(validate_migrations([forward])),
            render_migration_report(validate_migrations([backward])),
        )


class TestInvalidVersion(unittest.TestCase):
    def test_non_positive_and_non_integer_versions(self) -> None:
        bad_values = [0, -1, -100, True, False, 1.5, 2.0, "x", "", "  ", "1.0", "0", "-3", "²", "١", None, [], {}]
        for value in bad_values:
            with self.subTest(version=value):
                report = validate_migrations([{"version": value, "sql": "x", "rollback_sql": "r"}])
                self.assertFalse(report.valid)
                self.assertEqual(pairs(report).count(("invalid_version", ERROR)), 1)
                self.assertEqual(report.by_rule("invalid_version")[0].position, 1)

    def test_missing_version_key(self) -> None:
        report = validate_migrations([{"sql": "x", "rollback_sql": "r"}])
        finding = report.by_rule("invalid_version")[0]
        self.assertEqual((finding.position, finding.version, finding.severity), (1, "missing", ERROR))

    def test_version_text_for_invalid_values(self) -> None:
        cases = {"x": "x", None: "missing", True: "True", 1.5: "1.5", -2: "-2", 0: "0"}
        for value, text in cases.items():
            with self.subTest(version=value):
                report = validate_migrations([{"version": value, "sql": "x", "rollback_sql": "r"}])
                self.assertEqual(report.by_rule("invalid_version")[0].version, text)

    def test_invalid_version_is_not_counted_as_contiguous(self) -> None:
        report = validate_migrations(
            [
                applied(1),
                {"version": "oops", "sql": "x", "rollback_sql": "r"},
                pending(2),
            ]
        )
        self.assertEqual(report.by_rule("invalid_version")[0].position, 2)
        self.assertEqual(report.by_rule("contiguous_versions"), ())
        self.assertEqual(report.versions, (1, 2))

    def test_invalid_version_has_no_checksum_or_order_findings(self) -> None:
        report = validate_migrations(
            [
                applied(1),
                {"version": "x", "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64},
            ]
        )
        self.assertEqual(
            [(f.rule, f.position) for f in report.findings], [("invalid_version", 2)]
        )

    def test_invalid_version_still_gets_rollback_requirement(self) -> None:
        report = validate_migrations([{"version": "x", "sql": "a", "applied": True}])
        self.assertEqual(
            pairs(report),
            [("invalid_version", ERROR), ("rollback_missing", ERROR)],
        )

    def test_invalid_version_record_is_kept_in_migrations(self) -> None:
        report = validate_migrations([{"version": "x", "sql": "a", "rollback_sql": "r"}])
        self.assertEqual(len(report.migrations), 1)
        self.assertFalse(report.migrations[0].is_valid_version)
        self.assertEqual(report.migrations[0].version, "x")
        self.assertEqual(report.migrations[0].name, "unversioned")
        self.assertIsNone(report.migrations[0].computed_checksum)


class TestDuplicateVersion(unittest.TestCase):
    def test_duplicate_reports_every_later_occurrence(self) -> None:
        report = validate_migrations([applied(1), pending(1), pending(1, sql="other")])
        dupes = report.by_rule("duplicate_version")
        self.assertEqual([(f.position, f.version) for f in dupes], [(2, "1"), (3, "1")])
        self.assertEqual({f.severity for f in dupes}, {ERROR})
        self.assertFalse(report.valid)

    def test_duplicate_message_names_first_occurrence(self) -> None:
        report = validate_migrations([pending(2, sql="a"), pending(1), pending(2, sql="b")])
        dupe = report.by_rule("duplicate_version")[0]
        self.assertEqual(dupe.position, 3)
        self.assertIn("first seen at position 1", dupe.message)

    def test_duplicates_are_not_a_contiguity_problem(self) -> None:
        report = validate_migrations([pending(1), pending(1), pending(2)])
        self.assertEqual(report.by_rule("duplicate_version")[0].position, 2)
        self.assertEqual(report.by_rule("contiguous_versions"), ())

    def test_first_record_stays_canonical_for_checksums(self) -> None:
        good = applied(1, "a")
        duplicate = {"version": 1, "sql": "b", "rollback_sql": "r", "applied": False, "checksum": "0" * 64}
        report = validate_migrations([good, duplicate])
        # the duplicate is flagged once for duplication; its wrong checksum is not re-reported
        self.assertEqual(pairs(report), [("duplicate_version", ERROR)])

    def test_canonical_record_is_held_to_checksum_requirement(self) -> None:
        bad = {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64}
        report = validate_migrations([bad, pending(1, sql="b")])
        self.assertEqual(
            [(f.rule, f.position) for f in report.findings],
            [("checksum_mismatch", 1), ("duplicate_version", 2)],
        )

    def test_duplicate_after_applied_is_also_out_of_order(self) -> None:
        report = validate_migrations([applied(1, "a"), applied(1, "b")])
        self.assertEqual(report.rules(), ("duplicate_version", "applied_order"))
        self.assertEqual(report.by_rule("applied_order")[0].position, 2)


class TestContiguity(unittest.TestCase):
    def test_gap_between_applied_versions(self) -> None:
        report = validate_migrations([applied(1), applied(3), applied(4)])
        contiguity = report.by_rule("contiguous_versions")
        self.assertEqual(len(contiguity), 1)
        finding = contiguity[0]
        self.assertEqual((finding.severity, finding.position, finding.version), (ERROR, 2, "3"))
        self.assertIn("missing version(s) 2", finding.message)
        self.assertIn("versions [1, 3, 4]", finding.message)

    def test_multiple_gaps_are_listed_in_one_finding(self) -> None:
        report = validate_migrations([pending(1), pending(4), pending(6)])
        contiguity = report.by_rule("contiguous_versions")
        self.assertEqual(len(contiguity), 1)
        self.assertIn("2, 3, 5", contiguity[0].message)

    def test_unapplied_sequence_must_start_at_one(self) -> None:
        report = validate_migrations([pending(2), pending(3)])
        self.assertEqual(pairs(report), [("contiguous_versions", ERROR)])
        self.assertEqual(report.by_rule("contiguous_versions")[0].position, 1)
        self.assertIn("missing version(s) 1", report.by_rule("contiguous_versions")[0].message)

    def test_applied_sequence_may_start_above_one(self) -> None:
        report = validate_migrations([applied(5), applied(6), pending(7)])
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())

    def test_gap_after_pruned_prefix_is_reported(self) -> None:
        report = validate_migrations([applied(5), applied(7)])
        contiguity = report.by_rule("contiguous_versions")
        self.assertEqual(len(contiguity), 1)
        self.assertEqual(contiguity[0].position, 2)
        self.assertIn("missing version(s) 6", contiguity[0].message)

    def test_anchor_with_invalid_version_in_front(self) -> None:
        report = validate_migrations(
            [{"version": "x", "sql": "a", "rollback_sql": "r"}, pending(1), pending(3)]
        )
        contiguity = report.by_rule("contiguous_versions")[0]
        self.assertEqual((contiguity.position, contiguity.version), (3, "3"))

    def test_anchor_at_first_record_when_versions_shift(self) -> None:
        report = validate_migrations([pending(3), pending(2, rollback="r")])
        self.assertIn("missing version(s) 1", report.by_rule("contiguous_versions")[0].message)

    def test_single_migration_one_is_contiguous(self) -> None:
        self.assertEqual(validate_migrations([applied(1)]).findings, ())

    def test_no_contiguity_finding_without_valid_versions(self) -> None:
        report = validate_migrations([{"version": "x", "sql": "a", "rollback_sql": "r"}])
        self.assertEqual(report.by_rule("contiguous_versions"), ())

    def test_contiguity_finding_carries_validations_other_warnings(self) -> None:
        report = validate_migrations([applied(1), {"version": 3, "sql": "c", "applied": False}])
        self.assertEqual(
            pairs(report),
            [("contiguous_versions", ERROR), ("rollback_missing", WARNING)],
        )


class TestAppliedOrder(unittest.TestCase):
    def test_applied_after_unapplied_is_out_of_order(self) -> None:
        report = validate_migrations([pending(1), applied(2)])
        finding = report.by_rule("applied_order")[0]
        self.assertEqual((finding.severity, finding.position, finding.version), (ERROR, 2, "2"))
        self.assertIn("prefix", finding.message)

    def test_every_applied_record_after_the_first_pending_is_flagged(self) -> None:
        report = validate_migrations([pending(1), applied(2), applied(3)])
        self.assertEqual([f.position for f in report.by_rule("applied_order")], [2, 3])

    def test_applied_versions_must_increase(self) -> None:
        report = validate_migrations([applied(2), applied(1)])
        order = report.by_rule("applied_order")
        self.assertEqual(len(order), 1)
        self.assertEqual((order[0].position, order[0].version), (2, "1"))
        self.assertIn("after version 2", order[0].message)

    def test_unapplied_version_below_applied_is_out_of_order(self) -> None:
        report = validate_migrations([applied(2), pending(1, rollback="r")])
        order = report.by_rule("applied_order")
        self.assertEqual(len(order), 1)
        self.assertEqual(order[0].position, 2)
        self.assertIn("sorts before applied version 2", order[0].message)

    def test_same_version_applied_twice_is_out_of_order(self) -> None:
        report = validate_migrations([applied(1, "a"), applied(1, "b")])
        order = report.by_rule("applied_order")
        self.assertEqual(order[0].position, 2)
        self.assertIn("must increase", order[0].message)

    def test_applied_timestamps_must_not_go_backwards(self) -> None:
        report = validate_migrations(
            [
                applied(1, applied_at="2024-03-01T10:00:00Z"),
                applied(2, applied_at="2024-01-01T10:00:00Z"),
            ]
        )
        order = report.by_rule("applied_order")
        self.assertEqual(len(order), 1)
        self.assertEqual(order[0].position, 2)
        self.assertIn("2024-01-01T10:00:00Z", order[0].message)
        self.assertIn("2024-03-01T10:00:00Z", order[0].message)

    def test_applied_timestamps_may_be_equal_after_normalization(self) -> None:
        report = validate_migrations(
            [
                applied(1, applied_at="2024-03-01T10:00:00Z"),
                applied(2, applied_at="  2024-03-01T10:00:00Z "),
                applied(3, applied_at="2024-03-01 10:00:00Z"),
            ]
        )
        self.assertEqual(report.by_rule("applied_order"), ())

    def test_internal_whitespace_is_collapsed_for_timestamps(self) -> None:
        report = validate_migrations(
            [
                applied(1, applied_at="2024-03-01  10:00:00Z"),
                applied(2, applied_at="2024-03-01\t10:00:00Z"),
            ]
        )
        self.assertEqual(report.findings, ())

    def test_timestamps_on_unapplied_records_are_ignored(self) -> None:
        report = validate_migrations(
            [
                applied(1, applied_at="2024-03-01T10:00:00Z"),
                pending(2, applied_at="2000-01-01T00:00:00Z"),
                pending(3, applied_at="1999-01-01T00:00:00Z"),
            ]
        )
        self.assertEqual(report.by_rule("applied_order"), ())

    def test_blank_timestamp_is_treated_as_absent(self) -> None:
        report = validate_migrations([applied(1, applied_at="   "), applied(2, applied_at="")])
        self.assertEqual(report.findings, ())
        self.assertIsNone(report.migrations[0].applied_at)
        self.assertIsNone(report.migrations[1].applied_at)

    def test_multiple_order_problems_are_reported_in_rule_order(self) -> None:
        # version 1 repeats (duplicate + non-increasing applied version) and
        # its timestamp goes backwards: all three belong to applied_order/duplicate.
        report = validate_migrations(
            [
                applied(1, "a", applied_at="2024-05-01T00:00:00Z"),
                applied(1, "b", applied_at="2024-01-01T00:00:00Z"),
            ]
        )
        self.assertEqual(
            pairs(report),
            [("duplicate_version", ERROR), ("applied_order", ERROR), ("applied_order", ERROR)],
        )
        self.assertEqual(report.by_rule("applied_order")[0].version, "1")
        self.assertLess(RULES.index("duplicate_version"), RULES.index("applied_order"))


class TestRollback(unittest.TestCase):
    def test_applied_without_rollback_is_an_error(self) -> None:
        report = validate_migrations([{"version": 1, "sql": "a", "applied": True, "checksum": digest(1, "a")}])
        finding = report.by_rule("rollback_missing")[0]
        self.assertEqual((finding.severity, finding.position, finding.version), (ERROR, 1, "1"))
        self.assertIn("applied migration has no rollback SQL", finding.message)
        self.assertFalse(report.valid)

    def test_unapplied_without_rollback_is_only_a_warning(self) -> None:
        report = validate_migrations([{"version": 1, "sql": "a"}])
        finding = report.by_rule("rollback_missing")[0]
        self.assertEqual((finding.severity, finding.position), (WARNING, 1))
        self.assertIn("unapplied migration", finding.message)
        self.assertTrue(report.valid)
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.warning_count, 1)
        self.assertEqual(report.warnings, (finding,))

    def test_empty_and_whitespace_rollbacks_count_as_missing(self) -> None:
        for rollback in ("", "   ", "\n\t", None):
            with self.subTest(rollback=rollback):
                report = validate_migrations([applied(1, rollback=rollback)])
                self.assertEqual(pairs(report), [("rollback_missing", ERROR)])

    def test_rollback_aliases_are_accepted(self) -> None:
        for key in ("rollback_sql", "down_sql", "rollback"):
            with self.subTest(key=key):
                record = {
                    "version": 1,
                    "sql": "a",
                    "applied": True,
                    "checksum": digest(1, "a"),
                    key: "DROP TABLE a;",
                }
                report = validate_migrations([record])
                self.assertEqual(report.findings, ())
                self.assertTrue(report.migrations[0].rollback_present)

    def test_rollback_sql_takes_precedence_over_aliases(self) -> None:
        record = {"version": 1, "sql": "a", "rollback_sql": "real", "down_sql": "", "rollback": "other"}
        self.assertEqual(validate_migrations([record]).migrations[0].rollback_sql, "real")

    def test_none_alias_falls_through_to_next_key(self) -> None:
        record = {"version": 1, "sql": "a", "rollback_sql": None, "down_sql": "down", "rollback": "other"}
        self.assertEqual(validate_migrations([record]).migrations[0].rollback_sql, "down")


class TestChecksumMismatch(unittest.TestCase):
    def test_applied_with_wrong_checksum_is_an_error(self) -> None:
        record = {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64}
        report = validate_migrations([record])
        finding = report.by_rule("checksum_mismatch")[0]
        self.assertEqual((finding.severity, finding.position), (ERROR, 1))
        self.assertIn("0" * 64, finding.message)
        self.assertIn(digest(1, "a"), finding.message)

    def test_applied_without_checksum_is_an_error(self) -> None:
        report = validate_migrations([{"version": 1, "sql": "a", "rollback_sql": "r", "applied": True}])
        finding = report.by_rule("checksum_mismatch")[0]
        self.assertEqual(finding.severity, ERROR)
        self.assertIn("no valid checksum", finding.message)
        self.assertIn(digest(1, "a"), finding.message)

    def test_non_hex_checksum_is_treated_as_missing(self) -> None:
        for value in ("not-hex", "zz", "0x" + "0" * 62, "", "   ", "-", "none"):
            with self.subTest(checksum=value):
                record = {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": value}
                report = validate_migrations([record])
                self.assertEqual(pairs(report), [("checksum_mismatch", ERROR)])
                self.assertIn("no valid checksum", report.by_rule("checksum_mismatch")[0].message)

    def test_hex_checksum_of_wrong_length_still_compares(self) -> None:
        record = {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "abc123"}
        report = validate_migrations([record])
        self.assertIn("does not match", report.by_rule("checksum_mismatch")[0].message)

    def test_checksum_depends_on_name_version_and_sql(self) -> None:
        cases = {
            "renamed": {"version": 1, "name": "renamed", "sql": "a", "checksum": digest(1, "a")},
            "renumbered": {"version": 2, "name": "migration_1", "sql": "a", "checksum": digest(1, "a")},
            "edited": {"version": 1, "sql": "a ", "checksum": digest(1, "a")},
        }
        for label, record in cases.items():
            with self.subTest(case=label):
                record.update(rollback_sql="r", applied=True)
                report = validate_migrations([record])
                self.assertEqual(report.by_rule("checksum_mismatch")[0].severity, ERROR)

    def test_pending_with_wrong_checksum_is_a_warning(self) -> None:
        record = pending(1, checksum="0" * 64)
        report = validate_migrations([record])
        finding = report.by_rule("checksum_mismatch")[0]
        self.assertEqual(finding.severity, WARNING)
        self.assertTrue(report.valid)
        self.assertIn("does not match", finding.message)

    def test_pending_with_correct_checksum_is_clean(self) -> None:
        report = validate_migrations([pending(1, checksum=digest(1, "SELECT 2;"))])
        self.assertEqual(report.findings, ())

    def test_previous_checksum_equal_to_current_is_a_warning(self) -> None:
        record = applied(1, "a", previous_checksum=digest(1, "a"))
        report = validate_migrations([record])
        finding = report.by_rule("checksum_mismatch")[0]
        self.assertEqual(finding.severity, WARNING)
        self.assertIn("previous_checksum equals the current checksum", finding.message)
        self.assertTrue(report.valid)

    def test_previous_checksum_must_look_like_hex(self) -> None:
        # a non-hex previous checksum is normalized to None and ignored
        report = validate_migrations([applied(1, "a", previous_checksum="not-hex")])
        self.assertEqual(report.findings, ())
        self.assertIsNone(report.migrations[0].previous_checksum)

    def test_previous_checksum_only_reported_on_canonical_record(self) -> None:
        good = applied(1, "a", previous_checksum=digest(1, "a"))
        duplicate = pending(1, sql="b", previous_checksum=digest(1, "b"))
        report = validate_migrations([good, duplicate])
        positions = [f.position for f in report.by_rule("checksum_mismatch")]
        self.assertEqual(positions, [1])
        self.assertEqual([f.rule for f in report.findings], ["checksum_mismatch", "duplicate_version"])

    def test_checksum_matches_property(self) -> None:
        good = validate_migrations([applied(1, "a")]).migrations[0]
        bad = validate_migrations([{"version": 1, "sql": "a"}]).migrations[0]
        self.assertTrue(good.checksum_matches)
        self.assertFalse(bad.checksum_matches)
        self.assertEqual(good.computed_checksum, digest(1, "a"))


class TestFindingsModel(unittest.TestCase):
    def test_rules_constant_lists_known_rules_once(self) -> None:
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertEqual(
            set(RULES),
            {
                "invalid_version",
                "duplicate_version",
                "contiguous_versions",
                "applied_order",
                "rollback_missing",
                "checksum_mismatch",
            },
        )

    def test_findings_are_sorted_by_position_then_rule_order_then_message(self) -> None:
        report = validate_migrations(
            [
                {"version": 1, "sql": "a", "applied": True, "checksum": "0" * 64},
                {"version": 2, "sql": "b", "rollback_sql": "r", "applied": True},
            ]
        )
        keys = [finding.sort_key() for finding in report.findings]
        self.assertEqual(keys, sorted(keys))
        # on position 1: rollback_missing precedes checksum_mismatch
        first_two = [(f.position, f.rule) for f in report.findings[:2]]
        self.assertEqual(first_two, [(1, "rollback_missing"), (1, "checksum_mismatch")])

    def test_finding_fields(self) -> None:
        finding = MigrationFinding(
            rule="checksum_mismatch", severity=ERROR, position=3, version="2", message="m"
        )
        self.assertTrue(finding.is_error)
        self.assertEqual(finding.record_index, 2)
        self.assertEqual(finding.sort_key(), (3, RULES.index("checksum_mismatch"), "m"))
        self.assertEqual(
            finding.to_dict(),
            {
                "rule": "checksum_mismatch",
                "severity": ERROR,
                "position": 3,
                "version": "2",
                "message": "m",
            },
        )
        self.assertFalse(
            MigrationFinding(rule="rollback_missing", severity=WARNING, position=1, version="1", message="m").is_error
        )

    def test_unknown_rule_sorts_last_on_the_same_position(self) -> None:
        finding = MigrationFinding(rule="other", severity=ERROR, position=1, version="1", message="m")
        self.assertEqual(finding.sort_key()[1], len(RULES))

    def test_error_and_warning_constants(self) -> None:
        self.assertEqual((ERROR, WARNING), ("error", "warning"))

    def test_report_by_rule_and_rules(self) -> None:
        report = validate_migrations(
            [{"version": 1, "sql": "a"}, {"version": 3, "sql": "c", "rollback_sql": "r"}]
        )
        # report order follows position, so the position-1 warning comes first
        self.assertEqual(report.rules(), ("rollback_missing", "contiguous_versions"))
        self.assertEqual(len(report.by_rule("contiguous_versions")), 1)
        self.assertEqual(len(report.by_rule("rollback_missing")), 1)
        self.assertEqual(report.by_rule("applied_order"), ())
        self.assertEqual(report.by_rule("no_such_rule"), ())

    def test_report_is_frozen(self) -> None:
        report = validate_migrations([applied(1)])
        with self.assertRaises(Exception):
            report.findings = ()  # type: ignore[misc]

    def test_migration_report_to_dict(self) -> None:
        report = validate_migrations([applied(1), {"version": 2, "sql": "b"}])
        data = report.to_dict()
        self.assertEqual(
            set(data),
            {"valid", "error_count", "warning_count", "migrations", "findings", "errors", "warnings"},
        )
        self.assertTrue(data["valid"])
        self.assertEqual(data["error_count"], 0)
        self.assertEqual(data["warning_count"], 1)
        self.assertEqual(data["errors"], [])
        self.assertEqual(len(data["warnings"]), 1)
        self.assertEqual([m["version"] for m in data["migrations"]], [1, 2])
        self.assertEqual(data["findings"][0]["position"], 2)
        json.dumps(data)  # JSON-serializable

    def test_migration_to_dict_has_canonical_keys_and_extras(self) -> None:
        record = applied(1, "x", custom="kept")
        migration = validate_migrations([record]).migrations[0]
        data = migration.to_dict()
        canonical = (
            "version",
            "name",
            "sql",
            "rollback_sql",
            "checksum",
            "previous_checksum",
            "applied",
            "applied_at",
            "status",
        )
        for key in canonical:
            self.assertIn(key, data)
        self.assertEqual(data["custom"], "kept")
        self.assertNotIn("custom", MIGRATION_KEYS)
        json.dumps(data)

    def test_migration_properties(self) -> None:
        migration = validate_migrations([applied(1, "x", rollback="DROP TABLE x;")]).migrations[0]
        self.assertTrue(migration.is_valid_version)
        self.assertTrue(migration.rollback_present)
        self.assertTrue(migration.applied)
        self.assertEqual(migration.name, "migration_1")
        self.assertEqual(migration.computed_checksum, digest(1, "x"))
        empty = Migration(version=1)
        self.assertFalse(empty.rollback_present)
        self.assertFalse(empty.applied)
        self.assertFalse(Migration(version=True).is_valid_version)
        self.assertFalse(Migration(version=0).is_valid_version)


class TestRenderMigrationReport(unittest.TestCase):
    def test_clean_report_layout(self) -> None:
        text = render_migration_report(validate_migrations([applied(1), applied(2)]))
        self.assertEqual(
            text,
            "migration validation report\n"
            "status: PASS\n"
            "migrations: 2 (2 applied)\n"
            "errors: 0\n"
            "warnings: 0\n"
            "findings: none\n",
        )
        self.assertTrue(text.endswith("\n"))

    def test_empty_report(self) -> None:
        text = render_migration_report(validate_migrations([]))
        self.assertIn("status: PASS", text)
        self.assertIn("migrations: 0 (0 applied)", text)
        self.assertIn("findings: none", text)

    def test_warnings_keep_pass_status(self) -> None:
        text = render_migration_report(validate_migrations([bare_pending(1)]))
        self.assertIn("status: PASS", text)
        self.assertIn("errors: 0", text)
        self.assertIn("warnings: 1", text)
        self.assertIn("  [warning] rollback_missing at migration 1 (v1): unapplied migration has no rollback SQL", text)

    def test_failing_report_lists_findings_in_order(self) -> None:
        report = validate_migrations(
            [
                {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64},
                {"version": 3, "sql": "b"},
            ]
        )
        text = render_migration_report(report)
        self.assertIn("status: FAIL", text)
        self.assertIn(f"errors: {report.error_count}", text)
        self.assertIn(f"warnings: {report.warning_count}", text)
        self.assertIn("findings:\n", text)
        lines = text.splitlines()
        finding_lines = [line for line in lines if line.startswith("  [")]
        self.assertEqual(len(finding_lines), len(report.findings))
        for line, finding in zip(finding_lines, report.findings):
            self.assertEqual(
                line,
                f"  [{finding.severity}] {finding.rule} at migration {finding.position} "
                f"(v{finding.version}): {finding.message}",
            )
        self.assertTrue(text.endswith("\n"))

    def test_render_is_str_and_method_equivalent(self) -> None:
        report = validate_migrations([bare_pending(1)])
        expected = render_migration_report(report)
        self.assertEqual(str(report), expected)
        self.assertEqual(report.render_text(), expected)
        validator = MigrationValidator()
        self.assertEqual(validator.render_report([bare_pending(1)]), expected)
        self.assertEqual(validator.validate_report([bare_pending(1)]), expected)

    def test_render_rejects_non_report(self) -> None:
        with self.assertRaises(TypeError):
            render_migration_report(validate_migrations([applied(1)]).to_dict())  # type: ignore[arg-type]

    def test_render_is_deterministic(self) -> None:
        migrations = [
            {"version": 3, "sql": "c"},
            {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64},
        ]
        first = render_migration_report(validate_migrations(migrations))
        for _ in range(3):
            self.assertEqual(render_migration_report(validate_migrations(migrations)), first)

    def test_render_contains_no_volatile_values(self) -> None:
        text = render_migration_report(validate_migrations([applied(1), applied(3)]))
        self.assertNotIn("2024", text)
        self.assertNotIn(str(id(text)), text)
        for line in text.splitlines():
            self.assertEqual(line, line.rstrip())


class TestMigrationValidatorClass(unittest.TestCase):
    def test_exports_expected_names(self) -> None:
        import repo_ready.migration_validator as module

        self.assertTrue(hasattr(module, "MigrationValidator"))
        self.assertTrue(hasattr(module, "validate_migrations"))
        self.assertIn("MigrationValidator", module.__all__)
        self.assertIn("validate_migrations", module.__all__)
        for name in module.__all__:
            self.assertTrue(hasattr(module, name), name)

    def test_validate_matches_function(self) -> None:
        migrations = [applied(1), pending(3)]
        self.assertEqual(MigrationValidator().validate(migrations), validate_migrations(migrations))

    def test_validator_is_reusable_and_stateless(self) -> None:
        validator = MigrationValidator()
        first = validator.validate([applied(1)])
        second = validator.validate([bare_pending(1)])
        third = validator.validate([applied(1)])
        self.assertTrue(first.valid)
        self.assertTrue(second.valid)
        self.assertEqual(first, third)
        self.assertEqual(second.warning_count, 1)

    def test_is_valid(self) -> None:
        validator = MigrationValidator()
        self.assertTrue(validator.is_valid([applied(1)]))
        self.assertTrue(validator.is_valid([bare_pending(1)]))  # warnings only
        self.assertFalse(validator.is_valid([{"version": 1, "sql": "a", "applied": True}]))

    def test_checksum_method(self) -> None:
        validator = MigrationValidator()
        record = {"version": 2, "name": "two", "sql": "x"}
        self.assertEqual(validator.checksum(record), expected_checksum(2, "two", "x"))
        self.assertEqual(validator.checksum(Migration(version=2, name="two", sql="x")), validator.checksum(record))

    def test_checksum_method_rejects_invalid_version(self) -> None:
        with self.assertRaises(ValueError):
            MigrationValidator().checksum({"version": "x", "sql": "a"})
        with self.assertRaises(TypeError):
            MigrationValidator().checksum(42)  # type: ignore[arg-type]

    def test_validator_render_report_matches_function(self) -> None:
        migrations = [applied(1), pending(1)]
        self.assertEqual(
            MigrationValidator().render_report(migrations),
            render_migration_report(validate_migrations(migrations)),
        )


class TestMalformedInput(unittest.TestCase):
    def test_non_mapping_record_raises_type_error(self) -> None:
        for value in (42, None, ["version"], b"SELECT 1;", object()):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    validate_migrations([value])

    def test_mapping_or_string_as_the_whole_input_raises(self) -> None:
        with self.assertRaises(TypeError):
            validate_migrations({"version": 1})  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_migrations("SELECT 1;")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            validate_migrations(b"SELECT 1;")  # type: ignore[arg-type]

    def test_wrong_field_types_raise_type_error(self) -> None:
        cases = [
            {"version": 1, "sql": 123},
            {"version": 1, "sql": "a", "rollback_sql": 1},
            {"version": 1, "sql": "a", "applied": "yes"},
            {"version": 1, "sql": "a", "applied": 1},
            {"version": 1, "sql": "a", "status": 1},
            {"version": 1, "sql": "a", "name": 5},
            {"version": 1, "sql": "a", "checksum": 5},
            {"version": 1, "sql": "a", "previous_checksum": 5},
            {"version": 1, "sql": "a", "applied_at": 20240101},
        ]
        for record in cases:
            with self.subTest(record=record):
                with self.assertRaises(TypeError):
                    validate_migrations([record])

    def test_unknown_status_raises_value_error(self) -> None:
        for status in ("bogus", "running", "APPLIED!"):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    validate_migrations([{"version": 1, "sql": "a", "status": status}])

    def test_status_is_case_and_space_insensitive(self) -> None:
        for status in (" Applied ", "APPLIED", "Pending", "FAILED", "Rolled_Back"):
            with self.subTest(status=status):
                record = {"version": 1, "sql": "a", "rollback_sql": "r", "status": status}
                if status.strip().lower() == "applied":
                    record["checksum"] = digest(1, "a")
                self.assertTrue(validate_migrations([record]).valid)

    def test_error_mentions_position(self) -> None:
        with self.assertRaises(TypeError) as caught:
            validate_migrations([applied(1), 99])
        self.assertIn("position 2", str(caught.exception))

    def test_generators_are_consumed_on_place(self) -> None:
        records = (item for item in [applied(1), pending(2)])
        report = validate_migrations(records)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.versions, (1, 2))

    def test_tuple_and_mixed_types_accepted(self) -> None:
        combined = (applied(1), Migration(version=2, sql="x", rollback_sql="r"))
        report = validate_migrations(combined)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.versions, (1, 2))

    def test_input_records_are_not_mutated(self) -> None:
        record = applied(1, "a")
        snapshot = dict(record)
        validate_migrations([record])
        self.assertEqual(record, snapshot)
        self.assertEqual(list(record), list(snapshot))

    def test_zero_and_false_versions_are_invalid(self) -> None:
        for version in (0, False):
            with self.subTest(version=version):
                record = {"version": version, "sql": "a", "rollback_sql": "r"}
                self.assertEqual(pairs(validate_migrations([record])), [("invalid_version", ERROR)])

    def test_other_keys_are_ignored(self) -> None:
        record = applied(1, "a", description="ignored", executed_by=None, meta={"x": [1, 2]})
        report = validate_migrations([record])
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())


class TestSuggestMigrations(unittest.TestCase):
    def test_clean_sequence_is_returned_with_canonical_checksums(self) -> None:
        suggestions = suggest_migrations([applied(1, "a"), pending(2, "b")])
        self.assertEqual([item["version"] for item in suggestions], [1, 2])
        self.assertEqual(suggestions[0]["checksum"], digest(1, "a"))
        self.assertEqual(suggestions[1]["rollback_sql"], "SELECT 2;")
        self.assertTrue(validate_migrations(suggestions).valid)
        self.assertEqual(validate_migrations(suggestions).findings, ())

    def test_drops_invalid_versions_and_collapses_duplicates_to_last(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": "x", "sql": "bad", "rollback_sql": "r"},
                {"version": 2, "name": "two", "sql": "old", "rollback_sql": "r", "applied": False},
                {"version": 2, "name": "two", "sql": "new", "rollback_sql": "r", "applied": False},
                {"version": 0, "sql": "zero", "rollback_sql": "r"},
            ]
        )
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["sql"], "new")
        self.assertEqual(suggestions[0]["version"], 1)
        self.assertTrue(validate_migrations(suggestions).valid)

    def test_sorts_applied_first_then_by_version(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": 1, "sql": "p1", "rollback_sql": "r", "applied": False},
                {"version": 3, "sql": "a3", "rollback_sql": "r", "applied": True},
                {"version": 2, "sql": "a2", "rollback_sql": "r", "applied": True},
            ]
        )
        # applied records are listed first, each group in version order, then
        # numbered 1..N in that order
        self.assertEqual(
            [(s["version"], s["name"], s["applied"]) for s in suggestions],
            [
                (1, "migration_2", True),
                (2, "migration_3", True),
                (3, "migration_1", False),
            ],
        )
        report = validate_migrations(suggestions)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())

    def test_pending_versions_keep_their_relative_order_after_sorting(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": 3, "sql": "c", "rollback_sql": "r", "applied": True},
                {"version": 2, "sql": "b", "rollback_sql": "r", "applied": False},
                {"version": 1, "sql": "a", "rollback_sql": "r", "applied": False},
            ]
        )
        self.assertEqual([s["sql"] for s in suggestions], ["c", "a", "b"])
        self.assertEqual([s["version"] for s in suggestions], [1, 2, 3])
        self.assertEqual([s["applied"] for s in suggestions], [True, False, False])
        self.assertTrue(validate_migrations(suggestions).valid)

    def test_sorts_and_renumbers_a_gapped_out_of_order_sequence(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True},
                {"version": 2, "sql": "b", "rollback_sql": "r", "applied": False},
                {"version": 4, "sql": "d", "rollback_sql": "r", "applied": True},
            ]
        )
        # applied records 1 and 4 come first (in version order), then the
        # pending version 2, and the sorted sequence is numbered 1..3
        self.assertEqual([s["sql"] for s in suggestions], ["a", "d", "b"])
        self.assertEqual([(s["version"], s["applied"]) for s in suggestions], [(1, True), (2, True), (3, False)])
        self.assertTrue(validate_migrations(suggestions).valid)
        self.assertEqual(validate_migrations(suggestions).findings, ())

    def test_renumbers_gaps_from_one(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": 5, "name": "five", "sql": "e", "rollback_sql": "r", "applied": True},
                {"version": 8, "name": "eight", "sql": "h", "rollback_sql": "r", "applied": True},
            ]
        )
        self.assertEqual([s["version"] for s in suggestions], [1, 2])
        self.assertEqual([s["name"] for s in suggestions], ["five", "eight"])
        self.assertEqual(suggestions[0]["checksum"], expected_checksum(1, "five", "e"))
        self.assertTrue(validate_migrations(suggestions).valid)

    def test_keeps_existing_numbering_when_already_contiguous_from_one(self) -> None:
        suggestions = suggest_migrations(
            [
                {"version": 1, "name": "one", "sql": "a", "rollback_sql": "r"},
                {"version": 2, "name": "two", "sql": "b", "rollback_sql": "r"},
            ]
        )
        self.assertEqual([s["version"] for s in suggestions], [1, 2])

    def test_fills_missing_rollback_with_default(self) -> None:
        suggestions = suggest_migrations([{"version": 1, "sql": "a", "applied": False}])
        self.assertEqual(suggestions[0]["rollback_sql"], DEFAULT_ROLLBACK)
        self.assertEqual(DEFAULT_ROLLBACK, "SELECT 1;")
        report = validate_migrations(suggestions)
        self.assertEqual(report.findings, ())

    def test_recomputes_wrong_checksum_and_keeps_it_as_previous(self) -> None:
        wrong = "0" * 64
        suggestions = suggest_migrations(
            [
                {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": wrong},
            ]
        )
        self.assertEqual(suggestions[0]["checksum"], digest(1, "a"))
        self.assertEqual(suggestions[0]["previous_checksum"], wrong)
        report = validate_migrations(suggestions)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())

    def test_correct_checksum_is_kept_without_previous(self) -> None:
        suggestions = suggest_migrations([applied(1, "a")])
        self.assertEqual(suggestions[0]["checksum"], digest(1, "a"))
        self.assertIsNone(suggestions[0]["previous_checksum"])

    def test_existing_previous_checksum_survives_when_still_different(self) -> None:
        old = checksum_sql("before edit")
        suggestions = suggest_migrations([applied(1, "a", previous_checksum=old)])
        self.assertEqual(suggestions[0]["previous_checksum"], old)

    def test_extra_keys_are_carried_over(self) -> None:
        suggestions = suggest_migrations([applied(1, "a", author="dev")])
        self.assertEqual(suggestions[0]["author"], "dev")

    def test_suggestions_are_json_serializable_and_independent_copies(self) -> None:
        record = applied(1, "a")
        suggestions = suggest_migrations([record])
        json.dumps(suggestions)
        suggestions[0]["sql"] = "mutated"
        self.assertEqual(record["sql"], "a")

    def test_empty_and_none_suggest_nothing(self) -> None:
        self.assertEqual(suggest_migrations([]), [])
        self.assertEqual(suggest_migrations(None), [])

    def test_suggest_fixes_combined_problems(self) -> None:
        broken = [
            {"version": 4, "name": "four", "sql": "d", "rollback_sql": "r", "applied": False, "checksum": "bad"},
            {"version": 2, "name": "two", "sql": "b", "applied": True},
            {"version": 4, "name": "four", "sql": "d2", "rollback_sql": "r", "applied": True, "checksum": "0" * 64},
            {"version": "nope", "sql": "?", "rollback_sql": "r"},
            {"version": 6, "name": "six", "sql": "f", "rollback_sql": "r", "applied": True},
        ]
        fixed = suggest_migrations(broken)
        report = validate_migrations(fixed)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())
        self.assertEqual([item["version"] for item in fixed], [1, 2, 3])
        self.assertEqual([item["name"] for item in fixed], ["two", "four", "six"])
        self.assertEqual([item["applied"] for item in fixed], [True, True, True])

    def test_suggestions_preserve_timestamps(self) -> None:
        stamp = "2024-05-01T12:00:00Z"
        suggestions = suggest_migrations([applied(1, applied_at=stamp)])
        self.assertEqual(suggestions[0]["applied_at"], stamp)

    def test_suggest_rejects_malformed_records(self) -> None:
        with self.assertRaises(TypeError):
            suggest_migrations([123])
        with self.assertRaises(ValueError):
            suggest_migrations([{"version": 1, "sql": "a", "status": "bogus"}])


class TestCombinedScenarios(unittest.TestCase):
    def test_every_rule_can_fire_together(self) -> None:
        broken = [
            {"version": 1, "sql": "a", "rollback_sql": "r", "applied": True, "checksum": "0" * 64},
            {"version": 1, "sql": "b", "rollback_sql": "", "applied": False},
            {"version": 4, "sql": "c", "rollback_sql": "r", "applied": True, "checksum": digest(4, "c")},
            {"version": 5, "sql": "d", "rollback_sql": "r", "applied": True,
             "applied_at": "2024-01-01T00:00:00Z", "checksum": digest(5, "d")},
            {"version": 6, "sql": "e", "rollback_sql": "r", "applied": True,
             "applied_at": "2023-01-01T00:00:00Z", "checksum": digest(6, "e")},
            {"version": "x", "sql": "f", "rollback_sql": "r"},
        ]
        report = validate_migrations(broken)
        self.assertFalse(report.valid)
        self.assertEqual(
            set(report.rules()),
            {
                "invalid_version",
                "duplicate_version",
                "contiguous_versions",
                "applied_order",
                "rollback_missing",
                "checksum_mismatch",
            },
        )
        self.assertEqual(report.error_count, len(report.errors))
        self.assertEqual(report.warning_count, len(report.warnings))
        self.assertEqual(report.error_count + report.warning_count, len(report.findings))
        expected = validate_migrations(broken)
        self.assertEqual(report, expected)

    def test_realistic_mixed_history_is_valid(self) -> None:
        migrations = [
            applied(1, "CREATE TABLE users (id bigint PRIMARY KEY);", "DROP TABLE users;",
                    applied_at="2024-01-01T09:00:00Z"),
            applied(2, "ALTER TABLE users ADD COLUMN email text;", "ALTER TABLE users DROP COLUMN email;",
                    applied_at="2024-02-01T09:00:00Z", previous_checksum=checksum_sql("draft")),
            {"version": 3, "name": "add_orders", "sql": "CREATE TABLE orders (id bigint);",
             "rollback_sql": "DROP TABLE orders;", "status": "pending"},
            {"version": 4, "name": "seed", "sql": "INSERT INTO orders VALUES (1);",
             "rollback_sql": "DELETE FROM orders WHERE id = 1;", "applied": False,
             "checksum": digest(4, "INSERT INTO orders VALUES (1);", "seed")},
        ]
        report = validate_migrations(migrations)
        self.assertTrue(report.valid, report.findings)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.applied_count, 2)
        self.assertIn("migrations: 4 (2 applied)", render_migration_report(report))

    def test_order_permutations_are_distinct_outcomes(self) -> None:
        good_order = [applied(1, "a", applied_at="2024-01-01"), applied(2, "b", applied_at="2024-02-01")]
        swapped = list(reversed(good_order))
        self.assertTrue(validate_migrations(good_order).valid)
        self.assertFalse(validate_migrations(swapped).valid)
        self.assertIn("applied_order", validate_migrations(swapped).rules())

    def test_report_equality_compares_content(self) -> None:
        first = validate_migrations([applied(1, "a"), pending(2, "b")])
        second = validate_migrations([applied(1, "a"), pending(2, "b")])
        third = validate_migrations([applied(1, "a")])
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)


if __name__ == "__main__":
    unittest.main()
