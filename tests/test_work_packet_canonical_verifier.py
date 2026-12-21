import copy
import hashlib
import json
import unittest

from repo_ready.work_packet_canonical_verifier import (
    DIGEST_FIELD,
    REQUIRED_FIELDS,
    PacketFinding,
    PacketReport,
    canonical_packet_bytes,
    compute_packet_digest,
    verify_work_packet,
)

SOURCE = b"def check() -> bool:\n    return True\n"
TESTS = b"def test_check() -> None:\n    assert True\n"
CONTENTS = {"src/checker.py": SOURCE, "tests/test_checker.py": TESTS}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _packet(**overrides: object) -> dict:
    """Return a valid Graded work packet, re-signed after ``overrides``."""
    packet: dict = {
        "job_id": "job_0001",
        "policy_version": "graded-v0-shadow",
        "result": "Add a public repo changelog checker for the private repo. The Ormas team",
        "criteria": [
            {"id": "C1", "must": True, "statement": "Checker is implemented."},
            {"id": "scope", "must": True, "statement": "Changes stay in allowed paths."},
        ],
        "allowed_paths": ["src/checker.py", "tests/test_checker.py"],
        "expected_paths": ["src/checker.py", "tests/test_checker.py"],
        "immutable_paths": ["pyproject.toml"],
        "regression_commands": ["pytest -q"],
        "file_digests": {path: _sha(data) for path, data in CONTENTS.items()},
    }
    packet.update(overrides)
    packet[DIGEST_FIELD] = compute_packet_digest(packet)
    return packet


class TestCanonicalDigest(unittest.TestCase):
    def test_canonical_bytes_sort_keys_and_drop_digest_field(self) -> None:
        data = canonical_packet_bytes({"b": 1, "a": [1, "é"], DIGEST_FIELD: "x"})
        self.assertEqual(data, '{"a":[1,"é"],"b":1}'.encode("utf-8"))

    def test_digest_ignores_key_order_and_digest_field(self) -> None:
        packet = _packet()
        reordered = dict(reversed(list(packet.items())))
        reordered[DIGEST_FIELD] = "0" * 64
        self.assertEqual(compute_packet_digest(reordered), packet[DIGEST_FIELD])

    def test_digest_matches_manual_sha256(self) -> None:
        packet = {"job_id": "job_0001"}
        expected = _sha(json.dumps(packet, separators=(",", ":")).encode())
        self.assertEqual(compute_packet_digest(packet), expected)

    def test_rejects_non_mapping_and_unencodable_values(self) -> None:
        with self.assertRaises(TypeError):
            canonical_packet_bytes(["job_id"])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            canonical_packet_bytes({"value": object()})
        with self.assertRaises(ValueError):
            canonical_packet_bytes({"value": float("nan")})


class TestValidPacket(unittest.TestCase):
    def test_valid_packet_passes(self) -> None:
        report = verify_work_packet(_packet())
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())

    def test_valid_packet_passes_with_matching_contents(self) -> None:
        self.assertTrue(verify_work_packet(_packet(), CONTENTS).ok)

    def test_empty_file_digests_are_allowed(self) -> None:
        self.assertTrue(verify_work_packet(_packet(file_digests={}), {}).ok)

    def test_verification_does_not_mutate_input(self) -> None:
        packet = _packet()
        snapshot = copy.deepcopy(packet)
        verify_work_packet(packet, CONTENTS)
        self.assertEqual(packet, snapshot)

    def test_report_is_deterministic_and_json_ready(self) -> None:
        packet = _packet(allowed_paths=["b.py", "a.py", "/abs"], expected_paths=["c.py"])
        first = verify_work_packet(packet).to_dict()
        second = verify_work_packet(copy.deepcopy(packet)).to_dict()
        self.assertEqual(first, second)
        self.assertFalse(first["ok"])
        json.dumps(first)


class TestRequiredFields(unittest.TestCase):
    def test_each_missing_field_is_reported(self) -> None:
        for field in REQUIRED_FIELDS:
            with self.subTest(field=field):
                packet = _packet()
                del packet[field]
                if field != DIGEST_FIELD:
                    packet[DIGEST_FIELD] = compute_packet_digest(packet)
                report = verify_work_packet(packet)
                expected = PacketFinding(
                    "missing_field", field, f"required field '{field}' is missing"
                )
                self.assertIn(expected, report.findings)

    def test_empty_packet_reports_every_missing_field(self) -> None:
        report = verify_work_packet({})
        self.assertEqual(
            [finding.field for finding in report.findings if finding.code == "missing_field"],
            list(REQUIRED_FIELDS),
        )
        self.assertNotIn("scope_criterion_missing", report.codes())

    def test_wrongly_typed_fields_are_reported(self) -> None:
        cases = {
            "job_id": "   ",
            "policy_version": 3,
            "result": None,
            "criteria": {"id": "scope"},
            "allowed_paths": "src/checker.py",
            "expected_paths": ["src/checker.py", 7],
            "immutable_paths": None,
            "regression_commands": [None],
            "file_digests": ["src/checker.py"],
        }
        for field, value in cases.items():
            with self.subTest(field=field):
                report = verify_work_packet(_packet(**{field: value}))
                self.assertIn(("invalid_type", field),
                              [(f.code, f.field) for f in report.findings])

    def test_blank_packet_digest_is_invalid_type(self) -> None:
        packet = _packet()
        packet[DIGEST_FIELD] = ""
        self.assertEqual(verify_work_packet(packet).codes(), ["invalid_type"])


class TestCriteria(unittest.TestCase):
    def test_missing_scope_criterion(self) -> None:
        criteria = [{"id": "C1", "must": True, "statement": "Checker is implemented."}]
        report = verify_work_packet(_packet(criteria=criteria))
        self.assertEqual(report.codes(), ["scope_criterion_missing"])

    def test_empty_criteria_list_misses_scope(self) -> None:
        self.assertEqual(verify_work_packet(_packet(criteria=[])).codes(),
                         ["scope_criterion_missing"])

    def test_scope_criterion_must_be_required(self) -> None:
        criteria = [{"id": "scope", "must": False, "statement": "Changes stay in scope."}]
        report = verify_work_packet(_packet(criteria=criteria))
        self.assertEqual(report.codes(), ["scope_criterion_not_must"])

    def test_scope_id_is_case_sensitive(self) -> None:
        criteria = [{"id": "Scope", "must": True, "statement": "Changes stay in scope."}]
        self.assertEqual(verify_work_packet(_packet(criteria=criteria)).codes(),
                         ["scope_criterion_missing"])

    def test_malformed_criteria(self) -> None:
        bad_entries = [
            "scope",
            {"id": "", "must": True, "statement": "x"},
            {"id": "C2", "must": "yes", "statement": "x"},
            {"id": "C3", "must": 1, "statement": "x"},
            {"id": "C4", "must": True, "statement": "  "},
            {"must": True, "statement": "x"},
        ]
        for entry in bad_entries:
            with self.subTest(entry=entry):
                criteria = [entry, {"id": "scope", "must": True, "statement": "In scope."}]
                report = verify_work_packet(_packet(criteria=criteria))
                self.assertEqual(report.codes(), ["invalid_criterion"])
                self.assertEqual(report.findings[0].field, "criteria[0]")

    def test_malformed_scope_counts_as_missing(self) -> None:
        criteria = [{"id": "scope", "must": True}]
        self.assertEqual(verify_work_packet(_packet(criteria=criteria)).codes(),
                         ["invalid_criterion", "scope_criterion_missing"])

    def test_duplicate_criterion_id(self) -> None:
        criteria = [
            {"id": "scope", "must": True, "statement": "In scope."},
            {"id": "scope", "must": False, "statement": "Duplicate."},
        ]
        report = verify_work_packet(_packet(criteria=criteria))
        self.assertEqual(report.codes(), ["duplicate_criterion_id"])
        self.assertEqual(report.findings[0].field, "criteria[1]")


class TestAllowedPathsParity(unittest.TestCase):
    def test_order_does_not_matter(self) -> None:
        packet = _packet(expected_paths=["tests/test_checker.py", "src/checker.py"])
        self.assertTrue(verify_work_packet(packet).ok)

    def test_mismatch_reports_both_directions_sorted(self) -> None:
        packet = _packet(
            allowed_paths=["src/checker.py", "tests/test_checker.py", "z.py", "docs/a.md"],
            expected_paths=["src/checker.py", "tests/test_checker.py", "b.py"],
        )
        report = verify_work_packet(packet)
        self.assertEqual([f.message for f in report.findings], [
            "expected path 'b.py' is missing from allowed_paths",
            "allowed path 'docs/a.md' is missing from expected_paths",
            "allowed path 'z.py' is missing from expected_paths",
        ])
        self.assertEqual(set(report.codes()), {"allowed_paths_mismatch"})

    def test_duplicate_paths(self) -> None:
        paths = ["src/checker.py", "tests/test_checker.py", "src/checker.py"]
        report = verify_work_packet(_packet(allowed_paths=paths, expected_paths=paths))
        self.assertEqual(report.codes(), ["duplicate_path", "duplicate_path"])
        self.assertEqual([f.field for f in report.findings], ["allowed_paths", "expected_paths"])

    def test_invalid_paths(self) -> None:
        for bad in ("", " ", " src/a.py", "/etc/passwd", "src\\a.py", "../a.py",
                    "src/./a.py", "src//a.py", "src/"):
            with self.subTest(bad=bad):
                packet = _packet(immutable_paths=["pyproject.toml", bad])
                report = verify_work_packet(packet)
                self.assertEqual(report.codes(), ["invalid_path"])
                self.assertEqual(report.findings[0].field, "immutable_paths")

    def test_immutable_path_must_not_be_allowed(self) -> None:
        paths = ["pyproject.toml", "src/checker.py", "tests/test_checker.py"]
        report = verify_work_packet(_packet(allowed_paths=paths, expected_paths=paths))
        self.assertEqual(report.codes(), ["immutable_path_allowed"])
        self.assertIn("pyproject.toml", report.findings[0].message)

    def test_parity_skipped_when_a_list_is_malformed(self) -> None:
        report = verify_work_packet(_packet(expected_paths="src/checker.py"))
        self.assertEqual(report.codes(), ["invalid_type"])


class TestFileDigests(unittest.TestCase):
    def test_digest_mismatch(self) -> None:
        contents = dict(CONTENTS, **{"src/checker.py": SOURCE + b"# changed\n"})
        report = verify_work_packet(_packet(), contents)
        self.assertEqual(report.codes(), ["digest_mismatch"])
        self.assertEqual(report.findings[0].field, "file_digests['src/checker.py']")

    def test_bytearray_contents_are_accepted(self) -> None:
        contents = {path: bytearray(data) for path, data in CONTENTS.items()}
        self.assertTrue(verify_work_packet(_packet(), contents).ok)

    def test_missing_contents(self) -> None:
        report = verify_work_packet(_packet(), {"src/checker.py": SOURCE})
        self.assertEqual(report.codes(), ["content_missing"])

    def test_contents_not_checked_when_omitted(self) -> None:
        digests = {"src/checker.py": "0" * 64}
        self.assertTrue(verify_work_packet(_packet(file_digests=digests)).ok)

    def test_invalid_digest_values(self) -> None:
        for bad in ("A" * 64, "0" * 63, "0" * 65, "g" * 64, "", 42, None):
            with self.subTest(bad=bad):
                packet = _packet(file_digests={"src/checker.py": bad})
                report = verify_work_packet(packet, CONTENTS)
                self.assertEqual(report.codes(), ["invalid_digest"])

    def test_digest_path_must_be_allowed(self) -> None:
        digests = {"docs/notes.md": _sha(b"notes")}
        report = verify_work_packet(_packet(file_digests=digests), {"docs/notes.md": b"notes"})
        self.assertEqual(report.codes(), ["digest_path_not_allowed"])

    def test_invalid_digest_path(self) -> None:
        for bad in ("/abs.py", "../x.py", 5):
            with self.subTest(bad=bad):
                report = verify_work_packet(_packet(file_digests={bad: _sha(b"")}))
                self.assertEqual(report.codes(), ["invalid_path"])
                self.assertEqual(report.findings[0].field, "file_digests")

    def test_findings_follow_sorted_path_order(self) -> None:
        report = verify_work_packet(_packet(), {
            "src/checker.py": b"other",
            "tests/test_checker.py": b"other",
        })
        self.assertEqual([f.field for f in report.findings], [
            "file_digests['src/checker.py']",
            "file_digests['tests/test_checker.py']",
        ])


class TestPacketDigest(unittest.TestCase):
    def test_tampered_packet_is_detected(self) -> None:
        packet = _packet()
        packet["result"] = "Something else."
        self.assertEqual(verify_work_packet(packet).codes(), ["packet_digest_mismatch"])

    def test_extra_field_changes_digest(self) -> None:
        packet = _packet()
        packet["notes"] = "added later"
        self.assertEqual(verify_work_packet(packet).codes(), ["packet_digest_mismatch"])

    def test_malformed_packet_digest(self) -> None:
        packet = _packet()
        packet[DIGEST_FIELD] = packet[DIGEST_FIELD].upper()
        report = verify_work_packet(packet)
        self.assertEqual(report.codes(), ["invalid_digest"])
        self.assertEqual(report.findings[0].field, DIGEST_FIELD)

    def test_unencodable_packet_is_not_canonical(self) -> None:
        packet = _packet()
        packet["notes"] = {1.5, 2.5}
        self.assertEqual(verify_work_packet(packet).codes(), ["not_canonical"])

    def test_nan_packet_is_not_canonical(self) -> None:
        packet = _packet()
        packet["weight"] = float("inf")
        self.assertEqual(verify_work_packet(packet).codes(), ["not_canonical"])


class TestInvalidArguments(unittest.TestCase):
    def test_packet_must_be_mapping(self) -> None:
        for bad in (None, "packet", ["job_id"], 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                verify_work_packet(bad)  # type: ignore[arg-type]

    def test_file_contents_must_map_strings_to_bytes(self) -> None:
        for bad in ([("src/checker.py", SOURCE)], {"src/checker.py": "text"}, {1: SOURCE}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                verify_work_packet(_packet(), bad)  # type: ignore[arg-type]


class TestReport(unittest.TestCase):
    def test_report_helpers(self) -> None:
        finding = PacketFinding("missing_field", "job_id", "required field 'job_id' is missing")
        report = PacketReport(findings=(finding,))
        self.assertFalse(report.ok)
        self.assertEqual(report.codes(), ["missing_field"])
        self.assertEqual(report.to_dict(), {
            "ok": False,
            "findings": [{
                "code": "missing_field",
                "field": "job_id",
                "message": "required field 'job_id' is missing",
            }],
        })
        self.assertTrue(PacketReport(findings=()).ok)


if __name__ == "__main__":
    unittest.main()
