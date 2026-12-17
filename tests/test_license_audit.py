import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from repo_ready.license_audit import (
    LicenseSummary,
    audit_repository_license,
    detect_spdx_from_text,
    normalize_spdx,
)

MIT_TEXT = "MIT License\n\nPermission is hereby granted, free of charge, to any person\n"
APACHE_TEXT = "                                 Apache License\n                           Version 2.0, January 2004\n"
BSD_TEXT = (
    "Redistribution and use in source and binary forms, with or without\n"
    "modification, are permitted provided that the following conditions are met.\n"
    "3. Neither the name of the copyright holder nor the names of its contributors\n"
)
GPL_TEXT = "                    GNU GENERAL PUBLIC LICENSE\n                       Version 3, 29 June 2007\n"


class AuditTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "repo"
        self.root.mkdir()

    def write(self, rel: str, text: str) -> None:
        (self.root / rel).write_text(text, encoding="utf-8")


class TestDetection(unittest.TestCase):
    def test_detects_each_supported_license(self) -> None:
        self.assertEqual(detect_spdx_from_text(MIT_TEXT), "MIT")
        self.assertEqual(detect_spdx_from_text(APACHE_TEXT), "Apache-2.0")
        self.assertEqual(detect_spdx_from_text(BSD_TEXT), "BSD-3-Clause")
        self.assertEqual(detect_spdx_from_text(GPL_TEXT), "GPL-3.0")

    def test_unknown_and_empty_text(self) -> None:
        self.assertIsNone(detect_spdx_from_text(""))
        self.assertIsNone(detect_spdx_from_text("all rights reserved"))

    def test_bsd_without_neither_clause_is_not_bsd(self) -> None:
        self.assertIsNone(
            detect_spdx_from_text("Redistribution and use in source and binary forms")
        )

    def test_normalize(self) -> None:
        self.assertEqual(normalize_spdx(" mit "), "MIT")
        self.assertEqual(normalize_spdx("apache-2.0"), "Apache-2.0")
        self.assertEqual(normalize_spdx("GPL-3.0"), "GPL-3.0")
        self.assertIsNone(normalize_spdx("WTFPL"))
        self.assertIsNone(normalize_spdx(""))


class TestAudit(AuditTestCase):
    def test_empty_repo_reports_missing(self) -> None:
        summary = audit_repository_license(self.root)
        self.assertIsInstance(summary, LicenseSummary)
        self.assertFalse(summary.ok)
        self.assertEqual(summary.license_files, ())
        self.assertEqual(summary.findings, ("missing license: no LICENSE file or license metadata",))

    def test_consistent_mit_license_and_pyproject(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("pyproject.toml", '[project]\nname = "x"\nlicense = "MIT"\n')
        summary = audit_repository_license(self.root)
        self.assertTrue(summary.ok)
        self.assertEqual(summary.file_ids, ("MIT",))
        self.assertEqual(summary.pyproject_id, "MIT")
        self.assertIsNone(summary.package_json_id)
        self.assertEqual(summary.license_files[0].relpath, "LICENSE")

    def test_pyproject_table_form_license(self) -> None:
        self.write("pyproject.toml", '[project]\nlicense = {text = "Apache-2.0"}\n')
        self.write("LICENSE.txt", APACHE_TEXT)
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.pyproject_id, "Apache-2.0")
        self.assertTrue(summary.ok)

    def test_license_key_outside_project_section_is_ignored(self) -> None:
        self.write("pyproject.toml", '[tool.x]\nlicense = "MIT"\n[project]\nname = "y"\n')
        summary = audit_repository_license(self.root)
        self.assertIsNone(summary.pyproject_id)

    def test_package_json_license(self) -> None:
        self.write("LICENSE", BSD_TEXT)
        self.write("package.json", json.dumps({"name": "p", "license": "BSD-3-Clause"}))
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.package_json_id, "BSD-3-Clause")
        self.assertTrue(summary.ok)

    def test_metadata_mismatch_between_pyproject_and_package_json(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("pyproject.toml", '[project]\nlicense = "MIT"\n')
        self.write("package.json", json.dumps({"license": "GPL-3.0"}))
        summary = audit_repository_license(self.root)
        self.assertFalse(summary.ok)
        self.assertTrue(any(f.startswith("metadata mismatch") for f in summary.findings))

    def test_metadata_disagrees_with_license_file(self) -> None:
        self.write("LICENSE", GPL_TEXT)
        self.write("pyproject.toml", '[project]\nlicense = "MIT"\n')
        summary = audit_repository_license(self.root)
        self.assertTrue(any(f.startswith("metadata/file mismatch") for f in summary.findings))

    def test_multiple_license_files_disagree(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("LICENSE-APACHE", APACHE_TEXT)
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.file_ids, ("Apache-2.0", "MIT"))
        self.assertIn("LICENSE files disagree: Apache-2.0, MIT", summary.findings)

    def test_unrecognized_license_file(self) -> None:
        self.write("LICENSE", "proprietary, secret-token-123\n")
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.findings, ("LICENSE: license text not recognized",))
        self.assertNotIn("secret-token-123", " ".join(summary.findings))

    def test_declared_but_no_license_file(self) -> None:
        self.write("pyproject.toml", '[project]\nlicense = "MIT"\n')
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.findings, ("missing LICENSE file for declared license",))

    def test_unsupported_declared_license(self) -> None:
        self.write("pyproject.toml", '[project]\nlicense = "WTFPL"\n')
        summary = audit_repository_license(self.root)
        self.assertIn("pyproject.toml: unsupported license 'WTFPL'", summary.findings)

    def test_malformed_package_json(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("package.json", "{not json")
        summary = audit_repository_license(self.root)
        self.assertIn("package.json: malformed JSON", summary.findings)
        self.assertIsNone(summary.package_json_id)

    def test_package_json_non_object_and_non_string_license(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("package.json", "[1, 2]")
        self.assertIn("package.json: malformed JSON", audit_repository_license(self.root).findings)
        self.write("package.json", json.dumps({"license": {"type": "MIT"}}))
        summary = audit_repository_license(self.root)
        self.assertIsNone(summary.package_json_id)
        self.assertTrue(summary.ok)

    def test_malformed_pyproject_is_tolerated(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("pyproject.toml", "[project\n\x00garbage")
        summary = audit_repository_license(self.root)
        self.assertIsNone(summary.pyproject_id)
        self.assertTrue(summary.ok)

    def test_non_directory_root(self) -> None:
        summary = audit_repository_license(self.root / "does-not-exist")
        self.assertEqual(summary.findings, ("repository root is not a directory",))

    def test_license_directory_is_ignored(self) -> None:
        (self.root / "LICENSES").mkdir()
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.license_files, ())

    def test_oversized_license_is_skipped(self) -> None:
        self.write("LICENSE", "x" * 1_000_001)
        summary = audit_repository_license(self.root)
        self.assertEqual(summary.license_files[0].spdx_id, None)
        self.assertIn("LICENSE: license text not recognized", summary.findings)


class TestDeterminismAndTypes(AuditTestCase):
    def test_repeat_runs_are_identical(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        self.write("LICENSE-APACHE", APACHE_TEXT)
        self.write("package.json", json.dumps({"license": "GPL-3.0"}))
        first = audit_repository_license(self.root)
        self.assertEqual(first, audit_repository_license(self.root))

    def test_findings_are_sorted_and_unique(self) -> None:
        self.write("LICENSE", "junk\n")
        self.write("LICENSE-B", "junk\n")
        summary = audit_repository_license(self.root)
        self.assertEqual(list(summary.findings), sorted(set(summary.findings)))

    def test_result_is_frozen_tuples(self) -> None:
        self.write("LICENSE", MIT_TEXT)
        summary = audit_repository_license(self.root)
        self.assertIsInstance(summary.findings, tuple)
        self.assertIsInstance(summary.file_ids, tuple)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            summary.pyproject_id = "MIT"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
