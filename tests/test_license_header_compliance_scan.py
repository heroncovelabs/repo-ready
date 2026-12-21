import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.license_header_compliance_scan import (
    AUTHOR_TAG,
    DEFAULT_HOLDER,
    ERROR,
    FINDING_KINDS,
    MISSING_LICENSE,
    NON_MIT_SPDX,
    NOT_MIT_LICENSE,
    PERSONAL_NAME,
    PRIVATE_REPO,
    PUBLIC_REPO,
    UNAPPROVED_HOLDER,
    WARNING,
    ScanFinding,
    ScanReport,
    render_report,
    scan_license_hygiene,
)

MIT_LICENSE = (
    "MIT License\n"
    "\n"
    "Copyright (c) 2026 The Ormas team\n"
    "\n"
    "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
    "of this software and associated documentation files (the \"Software\").\n"
    "The above copyright notice and this permission notice shall be included in\n"
    "all copies or substantial portions of the Software.\n"
    "IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM.\n"
)
CLEAN_SOURCE = (
    "# Copyright (c) 2026 The Ormas team\n"
    "# SPDX-License-Identifier: MIT\n"
    "import os\n"
)


def triples(report: ScanReport) -> list[tuple[str, int, str]]:
    return [(f.path, f.line, f.kind) for f in report.findings]


class TestCleanRepo(unittest.TestCase):
    def test_clean_public_repo_has_no_findings(self) -> None:
        report = scan_license_hygiene(
            {"LICENSE": MIT_LICENSE, "src/app.py": CLEAN_SOURCE}, PUBLIC_REPO
        )
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)
        self.assertEqual(report.files_scanned, 2)
        self.assertEqual(report.counts, {kind: 0 for kind in FINDING_KINDS})

    def test_mit_license_body_phrases_are_not_copyright_lines(self) -> None:
        report = scan_license_hygiene({"LICENSE": MIT_LICENSE}, PUBLIC_REPO)
        self.assertEqual(triples(report), [])

    def test_holder_comparison_ignores_case_spacing_and_suffixes(self) -> None:
        files = {
            "LICENSE": MIT_LICENSE,
            "a.c": "/* Copyright 2024-2026  the ORMAS team. All rights reserved. */\n",
            "b.html": "<!-- Copyright © 2025, The Ormas team -->\n",
        }
        self.assertEqual(scan_license_hygiene(files, PUBLIC_REPO).findings, ())


class TestLicenseChecks(unittest.TestCase):
    def test_public_repo_without_license_file(self) -> None:
        report = scan_license_hygiene({"src/app.py": CLEAN_SOURCE}, PUBLIC_REPO)
        self.assertEqual(triples(report), [("LICENSE", 0, MISSING_LICENSE)])
        self.assertFalse(report.ok)

    def test_nested_license_file_does_not_count(self) -> None:
        report = scan_license_hygiene({"docs/LICENSE": MIT_LICENSE}, PUBLIC_REPO)
        self.assertIn(("LICENSE", 0, MISSING_LICENSE), triples(report))

    def test_license_file_names_are_case_insensitive(self) -> None:
        for name in ("license.md", "License.txt", "COPYING"):
            with self.subTest(name=name):
                report = scan_license_hygiene({name: MIT_LICENSE}, PUBLIC_REPO)
                self.assertEqual(report.findings, ())

    def test_non_mit_license_file(self) -> None:
        text = "Apache License\nCopyright 2026 The Ormas team\n"
        report = scan_license_hygiene({"LICENSE": text}, PUBLIC_REPO)
        self.assertEqual(triples(report), [("LICENSE", 0, NOT_MIT_LICENSE)])

    def test_non_mit_spdx_identifier(self) -> None:
        text = "// SPDX-License-Identifier: Apache-2.0\n// SPDX-License-Identifier: MIT */\n"
        report = scan_license_hygiene({"LICENSE": MIT_LICENSE, "x.js": text}, PUBLIC_REPO)
        self.assertEqual(triples(report), [("x.js", 1, NON_MIT_SPDX)])

    def test_private_repo_skips_license_checks(self) -> None:
        files = {"LICENSE": "Proprietary\n", "x.py": "# SPDX-License-Identifier: GPL-3.0\n"}
        report = scan_license_hygiene(files, PRIVATE_REPO)
        self.assertEqual(report.findings, ())
        self.assertTrue(report.ok)


class TestAttributionChecks(unittest.TestCase):
    def test_unapproved_copyright_holder(self) -> None:
        files = {"LICENSE": MIT_LICENSE, "a.py": "# Copyright (c) 2026 Acme Widgets\n"}
        report = scan_license_hygiene(files, PUBLIC_REPO)
        self.assertEqual(triples(report), [("a.py", 1, UNAPPROVED_HOLDER)])

    def test_copyright_without_holder(self) -> None:
        files = {"LICENSE": MIT_LICENSE, "a.py": "# Copyright 2026\n"}
        report = scan_license_hygiene(files, PUBLIC_REPO)
        self.assertEqual(triples(report), [("a.py", 1, UNAPPROVED_HOLDER)])

    def test_custom_approved_holders(self) -> None:
        files = {"LICENSE": MIT_LICENSE, "a.py": "# Copyright (c) 2026 Acme Widgets\n"}
        report = scan_license_hygiene(
            files, PUBLIC_REPO, approved_holders=(DEFAULT_HOLDER, "Acme Widgets")
        )
        self.assertEqual(report.findings, ())

    def test_author_tags(self) -> None:
        text = (
            "/**\n"
            " * @author Sample Contributor\n"
            " * @author The Ormas team\n"
            " */\n"
            "Author: someone@example.invalid\n"
            "author:\n"
        )
        report = scan_license_hygiene({"LICENSE": MIT_LICENSE, "a.java": text}, PUBLIC_REPO)
        self.assertEqual(
            triples(report), [("a.java", 2, AUTHOR_TAG), ("a.java", 5, AUTHOR_TAG)]
        )

    def test_personal_name_denylist_matches_whole_words(self) -> None:
        text = (
            "thanks to sample   contributor\n"
            "samplecontributor is a single token\n"
            "Sample Contributor.\n"
        )
        report = scan_license_hygiene(
            {"LICENSE": MIT_LICENSE, "README.md": text},
            PUBLIC_REPO,
            personal_names=("Sample Contributor",),
        )
        self.assertEqual(
            triples(report),
            [("README.md", 1, PERSONAL_NAME), ("README.md", 3, PERSONAL_NAME)],
        )

    def test_private_repo_reports_attribution_as_warnings(self) -> None:
        files = {"a.py": "# Copyright 2026 Acme Widgets\n"}
        report = scan_license_hygiene(files, PRIVATE_REPO)
        self.assertEqual(triples(report), [("a.py", 1, UNAPPROVED_HOLDER)])
        self.assertEqual(report.findings[0].severity, WARNING)
        self.assertTrue(report.ok)

    def test_one_line_can_raise_several_kinds_in_order(self) -> None:
        files = {"LICENSE": MIT_LICENSE, "a.py": "# Copyright 2026 Sample Contributor\n"}
        report = scan_license_hygiene(
            files, PUBLIC_REPO, personal_names=["Sample Contributor"]
        )
        self.assertEqual(
            triples(report), [("a.py", 1, UNAPPROVED_HOLDER), ("a.py", 1, PERSONAL_NAME)]
        )
        self.assertTrue(all(f.severity == ERROR for f in report.findings))


class TestOutputs(unittest.TestCase):
    def test_findings_are_sorted_and_deterministic(self) -> None:
        files = {
            "z.py": "# Copyright 2026 Acme Widgets\n",
            "./a.py": "x = 1\n# Copyright 2026 Acme Widgets\n",
            "b\\c.py": b"# SPDX-License-Identifier: BSD-3-Clause\n",
        }
        reversed_files = dict(reversed(list(files.items())))
        first = scan_license_hygiene(files, PUBLIC_REPO)
        second = scan_license_hygiene(reversed_files, PUBLIC_REPO)
        self.assertEqual(first, second)
        self.assertEqual(
            triples(first),
            [
                ("LICENSE", 0, MISSING_LICENSE),
                ("a.py", 2, UNAPPROVED_HOLDER),
                ("b/c.py", 1, NON_MIT_SPDX),
                ("z.py", 1, UNAPPROVED_HOLDER),
            ],
        )

    def test_duplicate_paths_keep_first_entry(self) -> None:
        files = {"./a.py": "# Copyright 2026 Acme Widgets\n", "a.py": CLEAN_SOURCE}
        report = scan_license_hygiene(files, PRIVATE_REPO)
        self.assertEqual(report.files_scanned, 1)
        self.assertEqual(triples(report), [("a.py", 1, UNAPPROVED_HOLDER)])

    def test_messages_never_echo_flagged_text(self) -> None:
        files = {"a.py": "# Copyright 2026 Sample Contributor\n"}
        report = scan_license_hygiene(
            files, PUBLIC_REPO, personal_names=("Sample Contributor",)
        )
        rendered = render_report(report) + json.dumps(report.to_dict())
        self.assertNotIn("Sample", rendered)
        self.assertNotIn("Contributor", rendered)

    def test_to_dict_is_json_serialisable(self) -> None:
        report = scan_license_hygiene({"a.py": "# Copyright 2026 Acme\n"}, PUBLIC_REPO)
        data = json.loads(json.dumps(report.to_dict()))
        self.assertEqual(data["visibility"], PUBLIC_REPO)
        self.assertFalse(data["ok"])
        self.assertEqual(data["counts"][MISSING_LICENSE], 1)
        self.assertEqual(
            data["findings"][0]["message"],
            "LICENSE: error: public repo has no top-level LICENSE file",
        )

    def test_render_report(self) -> None:
        report = scan_license_hygiene({"a.py": "# Copyright 2026 Acme\n"}, PUBLIC_REPO)
        self.assertEqual(
            render_report(report),
            "## License hygiene scan (public repo)\n"
            "\n"
            "Graded result: fail -- 1 file(s) scanned, 2 finding(s).\n"
            "\n"
            "- LICENSE: error: public repo has no top-level LICENSE file\n"
            "- a.py:1: error: copyright line does not name an approved holder\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_render_clean_report(self) -> None:
        report = scan_license_hygiene({}, PRIVATE_REPO)
        self.assertEqual(
            render_report(report),
            "## License hygiene scan (private repo)\n"
            "\n"
            "Graded result: pass -- 0 file(s) scanned, 0 finding(s).\n"
            "\n"
            "-- The Ormas team\n",
        )

    def test_finding_is_frozen_and_validated(self) -> None:
        finding = ScanFinding("a.py", 1, AUTHOR_TAG, ERROR)
        with self.assertRaises(FrozenInstanceError):
            finding.line = 2  # type: ignore[misc]
        with self.assertRaises(ValueError):
            ScanFinding("a.py", 1, "unknown", ERROR)
        with self.assertRaises(ValueError):
            ScanFinding("a.py", 1, AUTHOR_TAG, "fatal")


class TestInvalidInput(unittest.TestCase):
    def test_unknown_visibility(self) -> None:
        for visibility in ("public", "", "PUBLIC REPO"):
            with self.subTest(visibility=visibility):
                with self.assertRaises(ValueError):
                    scan_license_hygiene({}, visibility)

    def test_files_must_be_a_mapping(self) -> None:
        with self.assertRaises(TypeError):
            scan_license_hygiene(["a.py"], PUBLIC_REPO)  # type: ignore[arg-type]

    def test_path_and_content_types(self) -> None:
        with self.assertRaises(TypeError):
            scan_license_hygiene({1: "x"}, PUBLIC_REPO)  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            scan_license_hygiene({"a.py": 3}, PUBLIC_REPO)  # type: ignore[dict-item]
        with self.assertRaises(ValueError):
            scan_license_hygiene({"./": "x"}, PUBLIC_REPO)

    def test_holder_and_name_validation(self) -> None:
        with self.assertRaises(ValueError):
            scan_license_hygiene({}, PUBLIC_REPO, approved_holders=())
        with self.assertRaises(ValueError):
            scan_license_hygiene({}, PUBLIC_REPO, approved_holders=("  ",))
        with self.assertRaises(TypeError):
            scan_license_hygiene({}, PUBLIC_REPO, approved_holders=DEFAULT_HOLDER)
        with self.assertRaises(TypeError):
            scan_license_hygiene({}, PUBLIC_REPO, personal_names=[None])  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            scan_license_hygiene({}, PUBLIC_REPO, personal_names=[""])


if __name__ == "__main__":
    unittest.main()
