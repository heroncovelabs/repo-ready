import unittest

from repo_ready.lockfile_reproducibility_auditor import (
    Finding,
    LockedRequirement,
    ReproducibilityReport,
    audit_lockfile,
    format_report,
)

DIGEST_A = "a" * 64
DIGEST_B = "0123456789abcdef" * 4
HASH_A = f"--hash=sha256:{DIGEST_A}"
HASH_B = f"--hash=sha256:{DIGEST_B}"


def codes(text: str) -> list[str]:
    return [finding.code for finding in audit_lockfile(text).findings]


class TestReproducibleLockfiles(unittest.TestCase):
    def test_empty_lockfile_is_reproducible(self) -> None:
        self.assertEqual(audit_lockfile(""), ReproducibilityReport())
        self.assertTrue(audit_lockfile("").is_reproducible)

    def test_comments_and_blank_lines_are_ignored(self) -> None:
        report = audit_lockfile("# header\n\n   # indented comment\n")
        self.assertEqual(report, ReproducibilityReport())

    def test_single_pinned_hashed_requirement(self) -> None:
        report = audit_lockfile(f"pytest==9.1.1 {HASH_A}\n")
        self.assertTrue(report.is_reproducible)
        self.assertEqual(
            report.requirements,
            (LockedRequirement(1, "pytest", "9.1.1", (f"sha256:{DIGEST_A}",)),),
        )

    def test_continuation_lines_with_multiple_hashes(self) -> None:
        text = (
            "# lock\n"
            "requests==2.32.3 \\\n"
            f"    {HASH_A} \\\n"
            f"    {HASH_B}\n"
            "    # via example-package\n"
            f"idna==3.10 {HASH_B}\n"
        )
        report = audit_lockfile(text)
        self.assertEqual(report.findings, ())
        first, second = report.requirements
        self.assertEqual((first.line, first.name, first.version), (2, "requests", "2.32.3"))
        self.assertEqual(first.hashes, (f"sha256:{DIGEST_A}", f"sha256:{DIGEST_B}"))
        self.assertEqual((second.line, second.name), (6, "idna"))

    def test_hash_option_with_separate_value(self) -> None:
        report = audit_lockfile(f"pkg==1.0 --hash sha256:{DIGEST_A}")
        self.assertTrue(report.is_reproducible)
        self.assertEqual(report.requirements[0].hashes, (f"sha256:{DIGEST_A}",))

    def test_marker_and_extras_are_supported(self) -> None:
        report = audit_lockfile(f'Uvicorn[standard]==0.30.1 ; python_version < "3.12" {HASH_A}')
        self.assertTrue(report.is_reproducible)
        requirement = report.requirements[0]
        self.assertEqual(requirement.name, "Uvicorn")
        self.assertEqual(requirement.version, "0.30.1")
        self.assertEqual(requirement.marker, 'python_version < "3.12"')

    def test_exact_version_forms_are_accepted(self) -> None:
        for spec in (
            "==1",
            "== 1.2.3",
            "==1!2.0",
            "==1.0rc1",
            "==1.0.post2",
            "==1.0.dev3",
            "==1.0+local.7",
            "===weird-build",
            "(==2.0)",
        ):
            with self.subTest(spec=spec):
                self.assertEqual(codes(f"pkg{spec} {HASH_A}"), [])

    def test_global_options_are_ignored(self) -> None:
        text = (
            "--index-url https://pypi.example.invalid/simple\n"
            "--require-hashes\n"
            f"pkg==1.0 {HASH_A}\n"
        )
        report = audit_lockfile(text)
        self.assertTrue(report.is_reproducible)
        self.assertEqual(report.requirements[0].line, 3)

    def test_inline_comment_is_stripped(self) -> None:
        self.assertEqual(codes(f"pkg==1.0 {HASH_A}  # pinned for the public repo"), [])

    def test_same_name_with_different_markers_is_not_duplicate(self) -> None:
        text = (
            f'pkg==1.0 ; sys_platform == "linux" {HASH_A}\n'
            f'pkg==1.1 ; sys_platform == "win32" {HASH_B}\n'
        )
        self.assertEqual(codes(text), [])


class TestVersionFindings(unittest.TestCase):
    def test_missing_version_is_unpinned(self) -> None:
        report = audit_lockfile(f"pkg {HASH_A}")
        self.assertEqual(
            report.findings, (Finding(1, "unpinned", "pkg has no version pin", "pkg"),)
        )
        self.assertIsNone(report.requirements[0].version)

    def test_floating_specifiers_are_reported(self) -> None:
        for spec in (">=1.0", "~=1.4", "!=1.0", "<2", ">1", "<=2", "==1.*", "==1.0,<2", "===1,==1"):
            with self.subTest(spec=spec):
                self.assertEqual(codes(f"pkg{spec} {HASH_A}"), ["floating-specifier"])

    def test_invalid_exact_version(self) -> None:
        self.assertEqual(codes(f"pkg==not-a-version {HASH_A}"), ["invalid-version"])

    def test_unparseable_specifier_is_syntax_error(self) -> None:
        self.assertEqual(codes(f"pkg=1.0 {HASH_A}"), ["syntax-error"])
        self.assertEqual(codes(f"pkg==1.0,, {HASH_A}"), ["syntax-error"])

    def test_unparseable_requirement_is_syntax_error(self) -> None:
        report = audit_lockfile(f"!!! {HASH_A}")
        self.assertEqual([f.code for f in report.findings], ["syntax-error"])
        self.assertEqual(report.requirements, ())


class TestHashFindings(unittest.TestCase):
    def test_missing_hash(self) -> None:
        report = audit_lockfile("pkg==1.0\n")
        self.assertEqual(
            report.findings, (Finding(1, "missing-hash", "pkg has no valid sha256 hash", "pkg"),)
        )

    def test_other_algorithms_are_unsupported(self) -> None:
        self.assertEqual(
            codes(f"pkg==1.0 --hash=md5:{'b' * 32}"),
            ["missing-hash", "unsupported-hash-algorithm"],
        )
        self.assertEqual(
            codes(f"pkg==1.0 {HASH_A} --hash=sha512:{'c' * 128}"),
            ["unsupported-hash-algorithm"],
        )

    def test_malformed_hash_values(self) -> None:
        for option in (
            "--hash=sha256:abc",
            f"--hash=sha256:{'A' * 64}",
            f"--hash=sha256:{'g' * 64}",
            "--hash=sha256:",
            f"--hash={DIGEST_A}",
            "--hash",
            "--hash=",
        ):
            with self.subTest(option=option):
                self.assertEqual(codes(f"pkg==1.0 {option}"), ["malformed-hash", "missing-hash"])

    def test_one_valid_hash_does_not_hide_a_malformed_one(self) -> None:
        self.assertEqual(codes(f"pkg==1.0 {HASH_A} --hash=sha256:short"), ["malformed-hash"])

    def test_hash_followed_by_another_option(self) -> None:
        self.assertEqual(codes(f"pkg==1.0 --hash {HASH_A}"), ["malformed-hash"])

    def test_unknown_requirement_options_are_ignored(self) -> None:
        self.assertEqual(codes(f"pkg==1.0 --config-settings=k=v {HASH_A}"), [])

    def test_floating_and_unhashed_report_both(self) -> None:
        self.assertEqual(codes("pkg>=1.0"), ["floating-specifier", "missing-hash"])


class TestNonIndexRequirements(unittest.TestCase):
    def test_editable_install(self) -> None:
        for line in ("-e ./local-package", "--editable=./local-package"):
            with self.subTest(line=line):
                report = audit_lockfile(line)
                self.assertEqual(
                    report.findings,
                    (
                        Finding(
                            1,
                            "editable-requirement",
                            "editable install './local-package' is not reproducible",
                        ),
                    ),
                )
                self.assertEqual(report.requirements, ())

    def test_nested_requirement_files(self) -> None:
        for line in ("-r base.txt", "--requirement=base.txt", "-c constraints.txt"):
            with self.subTest(line=line):
                self.assertEqual(codes(line), ["nested-requirements-file"])

    def test_direct_references(self) -> None:
        for line in (
            f"pkg @ https://files.example.invalid/pkg-1.0.tar.gz {HASH_A}",
            f"https://files.example.invalid/pkg-1.0.tar.gz {HASH_A}",
            "./vendor/pkg",
            "/opt/wheels/pkg-1.0-py3-none-any.whl",
        ):
            with self.subTest(line=line):
                report = audit_lockfile(line)
                self.assertEqual([f.code for f in report.findings], ["direct-reference"])
                self.assertEqual(report.requirements, ())


class TestFileLevelFindings(unittest.TestCase):
    def test_duplicate_requirement_uses_normalised_names(self) -> None:
        text = f"Foo_Bar==1.0 {HASH_A}\nfoo.bar==1.0 {HASH_A}\n"
        report = audit_lockfile(text)
        self.assertEqual(
            report.findings,
            (
                Finding(
                    2,
                    "duplicate-requirement",
                    "foo.bar is already pinned on line 1",
                    "foo.bar",
                ),
            ),
        )
        self.assertEqual(len(report.requirements), 2)

    def test_dangling_continuation_is_syntax_error(self) -> None:
        report = audit_lockfile(f"pkg==1.0 \\\n    {HASH_A} \\\n")
        self.assertEqual([f.code for f in report.findings], ["syntax-error"])
        self.assertEqual(report.requirements[0].hashes, (f"sha256:{DIGEST_A}",))

    def test_findings_are_sorted_by_line(self) -> None:
        text = f"zeta>=1 {HASH_A}\nalpha==1.0\n-e .\n"
        report = audit_lockfile(text)
        self.assertEqual(
            [(f.line, f.code) for f in report.findings],
            [(1, "floating-specifier"), (2, "missing-hash"), (3, "editable-requirement")],
        )

    def test_audit_is_deterministic(self) -> None:
        text = f"b>=1\na==1.0 {HASH_A}\n-r other.txt\nb>=1\n"
        self.assertEqual(audit_lockfile(text), audit_lockfile(text))

    def test_crlf_line_endings(self) -> None:
        self.assertEqual(codes(f"pkg==1.0 \\\r\n  {HASH_A}\r\n"), [])

    def test_non_string_input_raises(self) -> None:
        for value in (None, b"pkg==1.0", 42, ["pkg==1.0"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    audit_lockfile(value)  # type: ignore[arg-type]


class TestFormatReport(unittest.TestCase):
    def test_passing_report(self) -> None:
        text = format_report(audit_lockfile(f"pkg==1.0 {HASH_A}"))
        self.assertEqual(
            text,
            "## Lockfile reproducibility audit\n"
            "\n"
            "**Graded result:** pass\n"
            "Requirements audited: 1\n"
            "Findings: 0\n"
            "\n"
            "The Ormas team\n",
        )

    def test_failing_report_lists_findings(self) -> None:
        text = format_report(audit_lockfile("pkg>=1.0"))
        self.assertIn("**Graded result:** fail", text)
        self.assertIn("- line 1: `floating-specifier` pkg>=1.0 is not pinned", text)
        self.assertIn("- line 1: `missing-hash` pkg has no valid sha256 hash", text)
        self.assertTrue(text.endswith("The Ormas team\n"))


if __name__ == "__main__":
    unittest.main()
