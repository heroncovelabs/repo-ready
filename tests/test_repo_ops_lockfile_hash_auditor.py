import unittest

from repo_ready.repo_ops_lockfile_hash_auditor import RULES, SEVERITIES, HashFinding, audit_lockfile_hashes

DIGEST = "0123abcd" * 8
OTHER_DIGEST = "fedc9876" * 8


def _rules(result: dict) -> list[tuple[int, str, str, str]]:
    return [(f.line, f.package, f.rule, f.severity) for f in result["findings"]]


class TestAuditLockfileHashes(unittest.TestCase):
    def test_pinned_and_hashed_lock_is_ok(self) -> None:
        text = (
            "# Hash-pinned lock for the public repo test runner.\n"
            f"iniconfig==2.3.0 --hash=sha256:{DIGEST}\n"
            f"pytest==9.1.1 --hash=sha256:{DIGEST} --hash=sha256:{OTHER_DIGEST.upper()}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"entries": 2, "compliant": 2, "findings": 0, "error": 0, "warning": 0, "ok": True},
        )

    def test_empty_and_comment_only_lock(self) -> None:
        for text in ("", "\n\n", "# private repo lock\n   # indented comment\n"):
            result = audit_lockfile_hashes(text)
            self.assertEqual(result["findings"], [])
            self.assertEqual(result["summary"]["entries"], 0)
            self.assertTrue(result["summary"]["ok"])

    def test_continuation_lines_and_trailing_comments(self) -> None:
        text = (
            "pluggy==1.6.0 \\\n"
            f"    --hash=sha256:{DIGEST} \\\n"
            f"    --hash=sha256:{OTHER_DIGEST}  # wheel and sdist\n"
            f"packaging==26.3 --hash=sha256:{DIGEST}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["entries"], 2)

    def test_continuation_finding_reports_first_line(self) -> None:
        text = f"# header\npluggy>=1.6 \\\n    --hash=sha256:{DIGEST}\n"
        self.assertEqual(_rules(audit_lockfile_hashes(text)), [(2, "pluggy", "unpinned_version", "error")])

    def test_unterminated_continuation_is_still_audited(self) -> None:
        result = audit_lockfile_hashes("pygments==2.21.0 \\")
        self.assertEqual(_rules(result), [(1, "pygments", "missing_hash", "error")])

    def test_missing_hash(self) -> None:
        result = audit_lockfile_hashes("pytest==9.1.1\n")
        finding = result["findings"][0]
        self.assertEqual((finding.rule, finding.severity), ("missing_hash", "error"))
        self.assertEqual(finding.message, "pytest has no sha256 hash")
        self.assertEqual(result["summary"]["compliant"], 0)
        self.assertFalse(result["summary"]["ok"])

    def test_unpinned_versions(self) -> None:
        text = "".join(
            f"{requirement} --hash=sha256:{DIGEST}\n"
            for requirement in ("alpha", "beta>=1.0", "gamma==1.*", "delta~=2.1", "epsilon==1.0,<2", "zeta!=3")
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(
            [(f.line, f.package, f.rule) for f in result["findings"]],
            [
                (1, "alpha", "unpinned_version"),
                (2, "beta", "unpinned_version"),
                (3, "gamma", "unpinned_version"),
                (4, "delta", "unpinned_version"),
                (5, "epsilon", "unpinned_version"),
                (6, "zeta", "unpinned_version"),
            ],
        )
        self.assertEqual(result["findings"][0].message, "alpha has no version specifier")
        self.assertEqual(result["findings"][1].message, "beta is not pinned to one exact version")

    def test_exact_pin_variants_are_accepted(self) -> None:
        text = (
            f"alpha===1.0 --hash=sha256:{DIGEST}\n"
            f"beta == 2.0 --hash=sha256:{DIGEST}\n"
            f"gamma[extra]==3.0 --hash=sha256:{DIGEST}\n"
            f'delta==4.0 ; python_version < "3.13" --hash=sha256:{DIGEST}\n'
            f"epsilon==5.0 --hash sha256:{DIGEST}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["compliant"], 5)

    def test_unpinned_and_unhashed_reports_both_in_rule_order(self) -> None:
        self.assertEqual(
            _rules(audit_lockfile_hashes("requests\n")),
            [(1, "requests", "unpinned_version", "error"), (1, "requests", "missing_hash", "error")],
        )

    def test_malformed_sha256_digest(self) -> None:
        for digest in ("", "abc", DIGEST[:-1], DIGEST + "0", "g" * 64):
            with self.subTest(digest=digest):
                result = audit_lockfile_hashes(f"pytest==9.1.1 --hash=sha256:{digest}\n")
                self.assertEqual(_rules(result), [(1, "pytest", "malformed_hash", "error")])

    def test_malformed_hash_next_to_valid_hash(self) -> None:
        result = audit_lockfile_hashes(f"pytest==9.1.1 --hash=sha256:{DIGEST} --hash=sha256:xyz\n")
        self.assertEqual(_rules(result), [(1, "pytest", "malformed_hash", "error")])

    def test_non_sha256_hash_is_warning_alongside_sha256(self) -> None:
        result = audit_lockfile_hashes(f"pytest==9.1.1 --hash=sha256:{DIGEST} --hash=md5:{DIGEST[:32]}\n")
        self.assertEqual(_rules(result), [(1, "pytest", "non_sha256_hash", "warning")])
        self.assertEqual(result["findings"][0].message, "pytest has a non-sha256 hash (md5)")
        self.assertTrue(result["summary"]["ok"])
        self.assertEqual(result["summary"]["compliant"], 0)

    def test_only_non_sha256_hashes_also_missing_sha256(self) -> None:
        result = audit_lockfile_hashes(f"pytest==9.1.1 --hash=sha512:{DIGEST}{DIGEST} --hash={DIGEST}\n")
        self.assertEqual(
            _rules(result),
            [
                (1, "pytest", "missing_hash", "error"),
                (1, "pytest", "non_sha256_hash", "warning"),
                (1, "pytest", "non_sha256_hash", "warning"),
            ],
        )
        self.assertEqual(
            [f.message for f in result["findings"][1:]],
            ["pytest has a non-sha256 hash (sha512)", "pytest has a non-sha256 hash (unrecognized)"],
        )

    def test_direct_references(self) -> None:
        text = (
            "-e ./local-package\n"
            "--editable=git+https://example.invalid/pkg.git\n"
            f"pkg @ https://example.invalid/pkg-1.0.tar.gz --hash=sha256:{DIGEST}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(
            _rules(result),
            [
                (1, "", "direct_reference", "error"),
                (2, "", "direct_reference", "error"),
                (3, "pkg", "direct_reference", "error"),
            ],
        )
        self.assertEqual(result["summary"]["entries"], 3)

    def test_global_options_are_not_entries(self) -> None:
        text = (
            "--index-url https://user:hunter2@example.invalid/simple\n"
            "-r other.txt\n"
            "--require-hashes\n"
            f"pytest==9.1.1 --hash=sha256:{DIGEST}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["entries"], 1)

    def test_invalid_lines(self) -> None:
        result = audit_lockfile_hashes(f"!!!\n==1.0 --hash=sha256:{DIGEST}\n")
        self.assertEqual(_rules(result), [(1, "", "invalid_line", "error"), (2, "", "invalid_line", "error")])
        self.assertEqual(result["findings"][0].message, "line 1 is not a valid requirement")

    def test_duplicate_packages_use_normalized_names(self) -> None:
        text = (
            f"Typing_Extensions==4.0 --hash=sha256:{DIGEST}\n"
            f"typing.extensions==4.1 --hash=sha256:{OTHER_DIGEST}\n"
            f"typing-extensions==4.2 --hash=sha256:{OTHER_DIGEST}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(
            _rules(result),
            [
                (2, "typing-extensions", "duplicate_package", "error"),
                (3, "typing-extensions", "duplicate_package", "error"),
            ],
        )
        self.assertEqual(result["findings"][1].message, "typing-extensions is already listed on line 1")
        self.assertEqual(result["summary"]["compliant"], 1)

    def test_messages_never_echo_credentials(self) -> None:
        secret = "hunter2"
        text = f"--index-url https://user:{secret}@example.invalid/simple\npkg @ https://user:{secret}@example.invalid/p.whl\n"
        result = audit_lockfile_hashes(text)
        self.assertTrue(result["findings"])
        for finding in result["findings"]:
            self.assertNotIn(secret, finding.message)

    def test_summary_counts_and_dict_export(self) -> None:
        text = (
            f"alpha==1.0 --hash=sha256:{DIGEST}\n"
            "beta==2.0\n"
            f"gamma==3.0 --hash=sha256:{DIGEST} --hash=sha1:{DIGEST[:40]}\n"
        )
        result = audit_lockfile_hashes(text)
        self.assertEqual(
            result["summary"],
            {"entries": 3, "compliant": 1, "findings": 2, "error": 1, "warning": 1, "ok": False},
        )
        self.assertEqual(
            result["findings"][0].to_dict(),
            {"line": 2, "package": "beta", "rule": "missing_hash", "severity": "error", "message": "beta has no sha256 hash"},
        )
        self.assertIsInstance(result["findings"][0], HashFinding)

    def test_crlf_line_endings(self) -> None:
        result = audit_lockfile_hashes(f"alpha==1.0 \\\r\n  --hash=sha256:{DIGEST}\r\nbeta==2.0\r\n")
        self.assertEqual(_rules(result), [(3, "beta", "missing_hash", "error")])

    def test_deterministic(self) -> None:
        text = f"zeta\nalpha>=1\nalpha==1.0 --hash=md5:{DIGEST[:32]}\n!!!\n"
        self.assertEqual(audit_lockfile_hashes(text), audit_lockfile_hashes(text))

    def test_rejects_non_string(self) -> None:
        for value in (None, b"pytest==9.1.1", 42, ["pytest==9.1.1"]):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    audit_lockfile_hashes(value)  # type: ignore[arg-type]

    def test_rule_and_severity_constants(self) -> None:
        self.assertEqual(SEVERITIES, ("error", "warning"))
        self.assertEqual(len(RULES), len(set(RULES)))
        self.assertIn("missing_hash", RULES)


if __name__ == "__main__":
    unittest.main()
