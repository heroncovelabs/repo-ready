import unittest

from repo_ready.requirements_pin_auditor_s23p1 import (
    HASH_LENGTHS,
    RULES,
    PinFinding,
    Requirement,
    auditRequirementPins,
    parseRequirementLine,
)

SHA256 = "sha256:" + "ab" * 32
SHA512 = "sha512:" + "cd" * 64


def _rules(result: dict) -> list[tuple[int, str, str]]:
    return [(f.line, f.requirement, f.rule) for f in result["findings"]]


class TestParseRequirementLine(unittest.TestCase):
    def test_exact_pin(self) -> None:
        requirement = parseRequirementLine("requests==2.31.0")
        self.assertEqual(requirement, Requirement("requests", specifiers=(("==", "2.31.0"),)))
        self.assertEqual(requirement.pinned_version, "2.31.0")

    def test_extras_marker_hashes_and_comment(self) -> None:
        line = f'uvicorn[standard, http] == 0.23.2 ; python_version >= "3.8" --hash={SHA256} --hash {SHA512} # web'
        requirement = parseRequirementLine(line)
        self.assertEqual(requirement.name, "uvicorn")
        self.assertEqual(requirement.extras, ("standard", "http"))
        self.assertEqual(requirement.specifiers, (("==", "0.23.2"),))
        self.assertEqual(requirement.marker, 'python_version >= "3.8"')
        self.assertEqual(requirement.hashes, (SHA256, SHA512))

    def test_parenthesised_and_multiple_specifiers(self) -> None:
        requirement = parseRequirementLine("django (>=4.0, <5)")
        self.assertEqual(requirement.specifiers, ((">=", "4.0"), ("<", "5")))
        self.assertIsNone(requirement.pinned_version)

    def test_pinned_version_rejects_non_exact(self) -> None:
        for line in ("a", "a>=1", "a~=1.2", "a===1.0", "a==1.*", "a==1,!=1.1"):
            with self.subTest(line=line):
                self.assertIsNone(parseRequirementLine(line).pinned_version)

    def test_blank_comment_and_global_options_return_none(self) -> None:
        for line in ("", "   ", "# comment", "-r base.txt", "--index-url=https://example.org/simple", "--require-hashes"):
            with self.subTest(line=line):
                self.assertIsNone(parseRequirementLine(line))

    def test_editable_and_direct_reference(self) -> None:
        editable = parseRequirementLine("-e ./local/pkg")
        self.assertTrue(editable.editable)
        self.assertEqual(editable.url, "./local/pkg")
        direct = parseRequirementLine("pkg @ https://example.org/pkg-1.0.tar.gz")
        self.assertEqual((direct.name, direct.url, direct.specifiers), ("pkg", "https://example.org/pkg-1.0.tar.gz", ()))

    def test_hash_inside_url_fragment_is_not_a_comment(self) -> None:
        requirement = parseRequirementLine("pkg @ https://example.org/pkg.zip#sha256=00")
        self.assertEqual(requirement.url, "https://example.org/pkg.zip#sha256=00")

    def test_malformed_lines_raise_value_error(self) -> None:
        for line in (
            "==1.0",
            "foo==",
            "foo=1.0",
            "foo[bad extra]==1.0",
            "foo @",
            "foo==1.0 --hash",
            "foo==1.0 --global-option=x",
            "-e",
            "-x foo",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parseRequirementLine(line)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parseRequirementLine(None)  # type: ignore[arg-type]


class TestAuditRequirementPins(unittest.TestCase):
    def test_fully_pinned_file_is_ok(self) -> None:
        text = "# pinned\nrequests==2.31.0\n\nidna==3.4  # transitive\n-r base.txt\n"
        result = auditRequirementPins(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"requirements": 2, "pinned": 2, "hashed": 0, "hash_mode": False, "findings": 0, "ok": True},
        )

    def test_empty_file(self) -> None:
        result = auditRequirementPins("")
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["requirements"], 0)
        self.assertTrue(result["summary"]["ok"])

    def test_unpinned_and_inexact_specifiers(self) -> None:
        text = "flask\ndjango>=4.0\nattrs~=23.1\nsix==1.*\nurllib3>=1,<3\nboto3===1.0\n"
        result = auditRequirementPins(text)
        self.assertEqual(
            _rules(result),
            [
                (1, "flask", "unpinned"),
                (2, "django", "inexact_pin"),
                (3, "attrs", "inexact_pin"),
                (4, "six", "inexact_pin"),
                (5, "urllib3", "inexact_pin"),
                (6, "boto3", "inexact_pin"),
            ],
        )
        self.assertEqual(result["findings"][4].message, "urllib3>=1,<3 is not an exact == pin")
        self.assertEqual(result["summary"]["pinned"], 0)
        self.assertFalse(result["summary"]["ok"])

    def test_editable_and_url_requirements_are_unpinned(self) -> None:
        result = auditRequirementPins("-e .\npkg @ https://example.org/pkg.whl\n")
        self.assertEqual(_rules(result), [(1, ".", "unpinned"), (2, "pkg", "unpinned")])
        self.assertIn("editable install", result["findings"][0].message)
        self.assertIn("direct URL reference", result["findings"][1].message)

    def test_hashes_are_optional_without_hash_mode(self) -> None:
        result = auditRequirementPins("requests==2.31.0\n", requireHashes=False)
        self.assertTrue(result["summary"]["ok"])
        self.assertFalse(result["summary"]["hash_mode"])

    def test_any_hash_enables_hash_mode(self) -> None:
        text = f"requests==2.31.0 --hash={SHA256}\nidna==3.4\n"
        result = auditRequirementPins(text)
        self.assertEqual(_rules(result), [(2, "idna", "missing_hash")])
        self.assertTrue(result["summary"]["hash_mode"])
        self.assertEqual(result["summary"]["hashed"], 1)

    def test_require_hashes_option_and_argument(self) -> None:
        self.assertEqual(
            _rules(auditRequirementPins("--require-hashes\nidna==3.4\n")), [(2, "idna", "missing_hash")]
        )
        self.assertEqual(
            _rules(auditRequirementPins("idna==3.4\n", requireHashes=True)), [(1, "idna", "missing_hash")]
        )

    def test_continuation_lines_keep_first_line_number(self) -> None:
        text = f"# header\nrequests==2.31.0 \\\n    --hash={SHA256} \\\n    --hash={SHA512}\nidna==3.4 \\\n"
        result = auditRequirementPins(text)
        self.assertEqual(_rules(result), [(5, "idna", "missing_hash")])
        self.assertEqual(result["summary"]["requirements"], 2)

    def test_invalid_hashes(self) -> None:
        values = ["md5:" + "ab" * 16, "sha256:" + "ab" * 31, "sha256:" + "zz" * 32, "sha256"]
        text = "pkg==1.0 " + " ".join(f"--hash={value}" for value in values) + f" --hash={SHA256.upper()}\n"
        result = auditRequirementPins(text)
        self.assertEqual([f.rule for f in result["findings"]], ["invalid_hash"] * len(values))
        self.assertEqual(result["summary"]["hashed"], 1)

    def test_hash_lengths_cover_supported_algorithms(self) -> None:
        for algorithm, length in HASH_LENGTHS.items():
            with self.subTest(algorithm=algorithm):
                text = f"pkg==1.0 --hash={algorithm}:{'0' * length}\n"
                self.assertTrue(auditRequirementPins(text)["summary"]["ok"])

    def test_invalid_lines_are_reported_and_auditing_continues(self) -> None:
        result = auditRequirementPins("foo=1.0\nbar\n")
        self.assertEqual(_rules(result), [(1, "foo=1.0", "invalid_requirement"), (2, "bar", "unpinned")])
        self.assertEqual(result["summary"]["requirements"], 1)

    def test_findings_on_one_line_follow_rule_order(self) -> None:
        result = auditRequirementPins("pkg>=1 --hash=md5:00\n")
        self.assertEqual([f.rule for f in result["findings"]], ["inexact_pin", "invalid_hash"])
        self.assertEqual([RULES.index(f.rule) for f in result["findings"]], [2, 3])

    def test_output_is_deterministic_and_serialisable(self) -> None:
        text = "b\na>=1\nc==1.0\n"
        first, second = auditRequirementPins(text), auditRequirementPins(text)
        self.assertEqual(first, second)
        self.assertEqual(
            first["findings"][0].to_dict(),
            {"line": 1, "requirement": "b", "rule": "unpinned", "message": "b has no version specifier"},
        )
        self.assertIsInstance(first["findings"][0], PinFinding)

    def test_invalid_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            auditRequirementPins(b"pkg==1.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            auditRequirementPins("pkg==1.0", requireHashes="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
