import unittest

from repo_ready.requirements_pin_auditor_a23p1 import (
    HASH_ALGORITHMS,
    RULES,
    AuditReport,
    PinFinding,
    Requirement,
    RequirementParseError,
    audit_requirements,
    normalize_name,
    parse_requirement_line,
)

SHA256 = "ab12" * 16
SHA512 = "cd34" * 32


def _rules(report: AuditReport) -> list[tuple[int, str]]:
    return [(finding.line, finding.rule) for finding in report.findings]


class TestParseRequirementLine(unittest.TestCase):
    def test_exact_pin(self) -> None:
        req = parse_requirement_line("requests==2.31.0")
        self.assertEqual(
            req,
            Requirement(name="requests", normalized_name="requests", specifiers=(("==", "2.31.0"),)),
        )
        self.assertEqual(req.pinned_version, "2.31.0")

    def test_full_line_with_extras_marker_and_hashes(self) -> None:
        req = parse_requirement_line(
            f'Flask_Login[ security , async ] == 0.6.3 ; python_version >= "3.8" '
            f"--hash=sha256:{SHA256} --hash sha512:{SHA512}  # pinned"
        )
        self.assertEqual(req.name, "Flask_Login")
        self.assertEqual(req.normalized_name, "flask-login")
        self.assertEqual(req.extras, ("async", "security"))
        self.assertEqual(req.specifiers, (("==", "0.6.3"),))
        self.assertEqual(req.marker, 'python_version >= "3.8"')
        self.assertEqual(req.hashes, (f"sha256:{SHA256}", f"sha512:{SHA512}"))

    def test_multiple_and_parenthesized_specifiers(self) -> None:
        req = parse_requirement_line("django>=4.2, <5")
        self.assertEqual(req.specifiers, ((">=", "4.2"), ("<", "5")))
        self.assertIsNone(req.pinned_version)
        self.assertEqual(parse_requirement_line("six (==1.16.0)").specifiers, (("==", "1.16.0"),))

    def test_unpinned_requirement(self) -> None:
        req = parse_requirement_line("numpy")
        self.assertEqual(req.specifiers, ())
        self.assertIsNone(req.pinned_version)

    def test_direct_reference(self) -> None:
        req = parse_requirement_line("pkg @ https://example.invalid/pkg-1.0.tar.gz")
        self.assertEqual(req.url, "https://example.invalid/pkg-1.0.tar.gz")
        self.assertEqual(req.specifiers, ())

    def test_blank_comment_and_global_option_lines_return_none(self) -> None:
        for line in ("", "   ", "# comment", "-r base.txt", "--index-url https://example.invalid", "--require-hashes"):
            with self.subTest(line=line):
                self.assertIsNone(parse_requirement_line(line))

    def test_hash_inside_token_is_not_a_comment(self) -> None:
        req = parse_requirement_line("pkg @ https://example.invalid/p.tar.gz#egg=pkg")
        self.assertEqual(req.url, "https://example.invalid/p.tar.gz#egg=pkg")

    def test_other_per_requirement_options_are_accepted(self) -> None:
        req = parse_requirement_line("pkg==1.0 --config-settings=key=value")
        self.assertEqual(req.hashes, ())

    def test_malformed_lines_raise(self) -> None:
        cases = [
            "==1.0",
            "pkg=1.0",
            "pkg==",
            "pkg==1.0,",
            "pkg[bad extra]==1.0",
            "pkg==1.0;",
            "pkg @",
            "pkg==1.0 --hash",
            "pkg==1.0 --hash=",
            "pkg==1.0 --hash --other",
            "pkg==1.0 --unknown=x",
            "-e .",
            "--bogus-option",
        ]
        for line in cases:
            with self.subTest(line=line):
                with self.assertRaises(RequirementParseError):
                    parse_requirement_line(line)

    def test_parse_error_is_value_error(self) -> None:
        self.assertTrue(issubclass(RequirementParseError, ValueError))

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirement_line(None)  # type: ignore[arg-type]


class TestNormalizeName(unittest.TestCase):
    def test_pep503_normalization(self) -> None:
        self.assertEqual(normalize_name("Zope.Interface__x--Y"), "zope-interface-x-y")


class TestAuditRequirements(unittest.TestCase):
    def test_fully_pinned_file_is_ok(self) -> None:
        text = (
            "# production dependencies\n"
            "-i https://example.invalid/simple\n"
            "\n"
            "requests==2.31.0\n"
            "urllib3==2.0.7  # transitive\n"
            "attrs==23.1.0.post1\n"
            "pkg==1!2.0rc1+local.7\n"
        )
        report = audit_requirements(text)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertFalse(report.hashes_required)
        self.assertEqual([line for line, _ in report.requirements], [4, 5, 6, 7])

    def test_empty_text(self) -> None:
        report = audit_requirements("")
        self.assertEqual(report.requirements, ())
        self.assertTrue(report.ok)

    def test_unpinned_and_inexact_specifiers_are_rejected(self) -> None:
        text = "numpy\ndjango>=4.2\nflask~=3.0\nattrs===23.1.0\nsix!=1.0\nclick==8.0,<9\n"
        report = audit_requirements(text)
        self.assertEqual(
            _rules(report),
            [
                (1, "unpinned"),
                (2, "inexact_pin"),
                (3, "inexact_pin"),
                (4, "inexact_pin"),
                (5, "inexact_pin"),
                (6, "inexact_pin"),
            ],
        )
        self.assertFalse(report.ok)
        self.assertEqual(report.findings[0].requirement, "numpy")

    def test_wildcard_and_invalid_versions(self) -> None:
        report = audit_requirements("pkg==1.2.*\nother==not-a-version\n")
        self.assertEqual(_rules(report), [(1, "wildcard_pin"), (2, "invalid_version")])

    def test_direct_reference_and_editable(self) -> None:
        report = audit_requirements("pkg @ https://example.invalid/pkg.whl\n-e git+https://example.invalid/r.git\n")
        self.assertEqual(_rules(report), [(1, "direct_reference"), (2, "editable")])
        self.assertEqual(report.findings[1].requirement, "-e git+https://example.invalid/r.git")

    def test_malformed_line_is_reported_not_raised(self) -> None:
        report = audit_requirements("good==1.0\npkg=1.0\n")
        self.assertEqual(_rules(report), [(2, "malformed")])
        self.assertIn("invalid", report.findings[0].message)
        self.assertEqual(len(report.requirements), 1)

    def test_valid_hashes_pass(self) -> None:
        text = f"pkg==1.0 --hash=sha256:{SHA256} --hash=sha512:{SHA512.upper()}\n"
        report = audit_requirements(text)
        self.assertTrue(report.ok)
        self.assertTrue(report.hashes_required)

    def test_invalid_hashes(self) -> None:
        text = (
            "a==1.0 --hash=sha256\n"
            f"b==1.0 --hash=md5:{SHA256[:32]}\n"
            f"c==1.0 --hash=sha256:{SHA256[:-1]}\n"
            f"d==1.0 --hash=sha384:{'z' * HASH_ALGORITHMS['sha384']}\n"
        )
        report = audit_requirements(text)
        self.assertEqual(_rules(report), [(1, "invalid_hash"), (2, "invalid_hash"), (3, "invalid_hash"), (4, "invalid_hash")])
        messages = [finding.message for finding in report.findings]
        self.assertIn("'algorithm:digest'", messages[0])
        self.assertIn("unsupported algorithm 'md5'", messages[1])
        self.assertIn("64-character hex sha256", messages[2])
        self.assertIn("96-character hex sha384", messages[3])

    def test_any_hash_enables_hash_checking_mode(self) -> None:
        report = audit_requirements(f"a==1.0 --hash=sha256:{SHA256}\nb==2.0\n")
        self.assertTrue(report.hashes_required)
        self.assertEqual(_rules(report), [(2, "missing_hash")])

    def test_require_hashes_option_line(self) -> None:
        report = audit_requirements("--require-hashes\na==1.0\n")
        self.assertTrue(report.hashes_required)
        self.assertEqual(_rules(report), [(2, "missing_hash")])

    def test_require_hashes_argument(self) -> None:
        report = audit_requirements("a==1.0\n", require_hashes=True)
        self.assertEqual(_rules(report), [(1, "missing_hash")])
        self.assertTrue(audit_requirements(f"a==1.0 --hash=sha256:{SHA256}\n", require_hashes=True).ok)

    def test_line_continuations_report_first_line(self) -> None:
        text = (
            "first==1.0\n"
            "pkg==1.0 \\\n"
            f"    --hash=sha256:{SHA256} \\\n"
            f"    --hash=sha256:{SHA256[::-1]}\n"
            "unpinned\n"
        )
        report = audit_requirements(text)
        lines = {req.name: line for line, req in report.requirements}
        self.assertEqual(lines, {"first": 1, "pkg": 2, "unpinned": 5})
        self.assertEqual(report.requirements[1][1].hashes, (f"sha256:{SHA256}", f"sha256:{SHA256[::-1]}"))
        self.assertEqual(_rules(report), [(1, "missing_hash"), (5, "unpinned"), (5, "missing_hash")])

    def test_trailing_continuation_at_end_of_file(self) -> None:
        report = audit_requirements("pkg==1.0 \\")
        self.assertTrue(report.ok)
        self.assertEqual(report.requirements[0][0], 1)

    def test_duplicates_use_normalized_name_and_marker(self) -> None:
        text = (
            "Foo_Bar==1.0\n"
            "foo.bar==1.0\n"
            'baz==1.0; python_version < "3.12"\n'
            'baz==2.0; python_version >= "3.12"\n'
        )
        report = audit_requirements(text)
        self.assertEqual(_rules(report), [(2, "duplicate_requirement")])
        self.assertEqual(report.findings[0].message, "foo.bar is already required on line 1")

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = f"numpy\nnumpy --hash=sha1:{SHA256}\n"
        report = audit_requirements(text)
        self.assertEqual(
            _rules(report),
            [(1, "unpinned"), (1, "missing_hash"), (2, "unpinned"), (2, "invalid_hash"), (2, "duplicate_requirement")],
        )
        ordered = sorted(report.findings, key=lambda f: (f.line, RULES.index(f.rule)))
        self.assertEqual(list(report.findings), ordered)

    def test_output_is_deterministic_and_serializable(self) -> None:
        text = f"b>=1\na==1.0 --hash=sha256:{SHA256}\n-e .\n"
        first = audit_requirements(text).to_dict()
        self.assertEqual(first, audit_requirements(text).to_dict())
        self.assertFalse(first["ok"])
        self.assertTrue(first["hashes_required"])
        self.assertEqual(first["requirements"][1]["line"], 2)
        self.assertEqual(first["requirements"][1]["normalized_name"], "a")
        self.assertEqual(
            first["findings"][0],
            PinFinding(1, "inexact_pin", "b", "b must be pinned with a single '=='").to_dict(),
        )

    def test_invalid_arguments_raise_type_error(self) -> None:
        with self.assertRaises(TypeError):
            audit_requirements(b"pkg==1.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_requirements("pkg==1.0", require_hashes="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
