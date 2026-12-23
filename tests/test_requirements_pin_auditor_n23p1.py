import unittest

from repo_ready.requirements_pin_auditor_n23p1 import (
    HASH_ALGORITHMS,
    RULES,
    PinFinding,
    Requirement,
    audit_requirements,
    canonicalize_name,
    parse_requirement_line,
)

SHA256 = "sha256:" + "ab" * 32
SHA512 = "sha512:" + "0f" * 64


def rules(text: str, **kwargs: bool) -> list[tuple[int, str]]:
    return [(finding.line, finding.rule) for finding in audit_requirements(text, **kwargs).findings]


class TestParseRequirementLine(unittest.TestCase):
    def test_exact_pin(self) -> None:
        requirement = parse_requirement_line("requests==2.31.0")
        self.assertEqual(
            requirement,
            Requirement(name="requests", extras=(), specifiers=(("==", "2.31.0"),), marker=None, hashes=()),
        )
        self.assertEqual(requirement.pinned_version, "2.31.0")

    def test_extras_marker_and_hashes(self) -> None:
        requirement = parse_requirement_line(
            f'Django[argon2, bcrypt] == 4.2.7 ; python_version >= "3.8" --hash={SHA256} --hash {SHA512}'
        )
        self.assertEqual(requirement.name, "Django")
        self.assertEqual(requirement.canonical_name, "django")
        self.assertEqual(requirement.extras, ("argon2", "bcrypt"))
        self.assertEqual(requirement.specifiers, (("==", "4.2.7"),))
        self.assertEqual(requirement.marker, 'python_version >= "3.8"')
        self.assertEqual(requirement.hashes, (SHA256, SHA512))

    def test_range_specifiers_are_parsed_but_not_pinned(self) -> None:
        requirement = parse_requirement_line("flask>=2.0,<3")
        self.assertEqual(requirement.specifiers, ((">=", "2.0"), ("<", "3")))
        self.assertIsNone(requirement.pinned_version)

    def test_pinned_version_rejects_wildcards_and_other_operators(self) -> None:
        for line in ("pkg==1.*", "pkg~=1.4", "pkg===1.0", "pkg!=1.0", "pkg", "pkg==1.0,==1.0"):
            with self.subTest(line=line):
                self.assertIsNone(parse_requirement_line(line).pinned_version)

    def test_trailing_comment_is_ignored(self) -> None:
        requirement = parse_requirement_line("attrs==23.1.0  # pinned for py3.7")
        self.assertEqual(requirement.pinned_version, "23.1.0")

    def test_blank_comment_and_option_lines_return_none(self) -> None:
        for line in ("", "   ", "# comment", "--index-url https://example.invalid/simple", "-r base.txt"):
            with self.subTest(line=line):
                self.assertIsNone(parse_requirement_line(line))

    def test_invalid_lines_raise_value_error(self) -> None:
        cases = (
            "pkg @ https://example.invalid/pkg.whl",
            "./local/path",
            "pkg==",
            "pkg=>1.0",
            "pkg[bad extra]==1.0",
            "pkg==1.0;",
            "pkg==1.0 --global-option=x",
            "pkg==1.0 --hash=",
            "pkg==1.0 --hash",
            "-e git+https://example.invalid/repo.git#egg=pkg",
            "--editable ./src",
        )
        for line in cases:
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    parse_requirement_line(line)

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_requirement_line(None)  # type: ignore[arg-type]


class TestCanonicalizeName(unittest.TestCase):
    def test_normalizes_separators_and_case(self) -> None:
        self.assertEqual(canonicalize_name("Foo_Bar..baz-QUX"), "foo-bar-baz-qux")

    def test_non_string_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize_name(3)  # type: ignore[arg-type]


class TestAuditRequirements(unittest.TestCase):
    def test_fully_pinned_file_is_ok(self) -> None:
        text = "# deps\n--index-url https://example.invalid/simple\n\nrequests==2.31.0\nidna==3.4\n"
        report = audit_requirements(text)
        self.assertTrue(report.ok)
        self.assertEqual([line for line, _ in report.requirements], [4, 5])

    def test_empty_file_is_ok(self) -> None:
        report = audit_requirements("")
        self.assertTrue(report.ok)
        self.assertEqual(report.requirements, ())

    def test_unpinned_specifiers_are_rejected(self) -> None:
        text = "a\nb>=1.0\nc~=1.2\nd==1.*\ne==1.0,<2\nf===1.0\ng==1.0\n"
        self.assertEqual(rules(text), [(n, "unpinned") for n in range(1, 7)])

    def test_unpinned_message_names_specifiers(self) -> None:
        findings = audit_requirements("flask>=2.0,<3\nclick\n").findings
        self.assertEqual(
            findings,
            (
                PinFinding(1, "flask", "unpinned", "flask is not pinned with == (>=2.0,<3)"),
                PinFinding(2, "click", "unpinned", "click is not pinned with == (no version)"),
            ),
        )

    def test_hashes_are_optional_by_default(self) -> None:
        self.assertTrue(audit_requirements("a==1.0\nb==2.0\n").ok)

    def test_require_hashes_reports_missing_hash(self) -> None:
        text = f"a==1.0 --hash={SHA256}\nb==2.0\n"
        self.assertEqual(rules(text, require_hashes=True), [(2, "missing_hash")])

    def test_any_hash_turns_on_hash_checking(self) -> None:
        text = f"a==1.0\nb==2.0 --hash={SHA256}\n"
        self.assertEqual(rules(text), [(1, "missing_hash")])

    def test_valid_hash_algorithms(self) -> None:
        lines = [f"p{i}==1.0 --hash={alg}:{'a' * length}" for i, (alg, length) in enumerate(HASH_ALGORITHMS.items())]
        self.assertTrue(audit_requirements("\n".join(lines), require_hashes=True).ok)

    def test_invalid_hashes(self) -> None:
        text = (
            "a==1.0 --hash=md5:" + "a" * 32 + "\n"
            "b==1.0 --hash=sha256:abc\n"
            "c==1.0 --hash=sha256" + "\n"
            "d==1.0 --hash=sha256:" + "z" * 64 + "\n"
        )
        findings = audit_requirements(text).findings
        self.assertEqual([(f.line, f.rule) for f in findings], [(n, "invalid_hash") for n in range(1, 5)])
        self.assertIn("unsupported algorithm 'md5'", findings[0].message)
        self.assertIn("64 hex characters", findings[1].message)
        self.assertIn("expected <algorithm>:<hex digest>", findings[2].message)

    def test_backslash_continuation_joins_hashes(self) -> None:
        text = f"a==1.0 \\\n    --hash={SHA256} \\\n    --hash={SHA512}\nb==2.0 --hash={SHA256}\n"
        report = audit_requirements(text, require_hashes=True)
        self.assertTrue(report.ok)
        self.assertEqual(report.requirements[0], (1, parse_requirement_line(f"a==1.0 --hash={SHA256} --hash={SHA512}")))
        self.assertEqual(report.requirements[1][0], 4)

    def test_trailing_continuation_at_end_of_file(self) -> None:
        report = audit_requirements("a==1.0 \\")
        self.assertTrue(report.ok)
        self.assertEqual(len(report.requirements), 1)

    def test_invalid_and_editable_lines(self) -> None:
        text = "pkg @ https://example.invalid/pkg.whl\n-e ./src\nok==1.0\n"
        findings = audit_requirements(text).findings
        self.assertEqual([(f.line, f.name, f.rule) for f in findings], [(1, None, "invalid_line"), (2, None, "unpinned")])
        self.assertEqual(findings[1].message, "editable requirements cannot be pinned")

    def test_duplicates_use_normalized_name_and_marker(self) -> None:
        text = (
            "Foo_Bar==1.0\n"
            "foo-bar==1.0\n"
            'numpy==1.24.0; python_version < "3.9"\n'
            'numpy==2.0.0; python_version >= "3.9"\n'
        )
        findings = audit_requirements(text).findings
        self.assertEqual(
            findings, (PinFinding(2, "foo-bar", "duplicate", "foo-bar is already listed on line 1"),)
        )

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = f"z>=1 --hash=sha1:abc\na\na==1.0 --hash={SHA256}\n"
        self.assertEqual(
            rules(text),
            [(1, "unpinned"), (1, "invalid_hash"), (2, "unpinned"), (2, "missing_hash"), (3, "duplicate")],
        )
        self.assertEqual(RULES, ("invalid_line", "unpinned", "invalid_hash", "missing_hash", "duplicate"))

    def test_output_is_deterministic(self) -> None:
        text = f"b>=1\na==1 --hash={SHA256}\nc\n"
        self.assertEqual(audit_requirements(text), audit_requirements(text))

    def test_invalid_argument_types(self) -> None:
        with self.assertRaises(TypeError):
            audit_requirements(b"a==1.0")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            audit_requirements("a==1.0", require_hashes="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
