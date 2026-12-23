from __future__ import annotations

import unittest

from repo_ready.requirements_pin_auditor_a23p1_d23m2_012 import (
    PinFinding,
    PinnedRequirement,
    audit_requirement_pins,
)

SHA256 = "a" * 64
SHA384 = "b" * 96
SHA512 = "c" * 128


def rules(text: str) -> list[str]:
    return [finding.rule for finding in audit_requirement_pins(text)["findings"]]


class PinnedRequirementTests(unittest.TestCase):
    def test_plain_pin(self) -> None:
        report = audit_requirement_pins("requests==2.31.0\n")
        self.assertEqual(
            report["requirements"], [PinnedRequirement(1, "requests", "2.31.0", (), "", ())]
        )
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["summary"], {"pinned": 1, "hashed": 0, "findings": 0, "ok": True})

    def test_name_extras_and_marker(self) -> None:
        text = 'Zope.Interface_x [B_c, a] == 1.0 ; python_version >= "3.11"'
        (item,) = audit_requirement_pins(text)["requirements"]
        self.assertEqual(item.name, "zope-interface-x")
        self.assertEqual(item.extras, ("a", "b-c"))
        self.assertEqual(item.version, "1.0")
        self.assertEqual(item.marker, 'python_version >= "3.11"')

    def test_parenthesized_pin(self) -> None:
        self.assertEqual(rules("a (==1.0)"), [])

    def test_pep440_versions(self) -> None:
        for version in ("1", "v1.2", "1!2.0", "1.0a1", "1.0rc2", "1.0.post1", "1.0-1", "1.0.dev3", "1.0+local.7"):
            with self.subTest(version=version):
                self.assertEqual(rules(f"a=={version}"), [])

    def test_hashes_across_continuations(self) -> None:
        text = (
            f"a==1.0 \\\n    --hash=sha256:{SHA256.upper()} \\\n"
            f"    --hash sha384:{SHA384} \\\n    --hash=sha512:{SHA512}\n"
            "b==2.0\n"
        )
        report = audit_requirement_pins(text)
        first, second = report["requirements"]
        self.assertEqual(first.hashes, (f"sha256:{SHA256}", f"sha384:{SHA384}", f"sha512:{SHA512}"))
        self.assertEqual((first.line, second.line), (1, 5))
        self.assertEqual(report["summary"]["hashed"], 1)
        self.assertTrue(report["summary"]["ok"])

    def test_comments_blank_lines_bom_and_crlf(self) -> None:
        text = "\ufeff# top\r\n\r\na==1.0  # trailing\r\n# ignored \\\r\nb\r\n"
        report = audit_requirement_pins(text)
        self.assertEqual([item.name for item in report["requirements"]], ["a"])
        self.assertEqual([(f.line, f.name) for f in report["findings"]], [(5, "b")])

    def test_comment_line_ends_a_continuation(self) -> None:
        report = audit_requirement_pins("a==1.0 \\\n# note\nb==2.0\n")
        self.assertEqual([item.name for item in report["requirements"]], ["a", "b"])
        self.assertEqual(report["findings"], [])

    def test_trailing_continuation_at_end_of_file(self) -> None:
        self.assertEqual(audit_requirement_pins("a==1.0 \\")["summary"]["pinned"], 1)

    def test_empty_input(self) -> None:
        for text in ("", "\n  \n# only a comment\n"):
            with self.subTest(text=text):
                self.assertEqual(
                    audit_requirement_pins(text)["summary"],
                    {"pinned": 0, "hashed": 0, "findings": 0, "ok": True},
                )

    def test_supported_options(self) -> None:
        text = (
            "--index-url https://example.invalid/simple\n"
            "--extra-index-url=https://example.invalid/x\n"
            "-ihttps://example.invalid/simple\n"
            "--require-hashes --no-index\n"
            "--only-binary :all:\n"
            "a==1.0 --config-settings key=value\n"
        )
        self.assertEqual(rules(text), [])


class RejectionTests(unittest.TestCase):
    def test_unpinned_specifiers(self) -> None:
        for line in (
            "a",
            "a>=1.0",
            "a<=1.0",
            "a>1",
            "a<2",
            "a~=1.0",
            "a!=1.0",
            "a===1.0",
            "a==1.*",
            "a==1.0,>=0.9",
            "a>=1,<2",
            "a[x]",
            'a; python_version >= "3"',
            "a @ https://example.invalid/a.whl",
            "https://example.invalid/a.tar.gz",
            "git+https://example.invalid/repo.git@main",
            "./local",
            "/srv/pkg",
            "-e .",
            "--editable=.",
        ):
            with self.subTest(line=line):
                self.assertEqual(rules(line), ["unpinned"])
                self.assertEqual(audit_requirement_pins(line)["requirements"], [])

    def test_invalid_version(self) -> None:
        for line in ("a==abc", "a==1..0", "a==1.0foo", "a==${VERSION}"):
            with self.subTest(line=line):
                self.assertEqual(rules(line), ["invalid_version"])

    def test_invalid_requirement(self) -> None:
        for line in ("==1.0", "_a==1.0", "a b==1.0", "a[x==1.0", "a==1.0 ;"):
            with self.subTest(line=line):
                self.assertEqual(rules(line), ["invalid_requirement"])

    def test_invalid_hashes(self) -> None:
        for option in (
            "--hash",
            "--hash=",
            f"--hash={SHA256}",
            "--hash=md5:" + "a" * 32,
            "--hash=sha256:abc",
            "--hash=sha256:" + "g" * 64,
            f"--hash=sha512:{SHA256}",
        ):
            with self.subTest(option=option):
                report = audit_requirement_pins(f"a==1.0 {option}")
                self.assertEqual([f.rule for f in report["findings"]], ["invalid_hash"])
                self.assertEqual(report["requirements"][0].hashes, ())
                self.assertFalse(report["summary"]["ok"])

    def test_invalid_options(self) -> None:
        for line in ("a==1.0 --bogus", 'a==1.0 --hash="x', "--bogus", "--index-url", "--pre=1"):
            with self.subTest(line=line):
                self.assertEqual(rules(line), ["invalid_option"])

    def test_includes_are_not_verified(self) -> None:
        for line in ("-r other.txt", "--requirement=other.txt", "-c constraints.txt", "-rother.txt"):
            with self.subTest(line=line):
                self.assertEqual(rules(line), ["unverified_include"])

    def test_multiple_findings_are_sorted(self) -> None:
        report = audit_requirement_pins("z>=1\na --hash=sha256:00 --bogus\n")
        self.assertEqual(
            [(f.line, f.rule) for f in report["findings"]],
            [(1, "unpinned"), (2, "unpinned"), (2, "invalid_hash"), (2, "invalid_option")],
        )

    def test_messages_do_not_echo_credentials(self) -> None:
        text = (
            "--index-url https://user:s3cret@example.invalid --bogus\n"
            "git+https://user:s3cret@example.invalid/repo.git\n"
            "a @ https://user:s3cret@example.invalid/a.whl\n"
        )
        findings = audit_requirement_pins(text)["findings"]
        self.assertEqual(len(findings), 3)
        self.assertNotIn("s3cret", repr(findings))

    def test_non_string_input_is_rejected(self) -> None:
        for value in (None, b"a==1.0", ["a==1.0"]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                audit_requirement_pins(value)  # type: ignore[arg-type]


class SerializationTests(unittest.TestCase):
    def test_to_dict_and_determinism(self) -> None:
        text = f"a==1.0 --hash=sha256:{SHA256}\nb\n"
        report = audit_requirement_pins(text)
        self.assertEqual(report, audit_requirement_pins(text))
        self.assertEqual(report["requirements"][0].to_dict()["hashes"], (f"sha256:{SHA256}",))
        self.assertEqual(
            report["findings"][0].to_dict(),
            PinFinding(2, "b", "unpinned", "b is not pinned to one exact version with ==").to_dict(),
        )


if __name__ == "__main__":
    unittest.main()
