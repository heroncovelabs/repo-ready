import unittest

from repo_ready.requirements_pin_auditor_m23p1 import (
    RULES,
    ParsedRequirement,
    PinFinding,
    auditRequirementsPins,
    parseRequirementLine,
)

HASH_A = "sha256:" + "ab" * 32
HASH_B = "sha256:" + "cd" * 32


def _rules(result: dict) -> list[tuple[int, str]]:
    return [(f.line, f.rule) for f in result["findings"]]


class TestParseRequirementLine(unittest.TestCase):
    def test_exact_pin(self) -> None:
        parsed = parseRequirementLine("requests==2.31.0")
        self.assertEqual(
            parsed,
            ParsedRequirement("requests", (), (("==", "2.31.0"),), "", (), False),
        )
        self.assertTrue(parsed.is_exact_pin())

    def test_triple_equals_is_not_exact_pin(self) -> None:
        parsed = parseRequirementLine("a===1.0")
        self.assertEqual(parsed.specifiers, (("===", "1.0"),))
        self.assertFalse(parsed.is_exact_pin())

    def test_range_specifier(self) -> None:
        parsed = parseRequirementLine("django>=4.2")
        self.assertEqual(parsed.name, "django")
        self.assertEqual(parsed.specifiers, ((">=", "4.2"),))
        self.assertFalse(parsed.is_exact_pin())

    def test_multiple_clauses(self) -> None:
        parsed = parseRequirementLine("z==1.0,<2")
        self.assertEqual(parsed.specifiers, (("==", "1.0"), ("<", "2")))
        self.assertFalse(parsed.is_exact_pin())

    def test_no_specifier(self) -> None:
        parsed = parseRequirementLine("flask")
        self.assertEqual(parsed.specifiers, ())
        self.assertFalse(parsed.is_exact_pin())

    def test_extras_are_parsed(self) -> None:
        parsed = parseRequirementLine("requests[security, socks]==2.31.0")
        self.assertEqual(parsed.name, "requests")
        self.assertEqual(parsed.extras, ("security", "socks"))
        self.assertTrue(parsed.is_exact_pin())

    def test_marker_is_kept(self) -> None:
        parsed = parseRequirementLine("colorama==0.4.6 ; sys_platform == 'win32'")
        self.assertEqual(parsed.marker, "sys_platform == 'win32'")
        self.assertEqual(parsed.specifiers, (("==", "0.4.6"),))

    def test_hashes_are_collected_in_order(self) -> None:
        parsed = parseRequirementLine(f"flask==1.0 --hash={HASH_A} --hash {HASH_B}")
        self.assertEqual(parsed.hashes, (HASH_A, HASH_B))
        self.assertEqual(parsed.name, "flask")

    def test_inline_comment_is_removed(self) -> None:
        parsed = parseRequirementLine("flask==1.0  # pinned for CI")
        self.assertEqual(parsed.specifiers, (("==", "1.0"),))

    def test_direct_reference(self) -> None:
        parsed = parseRequirementLine("pkg @ https://example.com/pkg-1.0.tar.gz")
        self.assertEqual(parsed.name, "pkg")
        self.assertTrue(parsed.direct)
        self.assertFalse(parsed.is_exact_pin())

    def test_blank_comment_and_option_lines_yield_none(self) -> None:
        for line in ["", "   ", "# comment", "-r base.txt", "--index-url https://x", "-e ./pkg"]:
            self.assertIsNone(parseRequirementLine(line), line)

    def test_wildcard_is_not_exact_pin(self) -> None:
        parsed = parseRequirementLine("y==1.*")
        self.assertEqual(parsed.specifiers, (("==", "1.*"),))
        self.assertFalse(parsed.is_exact_pin())

    def test_invalid_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("!bad==1.0")

    def test_malformed_specifier_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("foo bar==1")

    def test_empty_clause_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("foo==1.0,")

    def test_malformed_extras_raise(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("requests[security==1.0")

    def test_empty_marker_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("flask==1.0;")

    def test_marker_without_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("; python_version < '3'")

    def test_short_digest_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("flask==1.0 --hash=sha256:abc")

    def test_unknown_algorithm_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("flask==1.0 --hash=sha1:" + "a" * 40)

    def test_non_hex_digest_raises(self) -> None:
        with self.assertRaises(ValueError):
            parseRequirementLine("flask==1.0 --hash=sha256:" + "z" * 64)

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            parseRequirementLine(None)  # type: ignore[arg-type]


class TestAuditRequirementsPins(unittest.TestCase):
    def test_exact_pins_pass(self) -> None:
        text = f"requests==2.31.0\nflask==3.0.0 --hash={HASH_A}\n"
        result = auditRequirementsPins(text)
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"requirements": 2, "pinned": 2, "hashed": 1, "findings": 0, "ok": True},
        )

    def test_empty_text(self) -> None:
        result = auditRequirementsPins("")
        self.assertEqual(result["findings"], [])
        self.assertEqual(
            result["summary"],
            {"requirements": 0, "pinned": 0, "hashed": 0, "findings": 0, "ok": True},
        )

    def test_comments_and_options_are_not_requirements(self) -> None:
        text = "# top\n\n-r base.txt\n--index-url https://example.com\n"
        result = auditRequirementsPins(text)
        self.assertEqual(result["summary"]["requirements"], 0)
        self.assertTrue(result["summary"]["ok"])

    def test_unpinned_name(self) -> None:
        finding = auditRequirementsPins("flask\n")["findings"][0]
        self.assertIsInstance(finding, PinFinding)
        self.assertEqual((finding.line, finding.rule, finding.severity), (1, "unpinned", "error"))
        self.assertEqual(finding.requirement, "flask")
        self.assertEqual(finding.message, "flask has no version specifier")

    def test_range_specifiers_are_unpinned(self) -> None:
        text = "django>=4.2\nx~=1.4\nz==1.0,<2\nw===1.0\n"
        result = auditRequirementsPins(text)
        self.assertEqual(
            _rules(result),
            [(1, "unpinned_specifier"), (2, "unpinned_specifier"), (3, "unpinned_specifier"), (4, "unpinned_specifier")],
        )
        self.assertEqual(result["findings"][0].message, "django uses the range specifier '>=4.2', not ==")
        self.assertFalse(result["summary"]["ok"])

    def test_wildcard_pin(self) -> None:
        result = auditRequirementsPins("y==1.*\n")
        self.assertEqual(_rules(result), [(1, "wildcard_pin")])
        self.assertEqual(result["findings"][0].message, "y pins the wildcard version ==1.*")
        self.assertEqual(result["summary"]["pinned"], 0)

    def test_direct_reference(self) -> None:
        result = auditRequirementsPins("pkg @ https://example.com/pkg.tar.gz\n./local/path\n")
        self.assertEqual(_rules(result), [(1, "direct_reference"), (2, "direct_reference")])
        self.assertEqual(result["summary"]["requirements"], 2)
        self.assertEqual(result["summary"]["pinned"], 0)

    def test_invalid_line_is_reported_not_raised(self) -> None:
        result = auditRequirementsPins("flask==1.0\n!bad==1.0\n")
        finding = result["findings"][0]
        self.assertEqual((finding.line, finding.rule), (2, "invalid_requirement"))
        self.assertEqual(finding.requirement, "!bad==1.0")
        self.assertEqual(result["summary"]["requirements"], 2)
        self.assertEqual(result["summary"]["pinned"], 1)

    def test_malformed_hash_is_invalid_requirement(self) -> None:
        result = auditRequirementsPins("flask==1.0 --hash=sha256:abc\n")
        self.assertEqual(_rules(result), [(1, "invalid_requirement")])
        self.assertIn("malformed --hash digest", result["findings"][0].message)

    def test_hashes_optional_by_default(self) -> None:
        result = auditRequirementsPins("flask==1.0\n")
        self.assertTrue(result["summary"]["ok"])
        self.assertEqual(result["summary"]["hashed"], 0)

    def test_require_hashes_flags_unhashed_pins(self) -> None:
        text = f"flask==1.0\nrequests==2.31.0 --hash={HASH_A}\n"
        result = auditRequirementsPins(text, requireHashes=True)
        self.assertEqual(_rules(result), [(1, "missing_hash")])
        self.assertEqual(result["findings"][0].message, "flask==1.0 has no --hash digest")
        self.assertEqual(result["summary"]["pinned"], 2)
        self.assertEqual(result["summary"]["hashed"], 1)

    def test_require_hashes_does_not_flag_unpinned_twice(self) -> None:
        result = auditRequirementsPins("flask\n", requireHashes=True)
        self.assertEqual(_rules(result), [(1, "unpinned")])

    def test_continuation_lines_are_joined(self) -> None:
        text = f"flask==1.0 \\\n    --hash={HASH_A}\n"
        result = auditRequirementsPins(text, requireHashes=True)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["summary"]["requirements"], 1)
        self.assertEqual(result["summary"]["hashed"], 1)

    def test_continuation_finding_reports_first_line(self) -> None:
        result = auditRequirementsPins("requests>=2 \\\n  --hash=" + HASH_A + "\n")
        self.assertEqual(_rules(result), [(1, "unpinned_specifier")])

    def test_findings_sorted_by_line_then_rule(self) -> None:
        text = "flask\ny==1.*\nx~=1.0\n"
        result = auditRequirementsPins(text)
        self.assertEqual(_rules(result), [(1, "unpinned"), (2, "wildcard_pin"), (3, "unpinned_specifier")])
        self.assertEqual(result["summary"]["findings"], 3)

    def test_output_is_deterministic(self) -> None:
        text = "b>=1\na\nc==1.*\n"
        self.assertEqual(auditRequirementsPins(text), auditRequirementsPins(text))

    def test_finding_to_dict(self) -> None:
        finding = auditRequirementsPins("flask\n")["findings"][0]
        self.assertEqual(
            finding.to_dict(),
            {
                "line": 1,
                "requirement": "flask",
                "rule": "unpinned",
                "severity": "error",
                "message": "flask has no version specifier",
            },
        )

    def test_rules_constant(self) -> None:
        self.assertEqual(
            RULES,
            (
                "unpinned",
                "unpinned_specifier",
                "wildcard_pin",
                "direct_reference",
                "invalid_requirement",
                "missing_hash",
            ),
        )

    def test_rejects_non_string(self) -> None:
        with self.assertRaises(TypeError):
            auditRequirementsPins(None)  # type: ignore[arg-type]

    def test_rejects_non_bool_require_hashes(self) -> None:
        with self.assertRaises(TypeError):
            auditRequirementsPins("flask==1.0\n", requireHashes="yes")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
