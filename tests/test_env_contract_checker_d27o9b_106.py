import unittest

from repo_ready.env_contract_checker_d27o9b_106 import (
    MASK,
    EnvContractError,
    check_env_contract,
    is_sensitive_name,
    parse_env_example,
)

EXAMPLE = """\
# Application settings
APP_NAME=demo            # plain text, optional default
DATABASE_URL=            # type: url
PORT=8080                # type: int
DEBUG=false              # type: bool
API_TOKEN=               # type: secret
LOG_LEVEL="info"         # optional
"""

GOOD = {
    "DATABASE_URL": "postgres://db.internal:5432/app",
    "PORT": "9000",
    "DEBUG": "yes",
    "API_TOKEN": "tok-live-123abc",
    "APP_NAME": "svc",
}


class TestParse(unittest.TestCase):
    def test_comments_and_blank_lines_are_skipped(self) -> None:
        contract = parse_env_example("# header\n\n   # indented\nA=1\n")
        self.assertEqual(list(contract.variables), ["A"])

    def test_export_prefix_accepted(self) -> None:
        contract = parse_env_example("export A=1\n")
        self.assertEqual(contract.variables["A"].default, "1")

    def test_double_quoted_value_keeps_hash_and_spaces(self) -> None:
        contract = parse_env_example('GREETING="hello # world"\n')
        self.assertEqual(contract.variables["GREETING"].default, "hello # world")

    def test_single_quoted_value(self) -> None:
        contract = parse_env_example("A='x y'  # type: secret\n")
        self.assertEqual(contract.variables["A"].default, "x y")
        self.assertEqual(contract.variables["A"].type, "secret")

    def test_unquoted_hash_without_space_stays_in_value(self) -> None:
        contract = parse_env_example("COLOR=#fff\n")
        self.assertEqual(contract.variables["COLOR"].default, "#fff")

    def test_inline_comment_stripped_from_unquoted_value(self) -> None:
        contract = parse_env_example("PORT=8080   # type: int\n")
        self.assertEqual(contract.variables["PORT"].default, "8080")
        self.assertEqual(contract.variables["PORT"].type, "int")

    def test_each_type_annotation_parsed(self) -> None:
        text = "A=1 # type: int\nB=t # type: bool\nC=u # type: url\nD=s # type: secret\n"
        contract = parse_env_example(text)
        self.assertEqual(
            [contract.variables[k].type for k in "ABCD"], ["int", "bool", "url", "secret"]
        )

    def test_unknown_type_annotation_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "line 1.*unknown type"):
            parse_env_example("A=1 # type: float\n")

    def test_duplicate_key_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "duplicate key A"):
            parse_env_example("A=1\nA=2\n")

    def test_unterminated_quote_rejected_without_echoing_value(self) -> None:
        with self.assertRaises(EnvContractError) as ctx:
            parse_env_example('A="supersecretvalue\n')
        self.assertNotIn("supersecretvalue", str(ctx.exception))

    def test_malformed_line_rejected(self) -> None:
        with self.assertRaisesRegex(EnvContractError, "line 2"):
            parse_env_example("A=1\njust text\n")

    def test_empty_value_is_required_and_nonempty_is_optional(self) -> None:
        contract = parse_env_example(EXAMPLE)
        self.assertTrue(contract.variables["DATABASE_URL"].required)
        self.assertFalse(contract.variables["APP_NAME"].required)
        self.assertFalse(contract.variables["LOG_LEVEL"].required)

    def test_required_annotation_overrides_default(self) -> None:
        contract = parse_env_example("A=x  # required\n")
        self.assertTrue(contract.variables["A"].required)

    def test_secret_detected_by_annotation_or_sensitive_name(self) -> None:
        contract = parse_env_example("A=1 # type: secret\nDB_PASSWORD=\nPLAIN=2\n")
        self.assertTrue(contract.variables["A"].secret)
        self.assertTrue(contract.variables["DB_PASSWORD"].secret)
        self.assertFalse(contract.variables["PLAIN"].secret)


class TestSensitiveName(unittest.TestCase):
    def test_markers_match_case_insensitively(self) -> None:
        for name in ["api_key", "GITHUB_TOKEN", "client_secret", "DB_PASSWD", "AUTH_HEADER"]:
            self.assertTrue(is_sensitive_name(name), name)

    def test_plain_names_not_sensitive(self) -> None:
        self.assertFalse(is_sensitive_name("PORT"))
        self.assertFalse(is_sensitive_name("LOG_LEVEL"))


class TestValidConfig(unittest.TestCase):
    def test_valid_candidate_passes(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), GOOD)
        self.assertTrue(report.ok)
        self.assertEqual(report.findings, ())
        self.assertEqual(report.render(), "env contract: OK")

    def test_optional_keys_may_be_omitted(self) -> None:
        report = check_env_contract(
            parse_env_example(EXAMPLE), {"DATABASE_URL": "https://x.io", "PORT": "1", "API_TOKEN": "t"}
        )
        self.assertTrue(report.ok, report.render())

    def test_empty_optional_value_skips_type_check(self) -> None:
        contract = parse_env_example("PORT=8080 # type: int\n")
        self.assertTrue(check_env_contract(contract, {"PORT": ""}).ok)

    def test_non_string_candidate_values_are_coerced(self) -> None:
        contract = parse_env_example("PORT=1 # type: int\nON=1 # type: bool\n")
        self.assertTrue(check_env_contract(contract, {"PORT": 8080, "ON": True}).ok)

    def test_none_candidate_value_treated_as_absent(self) -> None:
        contract = parse_env_example("A=\n")
        report = check_env_contract(contract, {"A": None})
        self.assertEqual([f.kind for f in report.findings], ["missing_required"])

    def test_report_is_deterministic(self) -> None:
        contract = parse_env_example(EXAMPLE)
        candidate = {"PORT": "x", "ZZZ": "1", "AAA": "2", "DEBUG": "maybe"}
        first = check_env_contract(contract, candidate).render()
        second = check_env_contract(contract, dict(reversed(list(candidate.items())))).render()
        self.assertEqual(first, second)


class TestMissingRequired(unittest.TestCase):
    def test_missing_required_key_reported(self) -> None:
        report = check_env_contract(parse_env_example(EXAMPLE), {"PORT": "1"})
        keys = [(f.kind, f.key) for f in report.findings]
        self.assertIn(("missing_required", "DATABASE_URL"), keys)
        self.assertIn(("missing_required", "API_TOKEN"), keys)
        self.assertFalse(report.ok)

    def test_empty_required_value_counts_as_missing(self) -> None:
        contract = parse_env_example("A=\n")
        report = check_env_contract(contract, {"A": ""})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("missing_required", "A")])

    def test_required_missing_message_is_stable(self) -> None:
        contract = parse_env_example("A=\n")
        finding = check_env_contract(contract, {}).findings[0]
        self.assertEqual(finding.message, "required key is missing or empty")


class TestExtraKeys(unittest.TestCase):
    def test_extra_undocumented_key_reported(self) -> None:
        report = check_env_contract(parse_env_example("A=1\n"), {"A": "1", "NEW_FLAG": "on"})
        self.assertEqual([(f.kind, f.key) for f in report.findings], [("extra_undocumented", "NEW_FLAG")])

    def test_extra_value_not_echoed(self) -> None:
        report = check_env_contract(parse_env_example("A=1\n"), {"A": "1", "NEW_FLAG": "visible-value-xyz"})
        self.assertNotIn("visible-value-xyz", report.render())

    def test_extra_sensitive_key_value_masked(self) -> None:
        report = check_env_contract(parse_env_example("A=1\n"), {"A": "1", "STRAY_PASSWORD": "pw-stray-9981"})
        self.assertEqual([f.kind for f in report.findings], ["extra_undocumented"])
        self.assertNotIn("pw-stray-9981", report.render())
        self.assertIn("masked", report.findings[0].message)

    def test_findings_sorted_by_kind_then_key(self) -> None:
        contract = parse_env_example("B=\nA=\nPORT=1 # type: int\n")
        report = check_env_contract(contract, {"PORT": "x", "Z": "1", "Y": "1"})
        self.assertEqual(
            [(f.kind, f.key) for f in report.findings],
            [
                ("missing_required", "A"),
                ("missing_required", "B"),
                ("extra_undocumented", "Y"),
                ("extra_undocumented", "Z"),
                ("type_mismatch", "PORT"),
            ],
        )


class TestTypeErrors(unittest.TestCase):
    def _kinds(self, example: str, candidate: dict) -> list[str]:
        report = check_env_contract(parse_env_example(example), candidate)
        return [f.kind for f in report.findings]

    def test_int_rejects_text(self) -> None:
        self.assertEqual(self._kinds("PORT=1 # type: int\n", {"PORT": "eighty"}), ["type_mismatch"])

    def test_int_rejects_float(self) -> None:
        self.assertEqual(self._kinds("PORT=1 # type: int\n", {"PORT": "1.5"}), ["type_mismatch"])

    def test_int_accepts_signed(self) -> None:
        self.assertEqual(self._kinds("PORT=1 # type: int\n", {"PORT": "-3"}), [])

    def test_bool_rejects_unknown_word(self) -> None:
        self.assertEqual(self._kinds("DEBUG=false # type: bool\n", {"DEBUG": "maybe"}), ["type_mismatch"])

    def test_bool_accepts_all_words_case_insensitive(self) -> None:
        for word in ["true", "FALSE", "1", "0", "Yes", "no", "ON", "off"]:
            self.assertEqual(self._kinds("DEBUG=false # type: bool\n", {"DEBUG": word}), [], word)

    def test_url_requires_scheme_and_host(self) -> None:
        self.assertEqual(self._kinds("U=x # type: url\n", {"U": "just-a-word"}), ["type_mismatch"])
        self.assertEqual(self._kinds("U=x # type: url\n", {"U": "https://"}), ["type_mismatch"])

    def test_url_accepts_valid(self) -> None:
        self.assertEqual(self._kinds("U=x # type: url\n", {"U": "https://example.com/a?b=1"}), [])

    def test_secret_type_rejects_whitespace_only(self) -> None:
        self.assertEqual(self._kinds("S=x # type: secret\n", {"S": "   "}), ["type_mismatch"])
        self.assertEqual(self._kinds("S=x # type: secret\n", {"S": "tok"}), [])

    def test_untyped_key_accepts_any_text(self) -> None:
        self.assertEqual(self._kinds("NAME=x\n", {"NAME": "anything at all"}), [])

    def test_type_mismatch_message_names_expected_type(self) -> None:
        report = check_env_contract(parse_env_example("PORT=1 # type: int\n"), {"PORT": "eighty"})
        self.assertIn("type int", report.findings[0].message)
        self.assertIn("'eighty'", report.findings[0].message)

    def test_type_mismatch_on_sensitive_key_masks_value(self) -> None:
        contract = parse_env_example("DB_PASSWORD=1 # type: int\n")
        report = check_env_contract(contract, {"DB_PASSWORD": "hunter-two-pass"})
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])
        self.assertNotIn("hunter-two-pass", report.render())
        self.assertIn(MASK, report.findings[0].message)

    def test_type_mismatch_on_secret_annotation_masks_value(self) -> None:
        contract = parse_env_example("K=1 # type: secret\n")
        report = check_env_contract(contract, {"K": "  "})
        self.assertIn(MASK, report.findings[0].message)
        self.assertNotIn("'  '", report.findings[0].message)


class TestSecretMasking(unittest.TestCase):
    SECRET_EXAMPLE = "API_TOKEN=          # type: secret\nDB_PASSWORD=   # optional\nPORT=1 # type: int\n"

    def test_blank_secret_is_reported_without_echo(self) -> None:
        contract = parse_env_example("API_TOKEN=  # type: secret\n")
        report = check_env_contract(contract, {"API_TOKEN": "   "})
        self.assertEqual([f.kind for f in report.findings], ["type_mismatch"])
        self.assertNotIn("'   '", report.render())
        self.assertIn(MASK, report.render())

    def test_sensitive_named_wrong_type_never_leaks(self) -> None:
        contract = parse_env_example("AUTH_PORT=1 # type: int\n")
        report = check_env_contract(contract, {"AUTH_PORT": "zzleak-7741"})
        self.assertNotIn("zzleak-7741", report.render())
        for finding in report.findings:
            self.assertNotIn("zzleak-7741", finding.message)

    def test_secret_value_absent_from_all_findings_and_render(self) -> None:
        contract = parse_env_example(self.SECRET_EXAMPLE)
        candidate = {"DB_PASSWORD": "pw-raw-88317", "API_TOKEN": "", "PORT": "abc-raw", "EXTRA_SECRET": "ex-raw-4421"}
        report = check_env_contract(contract, candidate)
        rendered = report.render()
        for raw in ["pw-raw-88317", "ex-raw-4421"]:
            self.assertNotIn(raw, rendered)
            for finding in report.findings:
                self.assertNotIn(raw, finding.key + finding.message)
        self.assertIn("abc-raw", rendered)  # non-sensitive value may be shown

    def test_masking_constant_used_for_secret_type_mismatch(self) -> None:
        contract = parse_env_example("S=x # type: secret\n")
        report = check_env_contract(contract, {"S": "  \t"})
        self.assertEqual(report.findings[0].kind, "type_mismatch")
        self.assertIn(MASK, report.findings[0].message)

    def test_render_lists_every_problem(self) -> None:
        contract = parse_env_example("A=\nPORT=1 # type: int\n")
        text = check_env_contract(contract, {"PORT": "x", "EXTRA": "y"}).render()
        self.assertTrue(text.startswith("env contract: 3 problem(s)"))
        self.assertIn("- [missing_required] A:", text)
        self.assertIn("- [type_mismatch] PORT:", text)
        self.assertIn("- [extra_undocumented] EXTRA:", text)


if __name__ == "__main__":
    unittest.main()
