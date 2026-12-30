import copy
import json
import unittest

from repo_ready.d30b_log_redact_068 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    RULES,
    LogRedactError,
    RedactionReport,
    redact_json_line,
    redact_json_lines,
    redact_record,
    redact_text,
)

# Credential-shaped values are assembled at run time so no literal token
# appears in the source.
SK_TOKEN = "sk" + "-" + "a1B2c3D4e5F6g7H8i9J0"
GHP_TOKEN = "gh" + "p_" + "a" * 36
XOXB_TOKEN = "xox" + "b-" + "1" * 12
AKIA_TOKEN = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


class TestRedactTextHappyPaths(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        out, report = redact_text("Authorization: Bearer abcdefgh.ijk-LMN_123")
        self.assertEqual(out, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(report.count("bearer_token"), 1)

    def test_bearer_scheme_is_case_insensitive(self) -> None:
        out, _ = redact_text("auth: bearer abcdefghijkl")
        self.assertEqual(out, f"auth: bearer {REDACTED}")

    def test_bearer_token_redacted_with_multiple_spaces(self) -> None:
        out, _ = redact_text("Bearer    abcdefghijkl")
        self.assertEqual(out, f"Bearer    {REDACTED}")

    def test_password_assignment_with_equals(self) -> None:
        out, report = redact_text("password=hunter2 next=ok")
        self.assertEqual(out, f"password={REDACTED} next=ok")
        self.assertEqual(report.count("credential_assignment"), 1)

    def test_api_key_assignment_with_colon_and_quotes(self) -> None:
        out, _ = redact_text('api_key: "zzzz9999" done')
        self.assertEqual(out, f'api_key: "{REDACTED}" done')

    def test_api_key_variants_are_matched(self) -> None:
        for key in ("apikey", "api-key", "api_key", "x-api-key", "X_API_KEY"):
            with self.subTest(key=key):
                out, _ = redact_text(f"{key}=abc123")
                self.assertEqual(out, f"{key}={REDACTED}")

    def test_token_and_secret_assignments(self) -> None:
        out, report = redact_text("access_token=aaa refresh-token: bbb client_secret=ccc secret=ddd")
        self.assertEqual(
            out,
            f"access_token={REDACTED} refresh-token: {REDACTED} client_secret={REDACTED} secret={REDACTED}",
        )
        self.assertEqual(report.count("credential_assignment"), 4)

    def test_key_with_underscore_prefix_is_still_matched(self) -> None:
        out, _ = redact_text("my_api_key=abc")
        self.assertEqual(out, f"my_api_key={REDACTED}")

    def test_assignment_value_stops_at_separator(self) -> None:
        out, _ = redact_text("password=abc&user=bob")
        self.assertEqual(out, f"password={REDACTED}&user=bob")

    def test_sk_token_shape_is_redacted(self) -> None:
        out, report = redact_text(f"key {SK_TOKEN} end")
        self.assertEqual(out, f"key {REDACTED} end")
        self.assertEqual(report.count("token_shape"), 1)

    def test_github_token_shape_is_redacted(self) -> None:
        out, _ = redact_text(f"token used: {GHP_TOKEN}")
        self.assertNotIn(GHP_TOKEN, out)

    def test_slack_token_shape_is_redacted(self) -> None:
        out, _ = redact_text(f"slack {XOXB_TOKEN}!")
        self.assertEqual(out, f"slack {REDACTED}!")

    def test_aws_access_key_id_is_redacted(self) -> None:
        out, _ = redact_text(f"id={AKIA_TOKEN}")
        self.assertNotIn(AKIA_TOKEN, out)

    def test_email_is_redacted(self) -> None:
        out, report = redact_text("contact first.last+tag@example.co.uk now")
        self.assertEqual(out, f"contact {REDACTED_EMAIL} now")
        self.assertEqual(report.count("email"), 1)

    def test_multiple_emails_and_rules_in_one_string(self) -> None:
        out, report = redact_text("a@b.io, c@d.org, Bearer abcdefghijkl")
        self.assertEqual(out, f"[EMAIL], [EMAIL], Bearer {REDACTED}")
        self.assertEqual(report.count("email"), 2)
        self.assertEqual(report.total, 3)

    def test_credential_containing_email_is_redacted_once_as_credential(self) -> None:
        out, report = redact_text("password=user@example.com")
        self.assertEqual(out, f"password={REDACTED}")
        self.assertEqual(report.count("email"), 0)
        self.assertEqual(report.count("credential_assignment"), 1)

    def test_redaction_is_idempotent(self) -> None:
        once, _ = redact_text(f"Bearer abcdefghijkl password=x {SK_TOKEN} a@b.io")
        twice, report = redact_text(once)
        self.assertEqual(once, twice)
        self.assertEqual(report.total, 0)

    def test_redaction_is_deterministic(self) -> None:
        text = f"password=p1 {GHP_TOKEN} x@y.io"
        self.assertEqual(redact_text(text), redact_text(text))


class TestRedactTextEdgeCases(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), ("", RedactionReport()))

    def test_text_without_secrets_is_unchanged(self) -> None:
        out, report = redact_text("plain message with numbers 123")
        self.assertEqual(out, "plain message with numbers 123")
        self.assertEqual(report.total, 0)
        self.assertEqual(report.counts, ())

    def test_bearer_boundary_seven_chars_not_redacted(self) -> None:
        out, _ = redact_text("Bearer abcdefg")
        self.assertEqual(out, "Bearer abcdefg")

    def test_bearer_boundary_eight_chars_redacted(self) -> None:
        out, _ = redact_text("Bearer abcdefgh")
        self.assertEqual(out, f"Bearer {REDACTED}")

    def test_word_bearer_inside_other_word_not_matched(self) -> None:
        out, _ = redact_text("nobearer abcdefghijkl")
        self.assertEqual(out, "nobearer abcdefghijkl")

    def test_sk_token_boundary_fifteen_suffix_chars_not_redacted(self) -> None:
        text = "sk" + "-" + "a" * 15
        out, _ = redact_text(text)
        self.assertEqual(out, text)

    def test_sk_token_boundary_sixteen_suffix_chars_redacted(self) -> None:
        out, _ = redact_text("sk" + "-" + "a" * 16)
        self.assertEqual(out, REDACTED)

    def test_token_shape_inside_word_not_matched(self) -> None:
        text = "x" + SK_TOKEN
        out, _ = redact_text(text)
        self.assertEqual(out, text)

    def test_email_like_text_without_tld_not_matched(self) -> None:
        out, _ = redact_text("user@localhost")
        self.assertEqual(out, "user@localhost")

    def test_password_word_without_separator_not_matched(self) -> None:
        out, _ = redact_text("password reset requested")
        self.assertEqual(out, "password reset requested")

    def test_already_redacted_values_not_counted_again(self) -> None:
        out, report = redact_text(f"password={REDACTED}")
        self.assertEqual(out, f"password={REDACTED}")
        self.assertEqual(report.total, 0)

    def test_report_counts_are_sorted_by_rule_name(self) -> None:
        _, report = redact_text(f"a@b.io password=x Bearer abcdefghijkl {SK_TOKEN}")
        names = [name for name, _ in report.counts]
        self.assertEqual(names, sorted(names))
        self.assertEqual(names, ["bearer_token", "credential_assignment", "email", "token_shape"])

    def test_rule_names_are_exposed(self) -> None:
        self.assertEqual(
            [rule.name for rule in RULES],
            ["token_shape", "bearer_token", "credential_assignment", "email"],
        )


class TestRedactRecord(unittest.TestCase):
    def test_sensitive_keys_are_replaced_regardless_of_value_type(self) -> None:
        record = {"password": "p", "api_key": 12345, "Authorization": "Basic x", "token": {"a": 1}}
        out, report = redact_record(record)
        self.assertEqual(out, {"password": REDACTED, "api_key": REDACTED, "Authorization": REDACTED, "token": REDACTED})
        self.assertEqual(report.count("sensitive_key"), 4)

    def test_sensitive_key_matching_ignores_case_and_dashes(self) -> None:
        out, _ = redact_record({"X-API-Key": "v", "Client-Secret": "w"})
        self.assertEqual(out, {"X-API-Key": REDACTED, "Client-Secret": REDACTED})

    def test_non_sensitive_keys_keep_values(self) -> None:
        out, report = redact_record({"message": "ok", "count": 3})
        self.assertEqual(out, {"message": "ok", "count": 3})
        self.assertEqual(report.total, 0)

    def test_nested_strings_are_redacted(self) -> None:
        record = {"msg": "mail a@b.io", "items": ["Bearer abcdefghijkl", {"deep": f"{SK_TOKEN}"}]}
        out, report = redact_record(record)
        self.assertEqual(
            out,
            {"msg": f"mail {REDACTED_EMAIL}", "items": [f"Bearer {REDACTED}", {"deep": REDACTED}]},
        )
        self.assertEqual(report.total, 3)

    def test_tuples_become_lists(self) -> None:
        out, _ = redact_record({"t": ("a@b.io", 1)})
        self.assertEqual(out, {"t": [REDACTED_EMAIL, 1]})

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"n": None, "b": True, "i": -7, "f": 1.5}
        out, report = redact_record(record)
        self.assertEqual(out, record)
        self.assertIs(out["b"], True)
        self.assertEqual(report.total, 0)

    def test_input_is_not_modified(self) -> None:
        record = {"password": "p", "nested": {"msg": "a@b.io"}}
        snapshot = copy.deepcopy(record)
        redact_record(record)
        self.assertEqual(record, snapshot)

    def test_empty_record_returns_empty(self) -> None:
        out, report = redact_record({})
        self.assertEqual(out, {})
        self.assertEqual(report.total, 0)

    def test_key_order_is_preserved(self) -> None:
        out, _ = redact_record({"z": 1, "a": 2, "m": 3})
        self.assertEqual(list(out), ["z", "a", "m"])

    def test_nesting_at_max_depth_is_accepted(self) -> None:
        value: object = "ok"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        out, _ = redact_record({"v": value})
        self.assertIsNotNone(out)

    def test_nesting_beyond_max_depth_raises(self) -> None:
        value: object = "ok"
        for _ in range(MAX_DEPTH + 5):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"v": value})

    def test_self_referencing_record_raises_log_redact_error(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_non_finite_float_raises(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"v": bad})

    def test_huge_int_is_passed_through(self) -> None:
        big = 10**400
        out, _ = redact_record({"v": big})
        self.assertEqual(out, {"v": big})

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in ([("a", 1)], "text", None, 3, ["password=x"]):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_raises_type_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object()):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_record({"v": bad})

    def test_list_holding_list_is_accepted(self) -> None:
        out, _ = redact_record({"v": [[1, 2], []]})
        self.assertEqual(out, {"v": [[1, 2], []]})


class TestRedactJsonLine(unittest.TestCase):
    def test_output_is_compact_sorted_and_redacted(self) -> None:
        line = '{"b": 1, "a": {"Password": "x", "msg": "mail a@b.io"}}'
        out, report = redact_json_line(line)
        self.assertEqual(out, '{"a":{"Password":"[REDACTED]","msg":"mail [EMAIL]"},"b":1}')
        self.assertEqual(report.count("sensitive_key"), 1)
        self.assertEqual(report.count("email"), 1)

    def test_output_is_stable_for_equal_input(self) -> None:
        line = '{"z": 1, "a": 2}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_output_is_valid_json_with_same_non_secret_content(self) -> None:
        out, _ = redact_json_line('{"level": "info", "n": 2.5, "ok": true, "x": null}')
        self.assertEqual(json.loads(out), {"level": "info", "n": 2.5, "ok": True, "x": None})

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), ("{}", RedactionReport()))

    def test_empty_string_is_invalid_json(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line("")

    def test_malformed_json_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"a": ')

    def test_non_object_json_raises_log_redact_error(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(line=bad):
                with self.assertRaises(LogRedactError):
                    redact_json_line(bad)

    def test_nan_literal_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": NaN}')

    def test_huge_integer_literal_raises_log_redact_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_line('{"v": ' + "9" * 5000 + "}")

    def test_deep_nesting_raises_log_redact_error(self) -> None:
        line = '{"v": ' + "[" * (MAX_DEPTH + 10) + "]" * (MAX_DEPTH + 10) + "}"
        with self.assertRaises(LogRedactError):
            redact_json_line(line)

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (b'{"a": 1}', None, {"a": 1}, 1):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_error_is_value_error_subclass(self) -> None:
        self.assertTrue(issubclass(LogRedactError, ValueError))


class TestRedactJsonLines(unittest.TestCase):
    def test_records_are_redacted_in_input_order(self) -> None:
        text = '{"n": 1, "a": "x@y.io"}\n{"n": 2, "password": "p"}\n'
        records, report = redact_json_lines(text)
        self.assertEqual(
            records,
            ('{"a":"[EMAIL]","n":1}', '{"n":2,"password":"[REDACTED]"}'),
        )
        self.assertEqual(report.count("email"), 1)
        self.assertEqual(report.count("sensitive_key"), 1)

    def test_blank_and_whitespace_lines_are_skipped(self) -> None:
        records, _ = redact_json_lines('\n   \n{"a": 1}\n\t\n')
        self.assertEqual(records, ('{"a":1}',))

    def test_empty_text_returns_no_records(self) -> None:
        records, report = redact_json_lines("")
        self.assertEqual(records, ())
        self.assertEqual(report.total, 0)

    def test_report_totals_are_summed_across_lines(self) -> None:
        text = f'{{"t": "{SK_TOKEN}"}}\n{{"t": "{GHP_TOKEN}"}}\n'
        _, report = redact_json_lines(text)
        self.assertEqual(report.count("token_shape"), 2)
        self.assertEqual(report.total, 2)

    def test_malformed_line_error_names_line_number(self) -> None:
        text = '{"a": 1}\n\n{"b": \n'
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_lines(text)
        self.assertIn("line 3", str(ctx.exception))

    def test_non_object_line_raises(self) -> None:
        with self.assertRaises(LogRedactError) as ctx:
            redact_json_lines('{"a": 1}\n[1]\n')
        self.assertIn("line 2", str(ctx.exception))

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (["{}"], b"{}", None):
            with self.subTest(value=type(bad).__name__):
                with self.assertRaises(TypeError):
                    redact_json_lines(bad)  # type: ignore[arg-type]


class TestRedactionReport(unittest.TestCase):
    def test_default_report_is_empty(self) -> None:
        report = RedactionReport()
        self.assertEqual(report.total, 0)
        self.assertEqual(report.count("email"), 0)

    def test_report_is_immutable(self) -> None:
        report = RedactionReport(counts=(("email", 1),))
        with self.assertRaises(AttributeError):
            report.counts = ()  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
