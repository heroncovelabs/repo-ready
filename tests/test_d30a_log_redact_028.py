import json
import unittest
from dataclasses import FrozenInstanceError

from repo_ready.d30a_log_redact_028 import (
    MAX_DEPTH,
    REDACTED,
    RedactedRecord,
    RedactionReport,
    redact_json_line,
    redact_log_record,
    redact_text,
)

AKIA = "AKIA" + "A" * 16
GHP = "ghp_" + "a" * 36
XOXB = "xoxb-" + "1" * 12
SK = "sk-" + "b" * 20


class TestRedactText(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12 ms"), "request finished in 12 ms")

    def test_bearer_token_is_redacted_keeping_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer abc.def-ghi=="), f"Authorization: Bearer {REDACTED}")

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer xyz"), f"Bearer {REDACTED}")

    def test_bearer_without_token_is_unchanged(self) -> None:
        self.assertEqual(redact_text("Bearer"), "Bearer")

    def test_aws_access_key_id_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key={AKIA}").count(AKIA), 0)

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"token {GHP} used"), f"token {REDACTED} used")

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"slack {XOXB}"), f"slack {REDACTED}")

    def test_sk_api_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"use {SK} now"), f"use {REDACTED} now")

    def test_short_sk_word_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_token_shape_inside_word_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("task-" + "b" * 20), "task-" + "b" * 20)

    def test_url_password_is_redacted_keeping_user_and_host(self) -> None:
        self.assertEqual(
            redact_text("connect https://alice:hunter2@db.example.org/x"),
            f"connect https://alice:{REDACTED}@db.example.org/x",
        )

    def test_url_without_password_is_unchanged(self) -> None:
        self.assertEqual(redact_text("see https://example.org/path"), "see https://example.org/path")

    def test_key_value_secret_is_redacted(self) -> None:
        self.assertEqual(redact_text("password=hunter2 user=bob"), f"password={REDACTED} user=bob")

    def test_quoted_key_value_keeps_quotes(self) -> None:
        self.assertEqual(redact_text('{"api_key": "abc123"}'), f'{{"api_key": "{REDACTED}"}}')

    def test_prefixed_key_name_is_matched(self) -> None:
        self.assertEqual(redact_text("db_password: s3cret"), f"db_password: {REDACTED}")

    def test_key_value_with_placeholder_already_redacted_is_not_counted(self) -> None:
        self.assertEqual(redact_text(f"secret={REDACTED}"), f"secret={REDACTED}")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail bob.smith+x@mail.example.com now"), f"mail {REDACTED} now")

    def test_email_without_tld_is_unchanged(self) -> None:
        self.assertEqual(redact_text("user@localhost"), "user@localhost")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text(f"Bearer abc password=x bob@example.com {AKIA}")
        self.assertEqual(redact_text(once), once)

    def test_redaction_is_deterministic(self) -> None:
        text = f"a@b.co {SK} Bearer t password=p"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_non_str_text_raises_type_error(self) -> None:
        for bad in (None, b"bytes", 42, ["list"], {"k": "v"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_text(bad)  # type: ignore[arg-type]


class TestRedactLogRecord(unittest.TestCase):
    def test_returns_redacted_record_with_copy(self) -> None:
        source = {"msg": "ok"}
        result = redact_log_record(source)
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.record, {"msg": "ok"})
        self.assertIsNot(result.record, source)

    def test_empty_record_has_empty_report(self) -> None:
        result = redact_log_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.report, RedactionReport())
        self.assertEqual(result.report.total, 0)

    def test_secret_field_value_is_replaced_whatever_its_type(self) -> None:
        result = redact_log_record({"password": 12345, "api_key": ["a", "b"], "Token": {"x": 1}})
        self.assertEqual(result.record, {"password": REDACTED, "api_key": REDACTED, "Token": REDACTED})
        self.assertEqual(result.report.count("secret-field"), 3)

    def test_null_secret_field_stays_null(self) -> None:
        result = redact_log_record({"password": None})
        self.assertEqual(result.record, {"password": None})
        self.assertEqual(result.report.total, 0)

    def test_secret_field_match_ignores_case_and_separators(self) -> None:
        result = redact_log_record({"Client-Secret": "x", "ACCESS_KEY": "y", "private.key": "z", "user": "bob"})
        self.assertEqual(result.record["Client-Secret"], REDACTED)
        self.assertEqual(result.record["ACCESS_KEY"], REDACTED)
        self.assertEqual(result.record["private.key"], REDACTED)
        self.assertEqual(result.record["user"], "bob")

    def test_string_values_are_text_redacted(self) -> None:
        result = redact_log_record({"msg": f"hdr Bearer abc from bob@example.com {GHP}"})
        self.assertEqual(result.record["msg"], f"hdr Bearer {REDACTED} from {REDACTED} {REDACTED}")
        self.assertEqual(result.report.count("bearer-token"), 1)
        self.assertEqual(result.report.count("email-address"), 1)
        self.assertEqual(result.report.count("github-token"), 1)

    def test_nested_mapping_and_list_are_walked(self) -> None:
        result = redact_log_record({"outer": {"inner": [{"url": "https://u:pw@h.io"}, "bob@example.com"]}})
        self.assertEqual(
            result.record,
            {"outer": {"inner": [{"url": f"https://u:{REDACTED}@h.io"}, REDACTED]}},
        )

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_log_record({"t": (1, "x")}).record, {"t": [1, "x"]})

    def test_scalars_pass_through(self) -> None:
        record = {"i": 0, "neg": -7, "big": 10**30, "f": 1.5, "b": False, "n": None, "t": True}
        result = redact_log_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.report.total, 0)

    def test_output_keys_are_sorted(self) -> None:
        result = redact_log_record({"zeta": 1, "alpha": 2, "mid": {"b": 1, "a": 2}})
        self.assertEqual(list(result.record), ["alpha", "mid", "zeta"])
        self.assertEqual(list(result.record["mid"]), ["a", "b"])

    def test_report_counts_are_sorted_by_rule_name(self) -> None:
        result = redact_log_record({"a": "bob@example.com", "password": "x", "b": f"Bearer t {SK}"})
        names = [name for name, _ in result.report.counts]
        self.assertEqual(names, sorted(names))
        self.assertEqual(result.report.total, 4)

    def test_already_redacted_values_are_not_recounted(self) -> None:
        result = redact_log_record({"msg": f"password={REDACTED}"})
        self.assertEqual(result.report.total, 0)

    def test_report_is_frozen(self) -> None:
        result = redact_log_record({})
        with self.assertRaises(FrozenInstanceError):
            result.report.counts = ()  # type: ignore[misc]

    def test_non_mapping_record_raises_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_log_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_raises_type_error(self) -> None:
        for bad in ({1: "x"}, {None: "x"}, {("a",): "x"}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_log_record(bad)  # type: ignore[arg-type]

    def test_nested_non_str_key_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            redact_log_record({"outer": {2: "x"}})

    def test_unsupported_value_types_raise_type_error(self) -> None:
        for bad in (set(), {1}, b"bytes", object(), lambda: 1, [[1, {2}]]):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_log_record({"v": bad})  # type: ignore[dict-item]

    def test_list_holding_list_is_handled_without_hashing(self) -> None:
        self.assertEqual(redact_log_record({"v": [[1, 2], ["x"]]}).record, {"v": [[1, 2], ["x"]]})

    def test_non_finite_floats_raise_value_error(self) -> None:
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_log_record({"v": bad})

    def test_huge_int_is_accepted_without_float_conversion(self) -> None:
        huge = 10**400
        self.assertEqual(redact_log_record({"v": huge}).record, {"v": huge})

    def test_depth_limit_is_enforced(self) -> None:
        nested: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            nested = {"n": nested}
        with self.assertRaises(ValueError):
            redact_log_record({"root": nested})  # type: ignore[dict-item]

    def test_depth_at_limit_is_accepted(self) -> None:
        nested: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            nested = {"n": nested}
        result = redact_log_record({"root": nested})  # type: ignore[dict-item]
        self.assertIn("root", result.record)

    def test_empty_string_values_are_kept(self) -> None:
        self.assertEqual(redact_log_record({"msg": ""}).record, {"msg": ""})


class TestRedactJsonLine(unittest.TestCase):
    def test_output_is_canonical_json_with_sorted_keys(self) -> None:
        line = '{ "b": 1, "a": "Bearer xyz" }'
        self.assertEqual(redact_json_line(line), f'{{"a":"Bearer {REDACTED}","b":1}}')

    def test_output_round_trips_as_json(self) -> None:
        out = redact_json_line('{"password": "p", "msg": "mail bob@example.com"}')
        self.assertEqual(json.loads(out), {"msg": f"mail {REDACTED}", "password": REDACTED})

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_same_input_gives_same_output(self) -> None:
        line = '{"z": "a@b.co", "a": {"token": "t"}}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_non_str_line_raises_type_error(self) -> None:
        for bad in (None, b"{}", 1, {"a": 1}):
            with self.subTest(bad=bad):
                with self.assertRaises(TypeError):
                    redact_json_line(bad)  # type: ignore[arg-type]

    def test_invalid_json_raises_value_error(self) -> None:
        for bad in ("", "{", "not json", '{"a": }'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_non_object_json_raises_value_error(self) -> None:
        for bad in ("[]", '"text"', "1", "null", "true"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_nan_and_infinity_literals_raise_value_error(self) -> None:
        for bad in ('{"v": NaN}', '{"v": Infinity}', '{"v": -Infinity}'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    redact_json_line(bad)

    def test_duplicate_keys_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"a": 1, "a": 2}')

    def test_deep_nesting_raises_value_error(self) -> None:
        line = "{" + '"n":' * (MAX_DEPTH + 5) + "1" + "}" * (MAX_DEPTH + 5)
        with self.assertRaises(ValueError):
            redact_json_line(line)


if __name__ == "__main__":
    unittest.main()
