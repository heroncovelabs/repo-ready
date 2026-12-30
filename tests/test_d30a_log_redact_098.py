import dataclasses
import json
import unittest

from repo_ready.d30a_log_redact_098 import (
    MAX_DEPTH,
    REDACTED,
    RedactionFinding,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
BEARER_TOKEN = "eyJ" + "hbGciOiJIUzI1NiJ9" + ".abc.def"
AWS_KEY = "AKIA" + "ABCDEFGH" * 2
GITHUB_TOKEN = "gh" + "p_" + "a1B2c3D4" * 5
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdEFGH"
OPENAI_KEY = "sk" + "-" + "abcdefghijklmnopqrstuv"
PASSWORD = "hunter" + "2"
PEM_HEADER = "-----BEGIN RSA " + "PRIVATE KEY-----"
PEM_FOOTER = "-----END RSA " + "PRIVATE KEY-----"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_keeping_scheme(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER_TOKEN), "Authorization: Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer " + BEARER_TOKEN), "bearer " + REDACTED)

    def test_short_bearer_word_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("bearer abc"), "bearer abc")

    def test_aws_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("key=" + AWS_KEY + " end"), "key=" + REDACTED + " end")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(GITHUB_TOKEN), REDACTED)

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("slack " + SLACK_TOKEN), "slack " + REDACTED)

    def test_openai_style_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(OPENAI_KEY), REDACTED)

    def test_short_sk_prefix_is_not_redacted(self) -> None:
        self.assertEqual(redact_text("sk-short"), "sk-short")

    def test_credential_assignment_keeps_key_and_redacts_value(self) -> None:
        self.assertEqual(redact_text("db_password=" + PASSWORD + " user=bob"), "db_password=" + REDACTED + " user=bob")
        self.assertEqual(redact_text("API_KEY: 'xyz123'"), "API_KEY: '" + REDACTED + "'")
        self.assertEqual(redact_text('"token": "abc"'), '"token": "' + REDACTED + '"')

    def test_assignment_key_must_start_a_word(self) -> None:
        self.assertEqual(redact_text("mytoken=abc"), "mytoken=abc")

    def test_url_credentials_are_redacted(self) -> None:
        url = "https://bob:" + PASSWORD + "@example.com/path"
        self.assertEqual(redact_text(url), "https://" + REDACTED + "@example.com/path")

    def test_url_without_password_is_untouched(self) -> None:
        self.assertEqual(redact_text("https://example.com/a"), "https://example.com/a")

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@example.co.uk now"), "mail " + REDACTED + " now")

    def test_private_key_block_is_redacted_entirely(self) -> None:
        block = PEM_HEADER + "\nMIIBOgIBAAJBAKj\n" + PEM_FOOTER
        self.assertEqual(redact_text("before " + block + " after"), "before " + REDACTED + " after")

    def test_unterminated_private_key_block_is_redacted_to_end(self) -> None:
        self.assertEqual(redact_text(PEM_HEADER + "\nabc"), REDACTED)

    def test_empty_string_stays_empty(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("request finished in 12ms"), "request finished in 12ms")

    def test_redaction_is_idempotent(self) -> None:
        once = redact_text("token=" + BEARER_TOKEN + " mail a@b.io")
        self.assertEqual(redact_text(once), once)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"bytes", 5, ["x"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_secret_named_keys_are_replaced_wholesale(self) -> None:
        result = redact_record({"user": "bob", "password": PASSWORD, "api_key": 12345})
        self.assertEqual(result.record, {"user": "bob", "password": REDACTED, "api_key": REDACTED})
        self.assertEqual(
            result.findings,
            (RedactionFinding("$.api_key", "secret-key-name"), RedactionFinding("$.password", "secret-key-name")),
        )

    def test_authorization_header_value_is_redacted(self) -> None:
        result = redact_record({"headers": {"Authorization": "Basic abc"}})
        self.assertEqual(result.record, {"headers": {"Authorization": REDACTED}})

    def test_none_and_bool_under_secret_key_are_kept(self) -> None:
        result = redact_record({"token": None, "password_set": True})
        self.assertEqual(result.record, {"token": None, "password_set": True})
        self.assertEqual(result.findings, ())
        self.assertFalse(result.redacted)

    def test_nested_objects_and_lists_are_walked(self) -> None:
        record = {"events": [{"msg": "Bearer " + BEARER_TOKEN}, "mail x@y.org"], "n": 1}
        result = redact_record(record)
        self.assertEqual(result.record, {"events": [{"msg": "Bearer " + REDACTED}, "mail " + REDACTED], "n": 1})
        self.assertEqual(
            [f.path for f in result.findings],
            ["$.events[0].msg", "$.events[1]"],
        )

    def test_tuples_become_lists(self) -> None:
        self.assertEqual(redact_record({"a": (1, "x")}).record, {"a": [1, "x"]})

    def test_input_is_not_modified(self) -> None:
        record = {"password": PASSWORD, "nested": {"m": "a@b.co"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_key_order_is_preserved(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": 3})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_findings_are_sorted_and_unique(self) -> None:
        result = redact_record({"b": "x@y.io", "a": "x@y.io", "c": "k=1"})
        self.assertEqual([f.path for f in result.findings], ["$.a", "$.b"])
        self.assertEqual(len(result.findings), len(set(result.findings)))

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, findings=()))

    def test_numbers_and_null_pass_through(self) -> None:
        record = {"i": 10**30, "f": 1.5, "n": None, "t": True}
        self.assertEqual(redact_record(record).record, record)

    def test_result_is_frozen(self) -> None:
        with self.assertRaises(dataclasses.FrozenInstanceError):
            redact_record({}).findings = ()  # type: ignore[misc]

    def test_rejects_non_mapping(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_rejects_non_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_rejects_nested_non_string_keys(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_rejects_unsupported_value_types(self) -> None:
        for bad in (set(), {1}, b"x", object(), lambda: 0):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"a": [bad]})  # type: ignore[dict-item]

    def test_list_holding_list_is_a_value_not_a_hash_error(self) -> None:
        self.assertEqual(redact_record({"a": [[1, 2], [3]]}).record, {"a": [[1, 2], [3]]})

    def test_rejects_non_finite_floats(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"a": bad})

    def test_huge_int_is_accepted_without_float_conversion(self) -> None:
        big = 10**400
        self.assertEqual(redact_record({"a": big}).record, {"a": big})

    def test_depth_limit_accepts_boundary(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["x"] = {}
            node = node["x"]
        self.assertIsInstance(redact_record(record).record, dict)

    def test_depth_limit_rejects_beyond_boundary(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 1):
            node["x"] = {}
            node = node["x"]
        with self.assertRaises(ValueError):
            redact_record(record)

    def test_self_referencing_list_is_rejected(self) -> None:
        cyclic: list = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            redact_record({"a": cyclic})


class TestRedactRecords(unittest.TestCase):
    def test_redacts_each_record_in_order(self) -> None:
        results = redact_records([{"token": "t1234567"}, {"msg": "ok"}])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].record, {"token": REDACTED})
        self.assertEqual(results[1].record, {"msg": "ok"})

    def test_empty_list_gives_empty_tuple(self) -> None:
        self.assertEqual(redact_records([]), ())

    def test_tuple_input_gives_tuple_output(self) -> None:
        self.assertIsInstance(redact_records(({"a": 1},)), tuple)

    def test_rejects_non_sequence_containers(self) -> None:
        for bad in (None, {"a": 1}, "abc", {1, 2}, 4):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_records(bad)  # type: ignore[arg-type]

    def test_bad_element_error_names_its_index(self) -> None:
        with self.assertRaises(TypeError) as ctx:
            redact_records([{"a": 1}, "not a record"])
        self.assertIn("records[1]", str(ctx.exception))

    def test_bad_value_error_is_value_error_with_index(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            redact_records([{"a": 1}, {"a": float("nan")}])
        self.assertIn("records[1]", str(ctx.exception))


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_json_record_to_compact_json(self) -> None:
        line = json.dumps({"msg": "login", "password": PASSWORD, "ok": True})
        self.assertEqual(
            redact_json_line(line),
            '{"msg":"login","password":"' + REDACTED + '","ok":true}',
        )

    def test_unicode_is_kept_unescaped(self) -> None:
        self.assertEqual(redact_json_line('{"m":"héllo"}'), '{"m":"héllo"}')

    def test_output_is_deterministic(self) -> None:
        line = '{"b": "a@b.io", "a": {"token": "x"}}'
        self.assertEqual(redact_json_line(line), redact_json_line(line))

    def test_malformed_json_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"a": ')

    def test_non_object_json_is_value_error(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_finite_json_literal_is_value_error(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"a": NaN}')

    def test_deeply_nested_json_is_value_error(self) -> None:
        line = "[" * 100000 + "]" * 100000
        with self.assertRaises(ValueError):
            redact_json_line(line)

    def test_rejects_non_string(self) -> None:
        for bad in (None, b"{}", 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
