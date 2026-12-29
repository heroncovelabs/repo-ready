import dataclasses
import json
import unittest

from repo_ready.d29a_log_redact_058 import (
    MAX_DEPTH,
    REDACTED,
    RedactionResult,
    redact_json_line,
    redact_record,
    redact_records,
    redact_text,
)

# Credential-shaped literals are assembled at run time so no full token sits in the source.
AWS_KEY = "AKIA" + "ABCDEFGHIJKLMNOP"
GITHUB_TOKEN = "ghp" + "_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
SLACK_TOKEN = "xox" + "b-" + "1234567890-abcdefGH"
SK_KEY = "sk" + "-" + "abcdefghij0123456789XYZ"
BEARER = "eyJ" + "hbGciOiJIUzI1NiJ9.abc.def"


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        self.assertEqual(redact_text("Authorization: Bearer " + BEARER), "Authorization: Bearer " + REDACTED)

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abc.def"), "bearer " + REDACTED)

    def test_aws_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("key=" + AWS_KEY + " end"), "key=" + REDACTED + " end")

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text("gh " + GITHUB_TOKEN), "gh " + REDACTED)

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(SLACK_TOKEN), REDACTED)

    def test_sk_key_is_redacted(self) -> None:
        self.assertEqual(redact_text("openai " + SK_KEY), "openai " + REDACTED)

    def test_token_shape_inside_word_is_not_redacted(self) -> None:
        # Longer identifiers that merely contain a prefix are left alone.
        self.assertEqual(redact_text("xsk-short"), "xsk-short")
        self.assertEqual(redact_text("mysk-abcdefghij0123456789XYZ"), "mysk-abcdefghij0123456789XYZ")

    def test_url_password_is_redacted_user_kept(self) -> None:
        self.assertEqual(
            redact_text("https://bob:hunter2@example.com/x"),
            "https://bob:" + REDACTED + "@example.com/x",
        )

    def test_api_key_assignment_is_redacted(self) -> None:
        self.assertEqual(redact_text("api_key=abc123 next"), "api_key=" + REDACTED + " next")
        self.assertEqual(redact_text('"x-api-key": "zzz"'), '"x-api-key": "' + REDACTED + '"')

    def test_password_and_secret_assignments_are_redacted(self) -> None:
        self.assertEqual(redact_text("db_password=pw1&user=x"), "db_password=" + REDACTED + "&user=x")
        self.assertEqual(redact_text("CLIENT_SECRET: s3cr3t"), "CLIENT_SECRET: " + REDACTED)

    def test_email_is_redacted(self) -> None:
        self.assertEqual(redact_text("mail alice.b+x@corp.example.org now"), "mail " + REDACTED + " now")

    def test_plain_text_unchanged(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), "service started on port 8080")

    def test_empty_string_returns_empty(self) -> None:
        self.assertEqual(redact_text(""), "")

    def test_idempotent(self) -> None:
        once = redact_text("Bearer " + BEARER + " mail a@b.io password=x")
        self.assertEqual(redact_text(once), once)

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"bytes", 1, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_returns_redaction_result(self) -> None:
        result = redact_record({"msg": "ok"})
        self.assertIsInstance(result, RedactionResult)
        self.assertEqual(result.record, {"msg": "ok"})
        self.assertEqual(result.rules, ())

    def test_sensitive_key_value_replaced_wholesale(self) -> None:
        result = redact_record({"password": 12345, "api_key": ["a", "b"], "Authorization": "x"})
        self.assertEqual(result.record, {"password": REDACTED, "api_key": REDACTED, "Authorization": REDACTED})
        self.assertIn("sensitive-key", result.rules)

    def test_sensitive_key_with_none_value_kept(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_sensitive_key_words_split_on_separators_and_case(self) -> None:
        record = {"x-api-key": "a", "client_secret": "b", "dbPassword": "c", "accessToken": "d"}
        self.assertEqual(redact_record(record).record, {k: REDACTED for k in record})

    def test_non_sensitive_key_with_similar_prefix_kept(self) -> None:
        self.assertEqual(redact_record({"tokenizer": "bpe", "tokenizer_name": "x"}).record, {"tokenizer": "bpe", "tokenizer_name": "x"})

    def test_nested_structures_are_walked(self) -> None:
        record = {
            "req": {"headers": ["Bearer " + BEARER, {"note": "mail a@b.io"}]},
            "tuple": ("https://u:p@h",),
        }
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {
                "req": {"headers": ["Bearer " + REDACTED, {"note": "mail " + REDACTED}]},
                "tuple": ["https://u:" + REDACTED + "@h"],
            },
        )
        self.assertEqual(result.rules, ("bearer-token", "email-address", "url-credentials"))

    def test_scalars_pass_through(self) -> None:
        record = {"n": 0, "f": -1.5, "b": False, "z": None, "big": 10**30}
        self.assertEqual(redact_record(record).record, record)

    def test_input_not_mutated(self) -> None:
        record = {"msg": "mail a@b.io", "nested": {"password": "x"}}
        snapshot = json.dumps(record, sort_keys=True)
        redact_record(record)
        self.assertEqual(json.dumps(record, sort_keys=True), snapshot)

    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult(record={}, rules=()))

    def test_rules_sorted_and_unique(self) -> None:
        result = redact_record({"a": "mail x@y.io and y@z.io", "b": "Bearer tok"})
        self.assertEqual(result.rules, ("bearer-token", "email-address"))

    def test_result_is_frozen(self) -> None:
        result = redact_record({})
        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.rules = ()  # type: ignore[misc]

    def test_non_mapping_rejected(self) -> None:
        for bad in (None, [("a", 1)], "text", 3):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_str_key_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_unsupported_value_type_rejected(self) -> None:
        for bad in (object(), {1, 2}, b"raw", bytearray(b"x")):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record({"v": bad})

    def test_unsupported_value_inside_list_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_record({"v": [1, {2, 3}]})

    def test_non_finite_float_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_record({"v": bad})

    def test_list_holding_list_is_not_hashed(self) -> None:
        # Nested lists must be walked, not put into a set, so they must not raise TypeError.
        self.assertEqual(redact_record({"v": [[1, 2], [3]]}).record, {"v": [[1, 2], [3]]})

    def test_depth_limit_is_boundary_inclusive(self) -> None:
        # The record itself is depth 1; each nested container adds one level.
        ok: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            ok = {"k": ok}
        redact_record({"root": ok})  # exactly at the limit, accepted

        deep: object = "leaf"
        for _ in range(MAX_DEPTH + 5):
            deep = [deep]
        with self.assertRaises(ValueError):
            redact_record({"root": deep})

    def test_cycle_rejected(self) -> None:
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        with self.assertRaises(ValueError):
            redact_record(cyclic)


class TestRedactJsonLine(unittest.TestCase):
    def test_redacts_and_sorts_keys(self) -> None:
        line = '{"z": "mail a@b.io", "a": {"token": "t", "msg": "ok"}}'
        self.assertEqual(
            redact_json_line(line),
            '{"a":{"msg":"ok","token":"[REDACTED]"},"z":"mail [REDACTED]"}',
        )

    def test_output_is_deterministic(self) -> None:
        line = '{"b": 1, "a": 2}'
        self.assertEqual(redact_json_line(line), redact_json_line(redact_json_line(line)))
        self.assertEqual(redact_json_line(line), '{"a":2,"b":1}')

    def test_unicode_preserved(self) -> None:
        self.assertEqual(redact_json_line('{"m": "héllo"}'), '{"m":"héllo"}')

    def test_empty_object(self) -> None:
        self.assertEqual(redact_json_line("{}"), "{}")

    def test_malformed_json_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": }'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_non_object_json_rejected(self) -> None:
        for bad in ("[1, 2]", '"text"', "42", "null", "true"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                redact_json_line(bad)

    def test_nan_literal_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_json_line('{"v": NaN}')

    def test_non_str_rejected(self) -> None:
        for bad in (None, b"{}", {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_json_line(bad)  # type: ignore[arg-type]


class TestRedactRecords(unittest.TestCase):
    def test_preserves_order(self) -> None:
        results = redact_records([{"n": 1}, {"n": 2}, {"n": 3}])
        self.assertEqual([r.record["n"] for r in results], [1, 2, 3])

    def test_empty_sequence(self) -> None:
        self.assertEqual(redact_records([]), [])
        self.assertEqual(redact_records(()), [])

    def test_tuple_input_accepted(self) -> None:
        self.assertEqual(redact_records(({"password": "x"},))[0].record, {"password": REDACTED})

    def test_bad_container_rejected(self) -> None:
        for bad in ("abc", b"ab", None, {"a": 1}, 5):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_records(bad)  # type: ignore[arg-type]

    def test_bad_item_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_records([{"ok": 1}, ["not", "a", "mapping"]])  # type: ignore[list-item]

    def test_bad_item_value_rejected(self) -> None:
        with self.assertRaises(ValueError):
            redact_records([{"v": float("nan")}])


if __name__ == "__main__":
    unittest.main()
