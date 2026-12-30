import json
import unittest

from repo_ready.d30a_log_redact_068 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    RedactedRecord,
    RedactionStats,
    redact_json_lines,
    redact_record,
    redact_string,
)

# Credential-shaped values are built at run time so no literal token sits in source.
SK_KEY = "sk-" + "a1B2c3D4e5F6g7H8i9J0"
GH_TOKEN = "gh" + "p_" + "A" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
AWS_KEY = "AK" + "IA" + "ABCDEFGHIJKLMNOP"


class TestRedactStringHappyPaths(unittest.TestCase):
    def test_bearer_token_is_redacted(self) -> None:
        out, stats = redact_string("Authorization: Bearer abcdef123456.xyz")
        self.assertEqual(out, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(stats.bearer_tokens, 1)

    def test_bearer_keyword_is_case_insensitive(self) -> None:
        out, stats = redact_string("bearer ABCDEFGHIJKL")
        self.assertEqual(out, f"bearer {REDACTED}")
        self.assertEqual(stats.bearer_tokens, 1)

    def test_known_sk_key_is_redacted(self) -> None:
        out, stats = redact_string(f"key={SK_KEY} done")
        self.assertNotIn(SK_KEY, out)
        self.assertEqual(stats.api_keys, 1)

    def test_known_github_token_is_redacted(self) -> None:
        out, stats = redact_string(f"token {GH_TOKEN}")
        self.assertNotIn(GH_TOKEN, out)
        self.assertEqual(stats.api_keys, 1)

    def test_known_slack_token_is_redacted(self) -> None:
        out, stats = redact_string(f"slack {SLACK_TOKEN}")
        self.assertEqual(out, f"slack {REDACTED}")
        self.assertEqual(stats.api_keys, 1)

    def test_known_aws_access_key_is_redacted(self) -> None:
        out, stats = redact_string(f"id={AWS_KEY}")
        self.assertNotIn(AWS_KEY, out)
        self.assertEqual(stats.api_keys, 1)

    def test_api_key_assignment_keeps_name(self) -> None:
        out, stats = redact_string("api_key=hunter2222 region=eu")
        self.assertEqual(out, f"api_key={REDACTED} region=eu")
        self.assertEqual(stats.credentials, 1)

    def test_quoted_password_assignment_is_redacted(self) -> None:
        out, stats = redact_string('password: "s3cr3t!"')
        self.assertEqual(out, f'password: "{REDACTED}"')
        self.assertEqual(stats.credentials, 1)

    def test_url_credentials_are_redacted(self) -> None:
        out, stats = redact_string("connect https://bob:pw123@db.example.com/x")
        self.assertEqual(out, f"connect https://{REDACTED}@db.example.com/x")
        self.assertEqual(stats.credentials, 1)

    def test_email_is_redacted(self) -> None:
        out, stats = redact_string("user jane.doe+ops@example.org logged in")
        self.assertEqual(out, f"user {REDACTED_EMAIL} logged in")
        self.assertEqual(stats.emails, 1)

    def test_multiple_emails_are_all_counted(self) -> None:
        out, stats = redact_string("a@x.io, b@y.com")
        self.assertEqual(out, f"{REDACTED_EMAIL}, {REDACTED_EMAIL}")
        self.assertEqual(stats.emails, 2)

    def test_password_assignment_holding_email_counts_once(self) -> None:
        out, stats = redact_string("password=a@b.com")
        self.assertEqual(out, f"password={REDACTED}")
        self.assertEqual(stats.total, 1)

    def test_plain_text_is_unchanged(self) -> None:
        text = "GET /health 200 in 4ms"
        out, stats = redact_string(text)
        self.assertEqual(out, text)
        self.assertEqual(stats, RedactionStats())

    def test_redaction_is_deterministic(self) -> None:
        text = f"Bearer abcdefghijk {SK_KEY} a@b.co"
        self.assertEqual(redact_string(text), redact_string(text))

    def test_redacted_output_is_not_redacted_again(self) -> None:
        once, _ = redact_string(f"token=abcdefgh {SK_KEY}")
        twice, stats = redact_string(once)
        self.assertEqual(twice, once)
        self.assertEqual(stats, RedactionStats())


class TestRedactStringEdgeCases(unittest.TestCase):
    def test_empty_string_is_returned_as_is(self) -> None:
        self.assertEqual(redact_string(""), ("", RedactionStats()))

    def test_short_bearer_word_is_not_a_token(self) -> None:
        out, stats = redact_string("bearer of news")
        self.assertEqual(out, "bearer of news")
        self.assertEqual(stats.bearer_tokens, 0)

    def test_sk_prefix_below_minimum_length_is_kept(self) -> None:
        text = "sk-" + "short"
        self.assertEqual(redact_string(text), (text, RedactionStats()))

    def test_bare_at_sign_is_not_an_email(self) -> None:
        self.assertEqual(redact_string("@ home")[1].emails, 0)

    def test_unicode_text_survives(self) -> None:
        out, _ = redact_string("héllo wörld — ok")
        self.assertEqual(out, "héllo wörld — ok")

    def test_stats_total_sums_categories(self) -> None:
        _, stats = redact_string(f"Bearer abcdefghijk a@b.co {SK_KEY}")
        self.assertEqual(stats.total, 3)


class TestRedactStringErrors(unittest.TestCase):
    def test_none_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_string(None)  # type: ignore[arg-type]

    def test_bytes_are_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_string(b"Bearer abcdefghijk")  # type: ignore[arg-type]

    def test_list_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_string(["a@b.co"])  # type: ignore[arg-type]


class TestRedactRecordHappyPaths(unittest.TestCase):
    def test_secret_named_keys_are_replaced(self) -> None:
        result = redact_record({"msg": "ok", "api_key": "abc", "Password": "pw"})
        self.assertIsInstance(result, RedactedRecord)
        self.assertEqual(result.record, {"msg": "ok", "api_key": REDACTED, "Password": REDACTED})
        self.assertEqual(result.stats.sensitive_fields, 2)

    def test_secret_key_with_non_string_value_is_replaced(self) -> None:
        result = redact_record({"token": 12345, "secret": None, "authorization": ["x"]})
        self.assertEqual(result.record, {"token": REDACTED, "secret": REDACTED, "authorization": REDACTED})
        self.assertEqual(result.stats.sensitive_fields, 3)

    def test_string_values_are_redacted(self) -> None:
        result = redact_record({"msg": f"Bearer abcdefghijk for a@b.co {SK_KEY}"})
        self.assertEqual(result.record["msg"], f"Bearer {REDACTED} for {REDACTED_EMAIL} {REDACTED}")
        self.assertEqual(result.stats.bearer_tokens, 1)
        self.assertEqual(result.stats.emails, 1)
        self.assertEqual(result.stats.api_keys, 1)

    def test_nested_objects_and_lists_are_redacted(self) -> None:
        record = {"req": {"headers": [{"x": "Bearer abcdefghijk"}], "passwd": "p"}}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"req": {"headers": [{"x": f"Bearer {REDACTED}"}], "passwd": REDACTED}},
        )

    def test_numbers_booleans_and_none_pass_through(self) -> None:
        record = {"a": 1, "b": 2.5, "c": True, "d": None, "e": -(10**30)}
        self.assertEqual(redact_record(record).record, record)

    def test_input_is_not_mutated(self) -> None:
        record = {"msg": "a@b.co", "nested": {"token": "x"}}
        redact_record(record)
        self.assertEqual(record, {"msg": "a@b.co", "nested": {"token": "x"}})

    def test_empty_record_is_valid(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactedRecord(record={}, stats=RedactionStats()))

    def test_non_secret_key_names_are_kept(self) -> None:
        result = redact_record({"status": 200, "user_id": "u1"})
        self.assertEqual(result.record, {"status": 200, "user_id": "u1"})
        self.assertEqual(result.stats.total, 0)

    def test_key_order_is_preserved_in_record(self) -> None:
        result = redact_record({"z": 1, "a": 2, "m": 3})
        self.assertEqual(list(result.record), ["z", "a", "m"])

    def test_depth_at_limit_is_accepted(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH - 1):
            node["n"] = {}
            node = node["n"]
        self.assertEqual(redact_record(record).record, record)


class TestRedactRecordErrors(unittest.TestCase):
    def test_non_mapping_record_is_rejected(self) -> None:
        for bad in (None, [], "", 0, False, ["a"]):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_tuple_key_is_rejected_without_hashing_error(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({("a", "b"): "x"})  # type: ignore[dict-item]

    def test_nan_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("nan")})

    def test_infinity_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": float("inf")})

    def test_set_value_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": {1, 2}})

    def test_tuple_value_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": (1, 2)})

    def test_bytes_value_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"x": b"abc"})

    def test_nesting_beyond_max_depth_is_rejected(self) -> None:
        record: dict = {}
        node = record
        for _ in range(MAX_DEPTH + 5):
            node["n"] = {}
            node = node["n"]
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_self_referencing_record_is_rejected(self) -> None:
        record: dict = {}
        record["self"] = record
        with self.assertRaises(LogRedactError):
            redact_record(record)


class TestRedactJsonLines(unittest.TestCase):
    def test_empty_input_gives_empty_output(self) -> None:
        self.assertEqual(redact_json_lines([]), ([], RedactionStats()))

    def test_lines_are_redacted_and_canonical(self) -> None:
        lines = ['{"z": "a@b.co", "a": {"password": "p"}}']
        out, stats = redact_json_lines(lines)
        self.assertEqual(out, [f'{{"a":{{"password":"{REDACTED}"}},"z":"{REDACTED_EMAIL}"}}'])
        self.assertEqual(stats.emails, 1)
        self.assertEqual(stats.sensitive_fields, 1)

    def test_output_is_valid_json(self) -> None:
        out, _ = redact_json_lines(['{"msg": "café ☕ a@b.co"}'])
        self.assertEqual(json.loads(out[0]), {"msg": f"café ☕ {REDACTED_EMAIL}"})

    def test_stats_are_summed_across_lines(self) -> None:
        _, stats = redact_json_lines(['{"a": "x@y.co"}', '{"token": "t"}', '{"b": "Bearer abcdefghijk"}'])
        self.assertEqual(stats.emails, 1)
        self.assertEqual(stats.sensitive_fields, 1)
        self.assertEqual(stats.bearer_tokens, 1)

    def test_output_order_matches_input_order(self) -> None:
        out, _ = redact_json_lines(['{"n": 2}', '{"n": 1}'])
        self.assertEqual(out, ['{"n":2}', '{"n":1}'])

    def test_generator_input_is_accepted(self) -> None:
        out, _ = redact_json_lines(line for line in ['{"k": 1}'])
        self.assertEqual(out, ['{"k":1}'])

    def test_non_json_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(["not json"])

    def test_blank_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(["   "])

    def test_json_array_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(["[1, 2]"])

    def test_json_scalar_lines_are_rejected(self) -> None:
        for bad in ("null", "1", '"s"', "true"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_json_lines([bad])

    def test_nan_constant_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(['{"x": NaN}'])

    def test_infinity_literal_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(['{"x": Infinity}'])

    def test_overflowing_float_line_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(['{"x": 1e400}'])

    def test_huge_integer_line_is_rejected_cleanly(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_json_lines(["{\"x\": " + "9" * 5000 + "}"])

    def test_deeply_nested_line_is_rejected_cleanly(self) -> None:
        line = "{" + '"a":' * 3000 + "1" + "}" * 3000
        with self.assertRaises(LogRedactError):
            redact_json_lines([line])

    def test_error_names_the_bad_line(self) -> None:
        with self.assertRaisesRegex(LogRedactError, "line 2"):
            redact_json_lines(['{"ok": 1}', "oops"])

    def test_string_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines('{"a": 1}')  # type: ignore[arg-type]

    def test_none_input_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines(None)  # type: ignore[arg-type]

    def test_non_string_line_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            redact_json_lines([{"a": 1}])  # type: ignore[list-item]


class TestRedactionStats(unittest.TestCase):
    def test_default_stats_are_zero(self) -> None:
        self.assertEqual(RedactionStats().total, 0)

    def test_addition_sums_each_field(self) -> None:
        a = RedactionStats(bearer_tokens=1, api_keys=2, credentials=3, emails=4, sensitive_fields=5)
        self.assertEqual((a + a).total, 30)

    def test_addition_rejects_other_types(self) -> None:
        with self.assertRaises(TypeError):
            RedactionStats() + 1  # type: ignore[operator]

    def test_stats_are_frozen(self) -> None:
        with self.assertRaises(AttributeError):
            RedactionStats().emails = 3  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
