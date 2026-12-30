import json
import math
import unittest

from repo_ready.d30a_log_redact_118 import (
    MAX_DEPTH,
    REDACTED,
    REDACTED_EMAIL,
    LogRedactError,
    RedactionHit,
    RedactionResult,
    TextRedaction,
    redact_log_line,
    redact_record,
    redact_text,
)

# Credential-shaped values are built at run time so no token literal sits in the source.
AWS_KEY = "AK" + "IA" + "0" * 8 + "ABCDEFGH"
GH_TOKEN = "gh" + "p_" + "a" * 36
SLACK_TOKEN = "xox" + "b-" + "1" * 12
SK_KEY = "s" + "k-" + "x" * 24


class RedactTextTests(unittest.TestCase):
    def test_empty_string_is_unchanged(self) -> None:
        self.assertEqual(redact_text(""), TextRedaction("", ()))

    def test_plain_text_is_unchanged(self) -> None:
        self.assertEqual(redact_text("service started on port 8080"), TextRedaction("service started on port 8080", ()))

    def test_bearer_token_is_redacted_and_scheme_kept(self) -> None:
        result = redact_text("Authorization: Bearer abcdef123456.xyz")
        self.assertEqual(result.text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(result.counts, (("bearer_token", 1),))

    def test_bearer_is_case_insensitive(self) -> None:
        self.assertEqual(redact_text("bearer abcdef123456").text, f"bearer {REDACTED}")

    def test_short_bearer_word_is_not_a_token(self) -> None:
        self.assertEqual(redact_text("bearer abc").text, "bearer abc")

    def test_aws_key_id_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"id={AWS_KEY}").text, "id=" + REDACTED)

    def test_aws_key_needs_exact_shape(self) -> None:
        short = "AK" + "IA" + "0" * 5
        self.assertEqual(redact_text(short).counts, ())

    def test_github_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"token {GH_TOKEN} end").text, f"token {REDACTED} end")

    def test_github_token_needs_length(self) -> None:
        self.assertEqual(redact_text("gh" + "p_" + "a" * 10).counts, ())

    def test_slack_token_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"slack={SLACK_TOKEN}").text, "slack=" + REDACTED)

    def test_sk_key_is_redacted(self) -> None:
        self.assertEqual(redact_text(f"key {SK_KEY}").text, f"key {REDACTED}")

    def test_key_value_pairs_keep_name(self) -> None:
        result = redact_text("api_key=abc123 password: hunter2 secret=\"s3cr3t\"")
        self.assertEqual(result.text, f"api_key={REDACTED} password: {REDACTED} secret=\"{REDACTED}\"")
        self.assertEqual(result.counts, (("key_value_secret", 3),))

    def test_json_style_key_value_is_redacted(self) -> None:
        self.assertEqual(redact_text('{"client_secret": "xyz987"}').text, f'{{"client_secret": "{REDACTED}"}}')

    def test_key_value_names_are_case_insensitive(self) -> None:
        self.assertEqual(redact_text("API-KEY=abc").text, f"API-KEY={REDACTED}")

    def test_key_value_ignores_longer_words(self) -> None:
        self.assertEqual(redact_text("tokenizer=fast").counts, ())

    def test_email_is_redacted(self) -> None:
        result = redact_text("user jane.doe+ops@example.co.uk logged in")
        self.assertEqual(result.text, f"user {REDACTED_EMAIL} logged in")
        self.assertEqual(result.counts, (("email", 1),))

    def test_email_without_tld_is_kept(self) -> None:
        self.assertEqual(redact_text("bob@localhost").counts, ())

    def test_url_credentials_keep_scheme_and_host(self) -> None:
        result = redact_text("connect https://admin:pw123@db.internal:5432/app")
        self.assertEqual(result.text, f"connect https://{REDACTED}@db.internal:5432/app")
        self.assertEqual(result.counts, (("url_credentials", 1),))

    def test_url_without_credentials_is_kept(self) -> None:
        self.assertEqual(redact_text("see https://example.com/path").counts, ())

    def test_rules_apply_in_fixed_order_and_counts_are_sorted(self) -> None:
        text = f"https://u:p@h.io Bearer abcdef123456 {SK_KEY} a@b.io password=x"
        result = redact_text(text)
        self.assertEqual([rule for rule, _ in result.counts],
                         ["url_credentials", "bearer_token", "token_shape", "key_value_secret", "email"])

    def test_redaction_is_deterministic(self) -> None:
        text = f"Bearer abcdef123456 a@b.io token=zz"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_multiple_matches_are_counted(self) -> None:
        self.assertEqual(redact_text("a@b.io c@d.io").counts, (("email", 2),))

    def test_non_str_text_is_type_error(self) -> None:
        for bad in (None, b"bytes", 1, ["x"], {"a": 1}):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_text(bad)

    def test_str_subclass_is_rejected(self) -> None:
        class Sub(str):
            pass

        with self.assertRaises(TypeError):
            redact_text(Sub("x"))


class RedactRecordTests(unittest.TestCase):
    def test_empty_record(self) -> None:
        result = redact_record({})
        self.assertEqual(result, RedactionResult({}, ()))

    def test_plain_record_is_copied_unchanged(self) -> None:
        result = redact_record({"level": "info", "n": 3, "ok": True, "x": None, "f": 1.5})
        self.assertEqual(result.record, {"level": "info", "n": 3, "ok": True, "x": None, "f": 1.5})
        self.assertEqual(result.hits, ())

    def test_input_is_not_modified(self) -> None:
        source = {"msg": "a@b.io", "nested": {"token": "abc"}}
        redact_record(source)
        self.assertEqual(source, {"msg": "a@b.io", "nested": {"token": "abc"}})

    def test_output_keys_are_sorted(self) -> None:
        result = redact_record({"b": 1, "a": {"z": 1, "y": 2}})
        self.assertEqual(list(result.record), ["a", "b"])
        self.assertEqual(list(result.record["a"]), ["y", "z"])

    def test_nested_string_hits_have_paths(self) -> None:
        record = {"msg": "from a@b.io", "req": {"auth": ["Bearer abcdef123456", "ok"]}}
        result = redact_record(record)
        self.assertEqual(result.record["msg"], f"from {REDACTED_EMAIL}")
        self.assertEqual(result.record["req"]["auth"], [f"Bearer {REDACTED}", "ok"])
        self.assertEqual(result.hits, (
            RedactionHit("$.msg", "email", 1),
            RedactionHit("$.req.auth[0]", "bearer_token", 1),
        ))

    def test_secret_named_keys_are_replaced_wholesale(self) -> None:
        record = {"Password": "hunter2", "api-key": 12345, "auth_token": True, "user": "bob"}
        result = redact_record(record)
        self.assertEqual(result.record, {"Password": REDACTED, "api-key": REDACTED, "auth_token": REDACTED, "user": "bob"})
        self.assertEqual(result.hits, (
            RedactionHit("$.Password", "secret_key_name", 1),
            RedactionHit("$.api-key", "secret_key_name", 1),
            RedactionHit("$.auth_token", "secret_key_name", 1),
        ))

    def test_secret_key_with_none_value_is_kept(self) -> None:
        self.assertEqual(redact_record({"token": None}).record, {"token": None})

    def test_secret_key_with_container_recurses(self) -> None:
        result = redact_record({"credentials": {"password": "pw", "user": "u"}})
        self.assertEqual(result.record, {"credentials": {"password": REDACTED, "user": "u"}})

    def test_secret_key_with_list_recurses(self) -> None:
        result = redact_record({"tokens": ["a@b.io", 1]})
        self.assertEqual(result.record, {"tokens": [REDACTED_EMAIL, 1]})

    def test_tuple_becomes_list(self) -> None:
        self.assertEqual(redact_record({"t": (1, "x")}).record, {"t": [1, "x"]})

    def test_hits_are_sorted_by_path_then_rule(self) -> None:
        result = redact_record({"b": "a@b.io", "a": "x@y.io Bearer abcdef123456"})
        self.assertEqual([h.path for h in result.hits], ["$.a", "$.a", "$.b"])
        self.assertEqual([h.rule for h in result.hits], ["bearer_token", "email", "email"])

    def test_empty_containers(self) -> None:
        self.assertEqual(redact_record({"a": [], "b": {}, "c": ""}).record, {"a": [], "b": {}, "c": ""})

    def test_mapping_input_is_accepted(self) -> None:
        from types import MappingProxyType
        self.assertEqual(redact_record(MappingProxyType({"a": 1})).record, {"a": 1})

    def test_non_mapping_is_type_error(self) -> None:
        for bad in (None, [], "text", 3, ("a", 1)):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_record(bad)

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})

    def test_mixed_key_types_are_rejected_not_crashing_sort(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": 1, 2: "x"})

    def test_nested_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": {None: 1}})

    def test_unsupported_value_types_are_rejected(self) -> None:
        for bad in (b"bytes", {1, 2}, object(), 1 + 2j):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"a": bad})

    def test_unsupported_value_under_secret_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"password": b"pw"})

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_record({"a": bad})

    def test_non_finite_float_under_secret_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"token": math.nan})

    def test_large_integers_are_kept_exact(self) -> None:
        big = 10 ** 400
        self.assertEqual(redact_record({"n": big}).record, {"n": big})

    def test_depth_limit_is_inclusive(self) -> None:
        # The record is container 0; a scalar leaf sits at depth MAX_DEPTH when MAX_DEPTH - 1 wrappers exist.
        value: object = "leaf"
        for _ in range(MAX_DEPTH - 1):
            value = [value]
        self.assertEqual(redact_record({"root": value}).record, {"root": json.loads(json.dumps(value))})

    def test_depth_over_limit_is_rejected(self) -> None:
        value: object = "leaf"
        for _ in range(MAX_DEPTH):
            value = [value]
        with self.assertRaises(LogRedactError):
            redact_record({"root": value})

    def test_cycle_is_rejected(self) -> None:
        cyclic: dict = {}
        cyclic["self"] = cyclic
        with self.assertRaises(LogRedactError):
            redact_record(cyclic)

    def test_redaction_result_validates_fields(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionResult([], ())
        with self.assertRaises(LogRedactError):
            RedactionResult({}, [])
        with self.assertRaises(LogRedactError):
            RedactionResult({}, ("x",))


class RedactionHitTests(unittest.TestCase):
    def test_valid_hit(self) -> None:
        self.assertEqual(RedactionHit("$.a", "email", 2).count, 2)

    def test_invalid_hits_are_rejected(self) -> None:
        bad_args = [
            ("", "email", 1),
            (None, "email", 1),
            ("$", "unknown", 1),
            ("$", "email", 0),
            ("$", "email", True),
            ("$", "email", 1.0),
        ]
        for args in bad_args:
            with self.subTest(args=args), self.assertRaises(LogRedactError):
                RedactionHit(*args)


class RedactLogLineTests(unittest.TestCase):
    def test_line_is_redacted_and_canonical(self) -> None:
        line = '{"msg": "mail a@b.io", "level": "warn", "password": "pw"}'
        out = redact_log_line(line)
        self.assertEqual(out, '{"level":"warn","msg":"mail [REDACTED_EMAIL]","password":"[REDACTED]"}')

    def test_output_is_valid_json_and_deterministic(self) -> None:
        line = '{"b": 1, "a": "Bearer abcdef123456"}'
        first = redact_log_line(line)
        self.assertEqual(first, redact_log_line(line))
        self.assertEqual(json.loads(first), {"a": f"Bearer {REDACTED}", "b": 1})

    def test_non_ascii_is_kept(self) -> None:
        self.assertEqual(redact_log_line('{"m": "café"}'), '{"m":"café"}')

    def test_empty_object_line(self) -> None:
        self.assertEqual(redact_log_line("{}"), "{}")

    def test_malformed_json_is_rejected(self) -> None:
        for bad in ("", "{", "not json", '{"a": 1} trailing', "[1, 2]", '"text"', "null"):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_log_line(bad)

    def test_non_finite_constants_are_rejected(self) -> None:
        for bad in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.subTest(bad=bad), self.assertRaises(LogRedactError):
                redact_log_line(bad)

    def test_oversized_integer_literal_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_log_line('{"a": ' + "1" * 5000 + "}")

    def test_deep_nesting_is_rejected(self) -> None:
        line = '{"a": ' + "[" * 5000 + "]" * 5000 + "}"
        with self.assertRaises(LogRedactError):
            redact_log_line(line)

    def test_non_str_line_is_type_error(self) -> None:
        for bad in (None, b"{}", {}, 1):
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                redact_log_line(bad)


if __name__ == "__main__":
    unittest.main()
