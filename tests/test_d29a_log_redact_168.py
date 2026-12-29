import math
import re
import unittest

from repo_ready.d29a_log_redact_168 import (
    DEFAULT_RULES,
    DEFAULT_SENSITIVE_KEYS,
    MAX_DEPTH,
    REDACTED,
    LogRedactError,
    RedactionRule,
    RedactionResult,
    RuleHit,
    redact_record,
    redact_records,
    redact_text,
)


def hits_of(result: RedactionResult) -> dict[str, int]:
    return {hit.rule: hit.count for hit in result.hits}


class TestRedactText(unittest.TestCase):
    def test_bearer_token_is_redacted_and_keeps_scheme_word(self) -> None:
        text, hits = redact_text("Authorization: Bearer abc.DEF-123_x~y+/==")
        self.assertEqual(text, f"Authorization: Bearer {REDACTED}")
        self.assertEqual(hits, (RuleHit(rule="bearer_token", count=1),))

    def test_bearer_match_is_case_insensitive(self) -> None:
        text, _ = redact_text("bearer tok123 and BEARER TOK456")
        self.assertEqual(text, f"bearer {REDACTED} and BEARER {REDACTED}")

    def test_bearer_without_following_token_is_untouched(self) -> None:
        text, hits = redact_text("the bearer")
        self.assertEqual(text, "the bearer")
        self.assertEqual(hits, ())

    def test_bearer_word_followed_by_plain_word_fails_closed(self) -> None:
        # Logs fail closed: any token-shaped word after "Bearer" is redacted.
        text, _ = redact_text("bearer of bad news")
        self.assertEqual(text, f"bearer {REDACTED} bad news")

    def test_credential_assignment_unquoted(self) -> None:
        text, hits = redact_text("api_key=ZZZ9 secret: hunter2 token=abc")
        self.assertEqual(text, f"api_key={REDACTED} secret: {REDACTED} token={REDACTED}")
        self.assertEqual(hits, (RuleHit(rule="credential_assignment", count=3),))

    def test_credential_assignment_quoted_value_with_spaces_fully_redacted(self) -> None:
        text, _ = redact_text('password: "correct horse battery" next')
        self.assertEqual(text, f"password: {REDACTED} next")
        self.assertNotIn("horse", text)

    def test_credential_assignment_json_style(self) -> None:
        text, _ = redact_text('{"access-token": "a b", "passwd":"p"}')
        self.assertEqual(text, f'{{"access-token": {REDACTED}, "passwd":{REDACTED}}}')

    def test_credential_assignment_variants_of_key_names(self) -> None:
        for key in ["apikey", "api-key", "API_KEY", "auth_token", "client-secret", "private_key", "refresh_token"]:
            with self.subTest(key=key):
                text, _ = redact_text(f"{key}=value1")
                self.assertEqual(text, f"{key}={REDACTED}")

    def test_credential_assignment_does_not_match_inside_other_word(self) -> None:
        text, hits = redact_text("mytoken=abc")
        self.assertEqual(text, "mytoken=abc")
        self.assertEqual(hits, ())

    def test_email_is_redacted(self) -> None:
        text, hits = redact_text("contact alice.smith+ops@example.co.uk now")
        self.assertEqual(text, "contact [REDACTED_EMAIL] now")
        self.assertEqual(hits, (RuleHit(rule="email", count=1),))

    def test_url_credentials_are_redacted_keeping_host(self) -> None:
        text, hits = redact_text("connect https://user:pw@db.internal:5432/app")
        self.assertEqual(text, f"connect https://{REDACTED}@db.internal:5432/app")
        self.assertIn(RuleHit(rule="url_credentials", count=1), hits)

    def test_url_without_credentials_is_untouched(self) -> None:
        text, hits = redact_text("see https://example.com/path")
        self.assertEqual(text, "see https://example.com/path")
        self.assertEqual(hits, ())

    def test_empty_string_returns_empty_with_no_hits(self) -> None:
        self.assertEqual(redact_text(""), ("", ()))

    def test_redaction_is_idempotent(self) -> None:
        once, _ = redact_text("Bearer abc password=x bob@example.com")
        twice, _ = redact_text(once)
        self.assertEqual(once, twice)

    def test_redaction_is_deterministic(self) -> None:
        text = "Bearer t1 password=p bob@x.io https://u:v@h"
        self.assertEqual(redact_text(text), redact_text(text))

    def test_custom_rules_replace_defaults(self) -> None:
        rule = RedactionRule(name="digits", pattern=re.compile(r"\d+"), replacement="#")
        self.assertEqual(redact_text("a1 b22 bob@x.io", [rule]), ("a# b# bob@x.io", (RuleHit(rule="digits", count=2),)))

    def test_empty_rule_list_changes_nothing(self) -> None:
        self.assertEqual(redact_text("Bearer abc", []), ("Bearer abc", ()))

    def test_rules_apply_in_given_order(self) -> None:
        first = RedactionRule(name="a", pattern=re.compile("x"), replacement="y")
        second = RedactionRule(name="b", pattern=re.compile("y"), replacement="z")
        self.assertEqual(redact_text("x", [first, second])[0], "z")
        self.assertEqual(redact_text("x", [second, first])[0], "y")

    def test_default_rules_are_ordered_by_name(self) -> None:
        self.assertEqual([r.name for r in DEFAULT_RULES], ["url_credentials", "bearer_token", "credential_assignment", "email"])

    def test_text_must_be_str(self) -> None:
        for bad in [None, b"Bearer x", 5, ["Bearer x"]]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_text(bad)  # type: ignore[arg-type]

    def test_rules_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("x", "not-rules")  # type: ignore[arg-type]

    def test_each_rule_must_be_redaction_rule(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_text("x", [("name", re.compile("x"), "y")])  # type: ignore[list-item]


class TestRedactionRuleValidation(unittest.TestCase):
    def test_name_must_be_non_empty_str(self) -> None:
        for bad in ["", None, 3]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    RedactionRule(name=bad, pattern=re.compile("x"), replacement="y")  # type: ignore[arg-type]

    def test_pattern_must_be_compiled_regex(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule(name="r", pattern="x", replacement="y")  # type: ignore[arg-type]

    def test_replacement_must_be_str(self) -> None:
        with self.assertRaises(LogRedactError):
            RedactionRule(name="r", pattern=re.compile("x"), replacement=None)  # type: ignore[arg-type]


class TestRedactRecord(unittest.TestCase):
    def test_sensitive_key_value_is_replaced_whole(self) -> None:
        result = redact_record({"password": "hunter2", "user": "bob"})
        self.assertEqual(result.record, {"password": REDACTED, "user": "bob"})
        self.assertEqual(hits_of(result), {"sensitive_key": 1})

    def test_sensitive_key_match_is_case_and_dash_insensitive(self) -> None:
        result = redact_record({"Api-Key": "k1", "AUTHORIZATION": "Basic zzz"})
        self.assertEqual(result.record, {"Api-Key": REDACTED, "AUTHORIZATION": REDACTED})
        self.assertEqual(result.total, 2)

    def test_none_sensitive_value_is_kept_as_none(self) -> None:
        result = redact_record({"token": None})
        self.assertEqual(result.record, {"token": None})
        self.assertEqual(result.hits, ())

    def test_nested_dict_and_list_strings_are_scanned(self) -> None:
        record = {"meta": {"hdr": ["Bearer abc", {"mail": "bob@example.com"}]}}
        result = redact_record(record)
        self.assertEqual(
            result.record,
            {"meta": {"hdr": [f"Bearer {REDACTED}", {"mail": "[REDACTED_EMAIL]"}]}},
        )
        self.assertEqual(hits_of(result), {"bearer_token": 1, "email": 1})

    def test_tuple_values_become_lists(self) -> None:
        self.assertEqual(redact_record({"xs": ("a", "b")}).record, {"xs": ["a", "b"]})

    def test_scalars_pass_through_unchanged(self) -> None:
        record = {"n": 0, "big": 10**30, "f": 1.5, "t": True, "f2": False, "z": None, "s": ""}
        result = redact_record(record)
        self.assertEqual(result.record, record)
        self.assertEqual(result.hits, ())

    def test_output_keys_are_sorted_regardless_of_input_order(self) -> None:
        a = redact_record({"b": 1, "a": 2, "c": 3})
        b = redact_record({"c": 3, "a": 2, "b": 1})
        self.assertEqual(list(a.record), ["a", "b", "c"])
        self.assertEqual(a, b)

    def test_empty_record_gives_empty_result(self) -> None:
        result = redact_record({})
        self.assertEqual(result.record, {})
        self.assertEqual(result.hits, ())
        self.assertEqual(result.total, 0)

    def test_hits_are_in_rule_order_with_sensitive_key_last(self) -> None:
        result = redact_record({"token": "t", "msg": "bob@example.com Bearer abc"})
        self.assertEqual([h.rule for h in result.hits], ["bearer_token", "email", "sensitive_key"])

    def test_custom_sensitive_keys_replace_defaults(self) -> None:
        result = redact_record({"password": "p", "color": "red"}, sensitive_keys=["Color"])
        self.assertEqual(result.record, {"password": "p", "color": REDACTED})

    def test_empty_sensitive_keys_disables_key_rule(self) -> None:
        result = redact_record({"password": "p"}, sensitive_keys=[])
        self.assertEqual(result.record, {"password": "p"})

    def test_custom_rules_are_used(self) -> None:
        rule = RedactionRule(name="digits", pattern=re.compile(r"\d"), replacement="#")
        result = redact_record({"x": "a1"}, rules=[rule])
        self.assertEqual(result.record, {"x": "a#"})
        self.assertEqual(hits_of(result), {"digits": 1})

    def test_input_record_is_not_mutated(self) -> None:
        record = {"password": "p", "nested": {"m": "bob@example.com"}}
        redact_record(record)
        self.assertEqual(record, {"password": "p", "nested": {"m": "bob@example.com"}})

    def test_result_is_frozen_dataclass(self) -> None:
        result = redact_record({})
        with self.assertRaises(Exception):
            result.total = 5  # type: ignore[misc]

    def test_nesting_at_max_depth_is_allowed(self) -> None:
        record: dict = {}
        current = record
        for _ in range(MAX_DEPTH - 1):
            nxt: dict = {}
            current["d"] = nxt
            current = nxt
        current["leaf"] = "ok"
        result = redact_record(record)
        node = result.record
        for _ in range(MAX_DEPTH - 1):
            node = node["d"]
        self.assertEqual(node, {"leaf": "ok"})

    def test_nesting_beyond_max_depth_is_rejected(self) -> None:
        record: dict = {}
        current = record
        for _ in range(MAX_DEPTH + 5):
            nxt: dict = {}
            current["d"] = nxt
            current = nxt
        with self.assertRaises(LogRedactError):
            redact_record(record)

    def test_record_must_be_mapping(self) -> None:
        for bad in [None, [("a", 1)], "text", 3]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record(bad)  # type: ignore[arg-type]

    def test_non_string_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({1: "x"})  # type: ignore[dict-item]

    def test_non_string_nested_key_is_rejected(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({"a": {(1, 2): "x"}})  # type: ignore[dict-item]

    def test_unsupported_value_types_are_rejected(self) -> None:
        for bad in [b"bytes", {1, 2}, object(), 1 + 2j]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"k": bad})

    def test_non_finite_floats_are_rejected(self) -> None:
        for bad in [math.nan, math.inf, -math.inf]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({"k": bad})

    def test_huge_int_is_passed_through_without_conversion(self) -> None:
        big = 10 ** 400
        self.assertEqual(redact_record({"k": big}).record, {"k": big})

    def test_sensitive_key_with_unhashable_value_is_redacted_not_crashed(self) -> None:
        result = redact_record({"token": [1, 2]})
        self.assertEqual(result.record, {"token": REDACTED})

    def test_sensitive_keys_must_be_collection_of_non_empty_strings(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, sensitive_keys="token")  # type: ignore[arg-type]
        for bad in [[""], ["  "], [3], [None], [["token"]]]:
            with self.subTest(bad=bad):
                with self.assertRaises(LogRedactError):
                    redact_record({}, sensitive_keys=bad)  # type: ignore[arg-type]

    def test_rules_argument_validated_for_records(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_record({}, rules=["bad"])  # type: ignore[list-item]

    def test_default_sensitive_keys_are_lowercase_snake(self) -> None:
        for key in DEFAULT_SENSITIVE_KEYS:
            self.assertEqual(key, key.lower())
            self.assertNotIn("-", key)


class TestRedactRecords(unittest.TestCase):
    def test_empty_sequence_gives_empty_tuple(self) -> None:
        self.assertEqual(redact_records([]), ())
        self.assertEqual(redact_records(()), ())

    def test_results_keep_input_order(self) -> None:
        results = redact_records([{"n": 1}, {"n": 2}, {"n": 3}])
        self.assertEqual([r.record["n"] for r in results], [1, 2, 3])

    def test_each_record_is_redacted(self) -> None:
        results = redact_records([{"password": "a"}, {"msg": "bob@example.com"}])
        self.assertEqual(results[0].record, {"password": REDACTED})
        self.assertEqual(results[1].record, {"msg": "[REDACTED_EMAIL]"})

    def test_bad_record_in_batch_raises(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_records([{"ok": 1}, "not-a-record"])  # type: ignore[list-item]

    def test_records_must_be_list_or_tuple(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_records({"a": 1})  # type: ignore[arg-type]
        with self.assertRaises(LogRedactError):
            redact_records(None)  # type: ignore[arg-type]

    def test_sensitive_keys_validated_in_batch(self) -> None:
        with self.assertRaises(LogRedactError):
            redact_records([{}], sensitive_keys=[""])

    def test_batch_accepts_custom_sensitive_keys(self) -> None:
        results = redact_records([{"color": "red"}], sensitive_keys={"color"})
        self.assertEqual(results[0].record, {"color": REDACTED})


if __name__ == "__main__":
    unittest.main()
