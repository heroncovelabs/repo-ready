import unittest

from repo_ready.http_cache_validator_d26o7a_074 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_action,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
    def test_none_and_empty_give_defaults(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , "), CacheControl())

    def test_all_directives_parsed(self):
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, must-revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.must_revalidate)
        self.assertFalse(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_public_directive(self):
        self.assertTrue(parse_cache_control("Public").public)

    def test_names_are_case_insensitive(self):
        cc = parse_cache_control("MAX-AGE=5, S-MaxAge=7, No-Cache, NO-STORE, Immutable")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.s_maxage, 7)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_quoted_values_and_field_lists(self):
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age="10"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)

    def test_unknown_directives_ignored(self):
        cc = parse_cache_control("foo=bar, max-age=3, baz")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.malformed, ())

    def test_first_valid_max_age_wins(self):
        self.assertEqual(parse_cache_control("max-age=1, max-age=9").max_age, 1)

    def test_malformed_negative_value(self):
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_non_integer_values(self):
        cc = parse_cache_control("max-age=1.5, s-maxage=abc, stale-while-revalidate=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_missing_value_and_unicode_digits(self):
        cc = parse_cache_control("max-age, s-maxage=\u0661\u0662")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_non_string_raises_type_error(self):
        with self.assertRaises(TypeError):
            parse_cache_control(123)  # type: ignore[arg-type]


class TestParseAge(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(parse_age("0"), 0)
        self.assertEqual(parse_age(" 42 "), 42)

    def test_invalid_returns_none(self):
        for value in (None, "", "-3", "1e3", "2.0", "x", "+5"):
            self.assertIsNone(parse_age(value), value)


class TestFreshnessLifetime(unittest.TestCase):
    def test_shared_uses_s_maxage_override(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_zero_overrides_max_age(self):
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_lifetime_is_zero(self):
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_simple_resident_time(self):
        age = current_age(now=110, request_time=100, response_time=100, date=100)
        self.assertEqual(age, 10)

    def test_age_header_is_used(self):
        age = current_age(now=100, request_time=100, response_time=100, age_value="30")
        self.assertEqual(age, 30)

    def test_invalid_age_header_treated_as_zero(self):
        for value in ("-5", "abc", "1.5"):
            age = current_age(now=100, request_time=100, response_time=100, age_value=value)
            self.assertEqual(age, 0, value)

    def test_apparent_age_from_date_skew(self):
        age = current_age(now=100, request_time=100, response_time=100, date=40)
        self.assertEqual(age, 60)

    def test_negative_inputs_are_clamped(self):
        age = current_age(now=50, request_time=100, response_time=100, date=200)
        self.assertEqual(age, 0)


class TestDecideAction(unittest.TestCase):
    def setUp(self):
        self.req = CacheControl()

    def test_fresh_is_store_fresh(self):
        resp = parse_cache_control("max-age=60")
        self.assertEqual(decide_action(self.req, resp, age=10, shared=False), STORE_FRESH)

    def test_expired_is_revalidate(self):
        resp = parse_cache_control("max-age=60")
        self.assertEqual(decide_action(self.req, resp, age=60, shared=False), REVALIDATE)

    def test_no_lifetime_is_revalidate(self):
        self.assertEqual(decide_action(self.req, CacheControl(), age=0, shared=True), REVALIDATE)

    def test_s_maxage_override_for_shared_cache(self):
        resp = parse_cache_control("max-age=5, s-maxage=100")
        self.assertEqual(decide_action(self.req, resp, age=50, shared=True), STORE_FRESH)
        self.assertEqual(decide_action(self.req, resp, age=50, shared=False), REVALIDATE)

    def test_no_store_precedence(self):
        resp = parse_cache_control("max-age=600, no-store")
        self.assertEqual(decide_action(self.req, resp, age=0, shared=False), BYPASS)
        req = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide_action(req, fresh, age=0, shared=True), BYPASS)

    def test_no_store_beats_no_cache_and_stale_while_revalidate(self):
        resp = parse_cache_control("no-store, no-cache, stale-while-revalidate=99")
        self.assertEqual(decide_action(self.req, resp, age=1000, shared=False), BYPASS)

    def test_private_response_bypasses_shared_cache_only(self):
        resp = parse_cache_control("private, max-age=60")
        self.assertEqual(decide_action(self.req, resp, age=0, shared=True), BYPASS)
        self.assertEqual(decide_action(self.req, resp, age=0, shared=False), STORE_FRESH)

    def test_no_cache_forces_revalidate(self):
        resp = parse_cache_control("max-age=600, no-cache")
        self.assertEqual(decide_action(self.req, resp, age=0, shared=False), REVALIDATE)
        req = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide_action(req, fresh, age=0, shared=False), REVALIDATE)

    def test_stale_while_revalidate_serves_stale(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_action(self.req, resp, age=70, shared=False), SERVE_STALE)
        self.assertEqual(decide_action(self.req, resp, age=90, shared=False), SERVE_STALE)

    def test_stale_while_revalidate_window_exceeded(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_action(self.req, resp, age=91, shared=False), REVALIDATE)

    def test_must_revalidate_disables_serve_stale(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide_action(self.req, resp, age=70, shared=False), REVALIDATE)

    def test_malformed_swr_does_not_serve_stale(self):
        resp = parse_cache_control("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(decide_action(self.req, resp, age=70, shared=False), REVALIDATE)

    def test_request_max_age_limits_freshness(self):
        req = parse_cache_control("max-age=5")
        resp = parse_cache_control("max-age=600")
        self.assertEqual(decide_action(req, resp, age=4, shared=False), STORE_FRESH)
        self.assertEqual(decide_action(req, resp, age=6, shared=False), REVALIDATE)

    def test_immutable_fresh_response_is_store_fresh(self):
        resp = parse_cache_control("max-age=31536000, immutable")
        self.assertEqual(decide_action(self.req, resp, age=1, shared=True), STORE_FRESH)

    def test_malformed_max_age_is_not_fresh(self):
        resp = parse_cache_control("max-age=-1")
        self.assertEqual(decide_action(self.req, resp, age=0, shared=False), REVALIDATE)


if __name__ == "__main__":
    unittest.main()
