import unittest

from repo_ready.http_cache_validator_m23_a05 import (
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
    def test_none_and_empty_yield_defaults(self) -> None:
        for header in (None, "", "   ", " , ,"):
            cc = parse_cache_control(header)
            self.assertEqual(cc, CacheControl())

    def test_response_directives_parsed(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120, stale-while-revalidate=30, immutable, public")
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.public)
        self.assertEqual(cc.errors, ())

    def test_case_insensitive_names_and_flags(self) -> None:
        cc = parse_cache_control("MAX-AGE=5, No-Cache, NO-STORE, Private, Must-Revalidate, Proxy-Revalidate")
        self.assertEqual(cc.max_age, 5)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.private)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)

    def test_request_directives_parsed(self) -> None:
        cc = parse_cache_control("max-stale, min-fresh=10, max-age=0, only-if-cached, no-transform")
        self.assertEqual(cc.max_stale, float("inf"))
        self.assertEqual(cc.min_fresh, 10)
        self.assertEqual(cc.max_age, 0)
        self.assertTrue(cc.only_if_cached)
        self.assertTrue(cc.no_transform)

    def test_max_stale_with_value(self) -> None:
        self.assertEqual(parse_cache_control("max-stale=30").max_stale, 30)

    def test_quoted_field_list_does_not_split_and_applies_flag(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age=7')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 7)
        self.assertEqual(cc.errors, ())

    def test_private_with_field_list(self) -> None:
        cc = parse_cache_control('private="Set-Cookie"')
        self.assertTrue(cc.private)

    def test_quoted_numeric_value_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_unknown_directive_recorded_not_fatal(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=3")
        self.assertEqual(cc.max_age, 3)
        self.assertEqual(cc.errors, ("unknown directive: x-custom",))

    def test_non_string_header_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            parse_cache_control(60)  # type: ignore[arg-type]


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_max_age_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.errors, ("invalid max-age value: '-1'",))

    def test_non_integer_values_rejected(self) -> None:
        for header in ("max-age=1.5", "max-age=abc", "max-age=", "s-maxage=1e3", "min-fresh=+5"):
            cc = parse_cache_control(header)
            self.assertEqual(len(cc.errors), 1, header)
            self.assertIsNone(cc.max_age)
            self.assertIsNone(cc.s_maxage)
            self.assertIsNone(cc.min_fresh)

    def test_missing_value_rejected(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.errors, ("max-age requires a value",))

    def test_duplicate_numeric_keeps_first(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.errors, ("duplicate directive: max-age",))

    def test_duplicate_max_stale_keeps_first(self) -> None:
        cc = parse_cache_control("max-stale, max-stale=5")
        self.assertEqual(cc.max_stale, float("inf"))
        self.assertEqual(cc.errors, ("duplicate directive: max-stale",))

    def test_malformed_does_not_break_other_directives(self) -> None:
        cc = parse_cache_control("max-age=-5, no-store, stale-while-revalidate=x")
        self.assertTrue(cc.no_store)
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.errors), 2)

    def test_parse_age_rejects_malformed(self) -> None:
        self.assertIsNone(parse_age(None))
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("2.5"))
        self.assertIsNone(parse_age("soon"))
        self.assertIsNone(parse_age(""))
        self.assertEqual(parse_age(" 42 "), 42)
        self.assertEqual(parse_age('"7"'), 7)

    def test_malformed_age_header_is_ignored_in_current_age(self) -> None:
        age = current_age(age_header="-100", date=1000, request_time=1000, response_time=1000, now=1010)
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_max_age_used_for_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=120")
        self.assertEqual(freshness_lifetime(cc, shared=True), 120)

    def test_s_maxage_zero_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=0")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_no_freshness_directives_gives_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_adds_to_age(self) -> None:
        age = current_age(age_header=None, date=100, request_time=100, response_time=100, now=130)
        self.assertEqual(age, 30)

    def test_age_header_counts(self) -> None:
        age = current_age(age_header="20", date=100, request_time=100, response_time=100, now=105)
        self.assertEqual(age, 25)

    def test_apparent_age_wins_when_larger(self) -> None:
        # Date is 50 s before the response arrived: apparent age 50 > Age 20.
        age = current_age(age_header="20", date=50, request_time=100, response_time=100, now=100)
        self.assertEqual(age, 50)

    def test_missing_date_uses_response_time(self) -> None:
        age = current_age(age_header=None, date=None, request_time=10, response_time=10, now=10)
        self.assertEqual(age, 0)

    def test_negative_resident_time_clamped(self) -> None:
        age = current_age(age_header=None, date=100, request_time=100, response_time=100, now=90)
        self.assertEqual(age, 0)


class TestDecideAction(unittest.TestCase):
    def setUp(self) -> None:
        self.empty = CacheControl()

    def decide(self, req: str, resp: str, *, shared: bool, age: int, freshness: int = None) -> str:
        cc_resp = parse_cache_control(resp)
        if freshness is None:
            freshness = freshness_lifetime(cc_resp, shared=shared)
        return decide_action(
            parse_cache_control(req), cc_resp, shared=shared, freshness=freshness, age=age
        )

    def test_fresh_response_is_stored_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60", shared=False, age=10), STORE_FRESH)

    def test_shared_cache_uses_s_maxage_for_freshness(self) -> None:
        self.assertEqual(self.decide("", "max-age=5, s-maxage=100", shared=True, age=50), STORE_FRESH)
        self.assertEqual(self.decide("", "max-age=5, s-maxage=100", shared=False, age=50), REVALIDATE)

    def test_s_maxage_override_expires_in_shared_cache(self) -> None:
        self.assertEqual(self.decide("", "max-age=300, s-maxage=10", shared=True, age=10), REVALIDATE)

    def test_no_store_precedence_over_stale_while_revalidate(self) -> None:
        resp = "max-age=10, stale-while-revalidate=100, no-store"
        self.assertEqual(self.decide("", resp, shared=False, age=20), BYPASS)

    def test_request_no_store_precedence_over_fresh(self) -> None:
        self.assertEqual(self.decide("no-store", "max-age=60", shared=False, age=0), BYPASS)

    def test_no_store_precedence_over_max_stale(self) -> None:
        self.assertEqual(self.decide("max-stale", "max-age=10, no-store", shared=False, age=20), BYPASS)

    def test_stale_while_revalidate_serves_stale_within_window(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, shared=False, age=35), SERVE_STALE)
        self.assertEqual(self.decide("", resp, shared=False, age=40), SERVE_STALE)

    def test_stale_while_revalidate_window_expires(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30"
        self.assertEqual(self.decide("", resp, shared=False, age=41), REVALIDATE)

    def test_must_revalidate_blocks_stale_serving(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(self.decide("", resp, shared=False, age=20), REVALIDATE)

    def test_proxy_revalidate_blocks_stale_only_in_shared_cache(self) -> None:
        resp = "max-age=10, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(self.decide("", resp, shared=True, age=20), REVALIDATE)
        self.assertEqual(self.decide("", resp, shared=False, age=20), SERVE_STALE)

    def test_request_max_stale_allows_stale(self) -> None:
        self.assertEqual(self.decide("max-stale=15", "max-age=10", shared=False, age=20), SERVE_STALE)
        self.assertEqual(self.decide("max-stale=5", "max-age=10", shared=False, age=20), REVALIDATE)
        self.assertEqual(self.decide("max-stale", "max-age=10", shared=False, age=1000), SERVE_STALE)

    def test_request_max_age_zero_forces_revalidation(self) -> None:
        self.assertEqual(self.decide("max-age=0", "max-age=60", shared=False, age=5), REVALIDATE)

    def test_request_max_age_satisfied(self) -> None:
        self.assertEqual(self.decide("max-age=10", "max-age=60", shared=False, age=5), STORE_FRESH)

    def test_request_min_fresh_requires_remaining_lifetime(self) -> None:
        self.assertEqual(self.decide("min-fresh=20", "max-age=60", shared=False, age=50), REVALIDATE)
        self.assertEqual(self.decide("min-fresh=20", "max-age=60", shared=False, age=10), STORE_FRESH)

    def test_no_cache_forces_revalidation_even_when_fresh(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, no-cache", shared=False, age=0), REVALIDATE)
        self.assertEqual(self.decide("no-cache", "max-age=60", shared=False, age=0), REVALIDATE)

    def test_shared_cache_bypasses_private_response(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, private", shared=True, age=0), BYPASS)
        self.assertEqual(self.decide("", "max-age=60, private", shared=False, age=0), STORE_FRESH)

    def test_public_response_stored_by_shared_cache(self) -> None:
        self.assertEqual(self.decide("", "max-age=60, public", shared=True, age=0), STORE_FRESH)

    def test_stale_without_directives_revalidates(self) -> None:
        self.assertEqual(self.decide("", "", shared=True, age=5), REVALIDATE)

    def test_immutable_fresh_response_stored(self) -> None:
        self.assertEqual(self.decide("", "max-age=31536000, immutable", shared=False, age=100), STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
