import unittest

from repo_ready.http_cache_validator_m23_b05 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_empty_header_yields_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())

    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ())

    def test_parses_request_directives(self) -> None:
        cc = parse_cache_control("max-age=0, min-fresh=10, max-stale=5")
        self.assertEqual((cc.max_age, cc.min_fresh, cc.max_stale), (0, 10, 5))

    def test_tolerates_whitespace_and_empty_members(self) -> None:
        cc = parse_cache_control(" ,  max-age = 10 ,, public ")
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_accepts_quoted_delta_seconds(self) -> None:
        self.assertEqual(parse_cache_control('max-age="30"').max_age, 30)

    def test_quoted_field_names_keep_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", no-cache="Foo"')
        self.assertEqual(cc.private_fields, ("set-cookie", "x-token"))
        self.assertEqual(cc.no_cache_fields, ("foo",))

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_caps_huge_values(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_fractional_and_text_values_are_flagged(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=soon, min-fresh="
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIsNone(cc.min_fresh)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh")
        )

    def test_missing_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))

    def test_parse_delta_seconds_rejects_invalid(self) -> None:
        for value in ("-5", "1.0", "+3", "abc", "", " ", '"-1"', None):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, max-age=10')
        self.assertTrue(cc.private)

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide("max-age=abc", shared=False, age_seconds=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_max_age_does_not_fall_back_to_expires(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=100), 0)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=x, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_request_directive_is_ignored(self) -> None:
        decision = decide("max-age=60", request_header="max-age=-1", shared=False, age_seconds=10)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_invalid_age_header_is_ignored(self) -> None:
        for age in ("-3", "2.5", "abc", -3):
            with self.subTest(age=age):
                self.assertEqual(
                    current_age(request_time=100, response_time=100, now=110, age=age), 10
                )


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)

    def test_s_maxage_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback(self) -> None:
        lifetime = freshness_lifetime(CacheControl(), shared=False, date=1000, expires=1300)
        self.assertEqual(lifetime, 300)

    def test_expires_in_past_is_zero(self) -> None:
        lifetime = freshness_lifetime(CacheControl(), shared=False, date=1000, expires=900)
        self.assertEqual(lifetime, 0)

    def test_no_freshness_information_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=150), 50)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=110, date=102, age="30")
        self.assertEqual(age, 30 + 2 + 8)

    def test_apparent_age_from_date(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=40, age=5)
        self.assertEqual(age, 60)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date=500)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide("max-age=60", shared=False, age_seconds=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", shared=False, age_seconds=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, shared=True, age_seconds=50).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age_seconds=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, immutable, public"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(header, shared=shared, age_seconds=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide("max-age=600", request_header="No-Store", shared=False, age_seconds=0)
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True, age_seconds=0).action, BYPASS)
        self.assertEqual(
            decide("private, max-age=60", shared=False, age_seconds=0).action, STORE_FRESH
        )

    def test_qualified_private_does_not_bypass_shared_cache(self) -> None:
        decision = decide('private="Set-Cookie", max-age=60', shared=True, age_seconds=0)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        decision = decide("no-cache, max-age=60", shared=False, age_seconds=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_revalidates_fresh_response(self) -> None:
        decision = decide("max-age=60", request_header="no-cache", shared=False, age_seconds=0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        decision = decide(
            "max-age=60, immutable", request_header="no-cache", shared=False, age_seconds=0
        )
        self.assertEqual(decision.action, STORE_FRESH)

    def test_immutable_still_revalidates_when_stale(self) -> None:
        decision = decide("max-age=60, immutable", shared=False, age_seconds=61)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_max_age_limits_freshness(self) -> None:
        decision = decide("max-age=600", request_header="max-age=30", shared=False, age_seconds=31)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_min_fresh_limits_freshness(self) -> None:
        decision = decide("max-age=60", request_header="min-fresh=30", shared=False, age_seconds=40)
        self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=False, age_seconds=59).action, STORE_FRESH)
        self.assertEqual(decide(header, shared=False, age_seconds=60).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age_seconds=90).action, SERVE_STALE)
        self.assertEqual(decide(header, shared=False, age_seconds=91).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(header, shared=False, age_seconds=70).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_s_maxage_in_shared_cache(self) -> None:
        header = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, shared=True, age_seconds=70).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_request_no_cache(self) -> None:
        decision = decide(
            "max-age=60, stale-while-revalidate=30",
            request_header="no-cache",
            shared=False,
            age_seconds=70,
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide("max-age=60", shared=False, age_seconds=-5)
        self.assertEqual((decision.action, decision.current_age), (STORE_FRESH, 0))

    def test_expires_used_when_no_max_age(self) -> None:
        decision = decide("public", shared=True, age_seconds=10, date=0, expires=100)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30",)
        first = decide(*args, shared=True, age_seconds=75)
        self.assertEqual(first, decide(*args, shared=True, age_seconds=75))


if __name__ == "__main__":
    unittest.main()
