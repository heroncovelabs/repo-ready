import unittest

from repo_ready.http_cache_validator_d26o8a_123 import (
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
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_may_contain_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age=10')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_quoted_delta_seconds_accepted(self) -> None:
        self.assertEqual(parse_cache_control('max-age="15"').max_age, 15)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("community=UCI, max-age=1").max_age, 1)

    def test_revalidate_flags(self) -> None:
        cc = parse_cache_control("must-revalidate, proxy-revalidate")
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)


class MalformedHeaderTest(unittest.TestCase):
    def test_rejects_negative_and_non_integer_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_or_empty_value_is_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age").malformed, ("max-age",))
        self.assertEqual(parse_cache_control("max-age=").malformed, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('"', "=,=", 'max-age="', "max-age=1e3", "max-age=١٢", ";;"):
            with self.subTest(header=header):
                self.assertIsNone(parse_cache_control(header).max_age)

    def test_delta_seconds_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)
        self.assertIsNone(parse_delta_seconds(None))
        self.assertIsNone(parse_delta_seconds("+5"))

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide(None, "max-age=-10", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_request_max_age_ignored(self) -> None:
        decision = decide("max-age=oops", "max-age=60", age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_serving_stale(self) -> None:
        decision = decide(None, "max-age=10, stale-while-revalidate=-5", age=12, shared=False)
        self.assertEqual(decision.action, REVALIDATE)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=False), 60)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime("public", shared=True), 0)

    def test_accepts_parsed_cache_control(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(max_age=7), shared=False), 7)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=130), 30)

    def test_age_header_and_response_delay(self) -> None:
        age = current_age(request_time=100, response_time=102, now=110, date=101, age="20")
        # corrected_initial_age = max(1, 20 + 2) = 22; resident = 8
        self.assertEqual(age, 30)

    def test_apparent_age_from_date(self) -> None:
        self.assertEqual(current_age(request_time=100, response_time=100, now=100, date=40), 60)

    def test_integer_age_header(self) -> None:
        self.assertEqual(current_age(request_time=0, response_time=0, now=0, age=5), 5)

    def test_malformed_age_header_ignored(self) -> None:
        for bad in ("-5", "3.2", "abc", -5):
            with self.subTest(age=bad):
                self.assertEqual(
                    current_age(request_time=0, response_time=0, now=10, age=bad), 10
                )

    def test_clock_skew_never_negative(self) -> None:
        self.assertEqual(current_age(request_time=50, response_time=40, now=30, date=90), 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", age=30, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60, shared=False).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, response, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        self.assertEqual(decide(None, response, age=0, shared=False).action, BYPASS)
        self.assertEqual(decide("No-Store", "max-age=600", age=0, shared=True).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", age=0, shared=False).action, STORE_FRESH
        )

    def test_public_shared_cache(self) -> None:
        self.assertEqual(decide(None, "public, max-age=60", age=1, shared=True).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=60", age=0, shared=False).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", response, age=700, shared=False).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=0", "max-age=60", age=5, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=10", "max-age=60", age=5, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=70, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=90, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(None, response, age=70, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_for_shared_by_proxy_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(None, response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(None, response, age=70, shared=False).action, SERVE_STALE)

    def test_stale_while_revalidate_blocked_for_shared_by_s_maxage(self) -> None:
        response = "s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=70, shared=True).action, REVALIDATE)

    def test_request_no_cache_overrides_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide("no-cache", response, age=70, shared=False).action, REVALIDATE)

    def test_deterministic(self) -> None:
        args = ("max-age=5", "max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(*args, age=70, shared=False), decide(*args, age=70, shared=False)
        )


if __name__ == "__main__":
    unittest.main()
