import unittest

from repo_ready.http_cache_validator_d26o7b_199 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    StoredResponse,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)

T0 = 1_700_000_000


def stored(cache_control, *, age=None, date=T0, expires=None):
    return StoredResponse(
        cache_control=cache_control,
        request_time=T0,
        response_time=T0,
        date=date,
        expires=expires,
        age=age,
    )


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self):
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC, "
            "Must-Revalidate, Proxy-Revalidate"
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
                must_revalidate=True,
                proxy_revalidate=True,
            ),
        )

    def test_empty_and_missing_headers(self):
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_fields(self):
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", public')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self):
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self):
        self.assertEqual(parse_cache_control("foo=bar, x-ext"), CacheControl())

    def test_large_values_clamped(self):
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds(self):
        for value in (None, "", "-1", "1.5", "abc", "+5", " ", '"', "\N{ARABIC-INDIC DIGIT ONE}"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_age_directives_recorded(self):
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=soon"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid,
            frozenset({"max-age", "s-maxage", "stale-while-revalidate"}),
        )

    def test_directive_without_value_is_malformed(self):
        self.assertEqual(parse_cache_control("max-age").invalid, frozenset({"max-age"}))

    def test_garbage_does_not_crash(self):
        for header in ('"unterminated, max-age=5', "===,,=", 'max-age="1\\"2"'):
            with self.subTest(header=header):
                parse_cache_control(header)

    def test_malformed_max_age_forces_revalidation(self):
        decision = decide(None, stored("max-age=-1"), now=T0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIsNone(decision.freshness_lifetime)

    def test_malformed_s_maxage_forces_revalidation_in_shared_cache(self):
        response = stored("max-age=600, s-maxage=abc")
        self.assertEqual(decide(None, response, now=T0, shared=True).action, REVALIDATE)
        self.assertEqual(
            decide(None, response, now=T0, shared=False).action, STORE_FRESH
        )

    def test_malformed_age_header_forces_revalidation(self):
        decision = decide(None, stored("max-age=600", age="-3"), now=T0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIsNone(decision.current_age)

    def test_malformed_request_max_age_ignored(self):
        decision = decide("max-age=x", stored("max-age=600"), now=T0 + 10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self):
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self):
        cc = parse_cache_control("max-age=60")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 999), 60
        )

    def test_expires_fallback_and_default(self):
        cc = CacheControl()
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 + 50), 50
        )
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=T0, expires=T0 - 50), 0
        )
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_rfc_age_calculation(self):
        # apparent age 5, corrected Age 10 + delay 2 = 12, resident 20.
        self.assertEqual(
            current_age(
                age_value=10,
                request_time=T0,
                response_time=T0 + 2,
                now=T0 + 22,
                date=T0 - 3,
            ),
            32,
        )

    def test_apparent_age_never_negative(self):
        self.assertEqual(
            current_age(
                age_value=0, request_time=T0, response_time=T0, now=T0 + 4, date=T0 + 100
            ),
            4,
        )

    def test_age_header_counts_in_decision(self):
        decision = decide(None, stored("max-age=60", age="45"), now=T0 + 20, shared=False)
        self.assertEqual(decision.current_age, 65)
        self.assertEqual(decision.action, REVALIDATE)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self):
        decision = decide(None, stored("max-age=60"), now=T0 + 59, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_stale_at_lifetime_boundary(self):
        self.assertEqual(
            decide(None, stored("max-age=60"), now=T0 + 60, shared=False).action,
            REVALIDATE,
        )

    def test_s_maxage_override_in_decision(self):
        response = stored("max-age=10, s-maxage=100")
        self.assertEqual(decide(None, response, now=T0 + 50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, response, now=T0 + 50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self):
        for request, response in (
            (None, "no-store, max-age=600, immutable"),
            ("no-store", "max-age=600, public"),
            (None, "No-Cache, NO-STORE, stale-while-revalidate=60"),
        ):
            with self.subTest(request=request, response=response):
                for shared in (True, False):
                    decision = decide(request, stored(response), now=T0, shared=shared)
                    self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self):
        response = stored("private, max-age=60")
        self.assertEqual(decide(None, response, now=T0, shared=True).action, BYPASS)
        self.assertEqual(decide(None, response, now=T0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self):
        decision = decide(None, stored("no-cache, max-age=600, immutable"), now=T0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_max_age(self):
        response = stored("max-age=600")
        self.assertEqual(decide("no-cache", response, now=T0, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=5", response, now=T0 + 10, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=5", response, now=T0 + 5, shared=False).action, STORE_FRESH)

    def test_immutable_ignores_request_revalidation_while_fresh(self):
        response = stored("max-age=600, immutable")
        self.assertEqual(decide("no-cache", response, now=T0, shared=False).action, STORE_FRESH)
        self.assertEqual(decide("max-age=0", response, now=T0 + 1, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(None, response, now=T0 + 600, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self):
        response = stored("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(None, response, now=T0 + 60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(None, response, now=T0 + 89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(None, response, now=T0 + 90, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_requirements(self):
        cases = (
            ("max-age=60, stale-while-revalidate=30, must-revalidate", False),
            ("max-age=60, stale-while-revalidate=30, proxy-revalidate", True),
            ("s-maxage=60, stale-while-revalidate=30", True),
        )
        for header, shared in cases:
            with self.subTest(header=header):
                decision = decide(None, stored(header), now=T0 + 70, shared=shared)
                self.assertEqual(decision.action, REVALIDATE)

    def test_stale_while_revalidate_allowed_for_proxy_revalidate_in_private_cache(self):
        response = stored("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(None, response, now=T0 + 70, shared=False).action, SERVE_STALE)

    def test_request_no_cache_prevents_serving_stale(self):
        response = stored("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide("no-cache", response, now=T0 + 70, shared=False).action, REVALIDATE)

    def test_malformed_stale_while_revalidate_ignored(self):
        response = stored("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(decide(None, response, now=T0 + 70, shared=False).action, REVALIDATE)

    def test_no_freshness_information_revalidates(self):
        self.assertEqual(decide(None, stored(None), now=T0, shared=True).action, REVALIDATE)

    def test_decisions_are_deterministic(self):
        response = stored("max-age=60, stale-while-revalidate=30", age="5")
        first = decide("max-age=100", response, now=T0 + 70, shared=True)
        self.assertEqual(first, decide("max-age=100", response, now=T0 + 70, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
