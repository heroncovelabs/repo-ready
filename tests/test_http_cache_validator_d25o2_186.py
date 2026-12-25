import unittest

from repo_ready.http_cache_validator_d25o2_186 import (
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

NO_REQUEST = CacheControl()


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_supported_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=120, stale-while-revalidate=30, "
            "no-cache, no-store, immutable, private"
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

    def test_directive_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_missing_or_empty_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_ignores_unknown_directives(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, Vary"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_large_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_dropped(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, no-cache"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.no_cache)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        cc = parse_cache_control("max-age=10, max-age=20, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_identical_duplicates_are_accepted(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, MAX-AGE=10").max_age, 10)

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('==,"unterminated, max-age=="5", \\')
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-1")
        decision = decide(NO_REQUEST, response, age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for value in (None, "", "-1", "+1", "1e3", "٣", '"'):
            self.assertIsNone(parse_delta_seconds(value), value)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)

    def test_private_cache_ignores_s_maxage(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_shared_cache_falls_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=bad")
        self.assertEqual(freshness_lifetime(cc, shared=True), 60)

    def test_no_directive_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(now=1030, response_time=1000), 30)

    def test_uses_age_header_and_response_delay(self) -> None:
        age = current_age(
            now=1010, response_time=1000, request_time=998, age_header="5"
        )
        self.assertEqual(age, 5 + 2 + 10)

    def test_apparent_age_from_date_wins_when_larger(self) -> None:
        age = current_age(now=1000, response_time=1000, date=900, age_header=10)
        self.assertEqual(age, 100)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-3", "abc", -3):
            self.assertEqual(
                current_age(now=1005, response_time=1000, age_header=header), 5
            )

    def test_clock_skew_never_produces_negative_age(self) -> None:
        self.assertEqual(current_age(now=900, response_time=1000, date=2000), 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(NO_REQUEST, response, age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 10)

    def test_stale_response_is_revalidated(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(
            decide(NO_REQUEST, response, age=60, shared=False).action, REVALIDATE
        )

    def test_s_maxage_override_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100")
        self.assertEqual(
            decide(NO_REQUEST, response, age=50, shared=True).action, STORE_FRESH
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=50, shared=False).action, REVALIDATE
        )

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            self.assertEqual(
                decide(NO_REQUEST, response, age=0, shared=shared).action, BYPASS
            )

    def test_request_no_store_bypasses(self) -> None:
        request = parse_cache_control("NO-STORE")
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, response, age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_only_shared_cache(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(
            decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH
        )

    def test_response_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=600, immutable")
        self.assertEqual(
            decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE
        )

    def test_request_no_cache_forces_revalidation(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(request, response, age=0, shared=False).action, REVALIDATE
        )

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide(request, response, age=10, shared=False).action, STORE_FRESH
        )
        self.assertEqual(
            decide(request, response, age=600, shared=False).action, REVALIDATE
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(request, response, age=10, shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide(request, response, age=5, shared=False).action, STORE_FRESH
        )

    def test_malformed_request_max_age_is_ignored(self) -> None:
        request = parse_cache_control("max-age=-1")
        response = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(request, response, age=10, shared=False).action, STORE_FRESH
        )

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(
            decide(NO_REQUEST, response, age=75, shared=False).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=90, shared=False).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=91, shared=False).action, REVALIDATE
        )

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = parse_cache_control(
            "max-age=10, s-maxage=100, stale-while-revalidate=20"
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=110, shared=True).action, SERVE_STALE
        )
        self.assertEqual(
            decide(NO_REQUEST, response, age=110, shared=False).action, REVALIDATE
        )

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=-30")
        self.assertEqual(
            decide(NO_REQUEST, response, age=70, shared=False).action, REVALIDATE
        )

    def test_decision_is_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, age=75, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, age=75, shared=True))
        self.assertTrue(first.reason)


if __name__ == "__main__":
    unittest.main()
