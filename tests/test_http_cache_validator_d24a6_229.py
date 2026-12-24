import unittest

from repo_ready.http_cache_validator_d24a6_229 import (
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
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "public, max-age=60, s-maxage=300, stale-while-revalidate=30, "
            "immutable, no-cache, no-store, private"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=300,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, PUBLIC")
        self.assertEqual((cc.max_age, cc.s_maxage), (10, 20))
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_none_mean_no_directives(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_field_lists(self) -> None:
        cc = parse_cache_control('max-age="15", private="Set-Cookie, X-Id", no-cache')
        self.assertEqual(cc.max_age, 15)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=7")
        self.assertEqual(cc, CacheControl(max_age=7))

    def test_huge_values_are_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_malformed_delta_seconds_are_recorded(self) -> None:
        for value in ("-5", "1.5", "abc", "", '"-1"'):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.malformed, ("max-age",))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-1")
        self.assertEqual(cc.malformed, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=5 6, "oops", =, no-store')
        self.assertTrue(cc.no_store)
        self.assertIsNone(cc.max_age)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(decide(response, age=0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_ignored_by_private_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(freshness_lifetime(response, shared=True), 0)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        response = parse_cache_control("max-age=60")
        request = parse_cache_control("max-age=-1")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)


class FreshnessLifetimeTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(decide(response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, age=120, shared=False).action, REVALIDATE)

    def test_no_freshness_information_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class CurrentAgeTest(unittest.TestCase):
    def test_follows_rfc_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1100, age_value="10"
        )
        # apparent 5, corrected age 10 + 3 delay = 13, resident 95.
        self.assertEqual(age, 108)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for value in ("-3", "abc", "1.5", -3):
            with self.subTest(value=value):
                age = current_age(
                    date_value=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1020,
                    age_value=value,
                )
                self.assertEqual(age, 20)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("max-age=600, immutable, no-cache, no-store")
        self.assertEqual(decide(response, age=0, shared=False).action, BYPASS)
        request = parse_cache_control("NO-STORE")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(fresh, request, age=0, shared=True).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        response = parse_cache_control("max-age=60")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=5")
        self.assertEqual(decide(response, no_cache, age=1, shared=False).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, age=10, shared=False).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, age=5, shared=False).action, STORE_FRESH)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        response = parse_cache_control("max-age=60, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=60, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90, shared=False).action, REVALIDATE)

    def test_stale_without_window_revalidates(self) -> None:
        response = parse_cache_control("max-age=60")
        decision = decide(response, age=61, shared=False)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.reason, "response is stale")

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("s-maxage=30, stale-while-revalidate=10")
        first = decide(response, age=35, shared=True)
        self.assertEqual(first, decide(response, age=35, shared=True))
        self.assertEqual(first.action, SERVE_STALE)


if __name__ == "__main__":
    unittest.main()
