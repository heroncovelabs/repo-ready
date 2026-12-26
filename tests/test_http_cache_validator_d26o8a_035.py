import unittest

from repo_ready.http_cache_validator_d26o8a_035 import (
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


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitive(self) -> None:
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

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  ,, "), CacheControl())

    def test_quoted_values_and_field_name_arguments(self) -> None:
        cc = parse_cache_control('max-age="30", private="Set-Cookie, X-Id", no-cache="Foo"')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.private)
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.errors, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_rejected(self) -> None:
        for value in ["-1", "abc", "1.5", "", " ", "+5", "1e3", "١٢"]:
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
        self.assertIsNone(parse_delta_seconds(None))

    def test_malformed_directives_reported_not_raised(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=ten, stale-while-revalidate, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(len(cc.errors), 3)

    def test_malformed_max_age_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_malformed_duplicate_does_not_hide_valid_value(self) -> None:
        cc = parse_cache_control("max-age=bad, max-age=40")
        self.assertEqual(cc.max_age, 40)
        self.assertEqual(len(cc.errors), 1)

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="10, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)

    def test_malformed_age_header_treated_as_zero(self) -> None:
        for raw in ["-3", "soon", ""]:
            with self.subTest(raw=raw):
                age = current_age(request_time=100, response_time=100, now=110, age_value=raw)
                self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_only_ignored_by_private_cache(self) -> None:
        cc = parse_cache_control("s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_s_maxage_override_drives_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
        age = current_age(
            request_time=1000, response_time=1002, now=1032, date_value=997, age_value="10"
        )
        self.assertEqual(age, 42)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date_value=900)
        self.assertEqual(age, 100)

    def test_clock_skew_never_negative(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=990, date_value=2000)
        self.assertEqual(age, 0)

    def test_integer_age_value(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age_value=7)
        self.assertEqual(age, 7)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=60, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, s-maxage=600, immutable, stale-while-revalidate=60, no-cache"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("No-Store")
        self.assertEqual(decide(response, request, age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(response, age=0, shared=False).action, REVALIDATE)

    def test_request_directives_force_revalidation(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(
            decide(response, parse_cache_control("no-cache"), age=0, shared=False).action, REVALIDATE
        )
        self.assertEqual(
            decide(response, parse_cache_control("max-age=5"), age=10, shared=False).action,
            REVALIDATE,
        )

    def test_immutable_ignores_request_revalidation_while_fresh(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, request, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=700, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(response, age=91, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_with_s_maxage(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=80, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(response, age=80, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_must_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70, shared=False).action, REVALIDATE)

    def test_proxy_revalidate_applies_to_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(response, age=70, shared=False).action, SERVE_STALE)

    def test_no_freshness_information_revalidates(self) -> None:
        self.assertEqual(decide(CacheControl(), age=0, shared=True).action, REVALIDATE)

    def test_negative_age_is_clamped(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=-5, shared=False)
        self.assertEqual((decision.action, decision.age), (STORE_FRESH, 0))

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(response, age=75, shared=True)
        self.assertEqual(first, decide(response, age=75, shared=True))
        self.assertEqual(first.reason, "within stale-while-revalidate window")


if __name__ == "__main__":
    unittest.main()
