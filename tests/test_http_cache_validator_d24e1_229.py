import unittest

from repo_ready.http_cache_validator_d24e1_229 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_supported_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_unknown_directives_kept_as_extensions(self) -> None:
        cc = parse_cache_control('Must-Understand, community="UCI"')
        self.assertEqual(cc.extensions, (("must-understand", None), ("community", "UCI")))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_delta_seconds("99999999999999"), MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", "+5", "١"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_argument_is_invalid(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=")
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_garbage_header_does_not_crash(self) -> None:
        cc = parse_cache_control('=,"unterminated, max-age==3,;;')
        self.assertIsInstance(cc, CacheControl)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_invalid_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=-5")
        self.assertEqual(decide(cc, age=12, shared=False).action, REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        self.assertEqual(parse_age("-3"), 0)
        self.assertEqual(parse_age("abc"), 0)
        self.assertEqual(parse_age(None), 0)
        self.assertEqual(parse_age("42"), 42)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)

    def test_no_freshness_information_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1100, date_value=990, age_value=5
        )
        # apparent_age = 12, corrected_age_value = 7, resident_time = 98
        self.assertEqual(age, 110)

    def test_clock_skew_does_not_produce_negative_age(self) -> None:
        age = current_age(request_time=1000, response_time=1000, now=1000, date_value=2000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence_over_everything(self) -> None:
        cc = parse_cache_control(
            "no-store, max-age=600, immutable, public, stale-while-revalidate=60"
        )
        for shared in (True, False):
            decision = decide(cc, age=0, shared=shared)
            self.assertEqual(decision.action, BYPASS)
            self.assertEqual(decision.reason, "no-store")

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        self.assertEqual(decide(response, request, age=0, shared=False).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_requires_revalidation_even_when_fresh(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_fresh_and_stale(self) -> None:
        cc = parse_cache_control("public, max-age=60")
        fresh = decide(cc, age=59, shared=True)
        self.assertEqual(fresh, decide(cc, age=59, shared=True))
        self.assertEqual(fresh.action, STORE_FRESH)
        self.assertEqual(fresh.freshness_lifetime, 60)
        self.assertEqual(fresh.current_age, 59)
        self.assertEqual(decide(cc, age=60, shared=True).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=30, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=75, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=91, shared=False).action, REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(cc, age=70, shared=False).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        cc = parse_cache_control("s-maxage=60, max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(cc, age=70, shared=False).action, SERVE_STALE)

    def test_request_no_cache_and_max_age_force_revalidation(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("No-Cache")
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(decide(response, no_cache, age=5, shared=False).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, age=20, shared=False).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, age=5, shared=False).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(decide(response, request, age=100, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(response, request, age=600, shared=False).action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
