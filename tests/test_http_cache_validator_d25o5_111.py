import unittest

from repo_ready.http_cache_validator_d25o5_111 import (
    BYPASS,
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
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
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
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_first_duplicate_value_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_malformed(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for bad in (None, "", "-3", "+3", "1e3", "٣", "ten"):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        decision = decide("max-age=abc", age=0, shared=False)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_does_not_fall_back_to_max_age(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=-5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        decision = decide("max-age=600", "max-age=oops", age=10, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age_value="-7")
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(decide(header, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(parse_cache_control("public"), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date_value=995, age_value="3"
        )
        # apparent_age = 7, corrected_age_value = 3 + 2 = 5, resident_time = 48
        self.assertEqual(age, 55)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=100, date_value=200)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=100", age=50, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 100)
        self.assertEqual(decision.current_age, 50)

    def test_stale_at_exact_lifetime(self) -> None:
        self.assertEqual(decide("max-age=100", age=100, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, max-age=600, no-cache, stale-while-revalidate=60, immutable"
        for shared in (True, False):
            self.assertEqual(decide(header, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_takes_precedence(self) -> None:
        self.assertEqual(decide("max-age=600", "No-Store", age=0, shared=True).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_always_revalidates(self) -> None:
        self.assertEqual(decide("no-cache, max-age=600", age=0, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable_and_fresh(self) -> None:
        self.assertEqual(decide("max-age=600", "no-cache", age=0, shared=False).action, REVALIDATE)
        immutable = "max-age=600, immutable"
        self.assertEqual(decide(immutable, "no-cache", age=0, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(immutable, "no-cache", age=601, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=600", "max-age=30", age=31, shared=False).action, REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=30", age=30, shared=False).action, STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(header, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(header, age=91, shared=False).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide(header, age=110, shared=True).action, REVALIDATE)
        self.assertEqual(decide(header, age=25, shared=False).action, SERVE_STALE)

    def test_proxy_revalidate_disables_serving_stale_in_shared_cache_only(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, Proxy-Revalidate"
        self.assertEqual(decide(header, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(header, age=70, shared=False).action, SERVE_STALE)

    def test_must_revalidate_disables_serving_stale(self) -> None:
        header = "max-age=60, stale-while-revalidate=30, must-revalidate"
        self.assertEqual(decide(header, age=70, shared=False).action, REVALIDATE)

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1, shared=False)


if __name__ == "__main__":
    unittest.main()
