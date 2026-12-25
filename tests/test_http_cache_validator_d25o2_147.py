import unittest

from repo_ready.http_cache_validator_d25o2_147 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)


class TestParseCacheControl(unittest.TestCase):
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

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_extensions(self) -> None:
        cc = parse_cache_control('private="set-cookie, x-id", max-age="10", foo=bar')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.extensions, {"foo": "bar"})

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-5", "1.5", "abc", "", "1e3"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}, s-maxage={value}")
                self.assertIsNone(cc.max_age)
                self.assertIsNone(cc.s_maxage)
                self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_bare_delta_directive_is_malformed(self) -> None:
        cc = parse_cache_control("max-age")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_conflicting_duplicates_are_malformed(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=5").max_age, 5)
        cc = parse_cache_control("max-age=5, max-age=10")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_unbalanced_quote_marks_whole_header_malformed(self) -> None:
        cc = parse_cache_control('max-age="5, no-store')
        self.assertFalse(cc.no_store)
        self.assertEqual(cc.malformed, ("cache-control",))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_malformed_max_age_means_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=2000, date=1000), 0)

    def test_malformed_s_maxage_means_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1004, now=1010, age_header="5"
        )
        # corrected_initial_age = max(4, 5 + 2) = 7; resident_time = 6
        self.assertEqual(age, 13)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for header in ("-3", "abc", "2.5", None):
            with self.subTest(header=header):
                age = current_age(
                    date_value=1000,
                    request_time=1000,
                    response_time=1000,
                    now=1010,
                    age_header=header,
                )
                self.assertEqual(age, 10)

    def test_rejects_out_of_order_times(self) -> None:
        with self.assertRaises(ValueError):
            current_age(date_value=0, request_time=10, response_time=5, now=20)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", age=60).action, REVALIDATE)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "max-age=600, immutable, stale-while-revalidate=60, no-store"
        self.assertEqual(decide(header, age=0).action, BYPASS)
        self.assertEqual(decide("max-age=600", "no-store", age=0).action, BYPASS)
        self.assertEqual(decide("no-cache, NO-STORE", age=0).action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60", age=0).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60", age=0).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "no-cache", age=0).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        self.assertEqual(decide("max-age=60", "max-age=5", age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-age=20", age=10).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        self.assertEqual(decide("max-age=60, immutable", "no-cache", age=10).action, STORE_FRESH)
        self.assertEqual(decide("max-age=60, immutable", "no-cache", age=70).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(header, age=30).action, STORE_FRESH)
        self.assertEqual(decide(header, age=75).action, SERVE_STALE)
        self.assertEqual(decide(header, age=90).action, REVALIDATE)

    def test_malformed_max_age_is_stale_and_reported(self) -> None:
        decision = decide("max-age=-60", age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertIn("max-age: malformed directive ignored", decision.reasons)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=1.5", age=70).action, REVALIDATE
        )

    def test_garbage_headers_do_not_crash(self) -> None:
        for header in ('"', "=,=", "max-age==5", "\x00\x01", "max-age=99999999999999999999"):
            with self.subTest(header=header):
                decision = decide(header, header, age=1)
                self.assertIn(decision.action, (STORE_FRESH, REVALIDATE))

    def test_rejects_negative_age(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1)


if __name__ == "__main__":
    unittest.main()
