import unittest

from repo_ready.http_cache_validator_d25o6a_047 import (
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

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_quoted_arguments_keep_commas(self) -> None:
        cc = parse_cache_control('private="set-cookie, x-id", max-age="5"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 5)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, foo"), CacheControl())

    def test_huge_delta_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_recorded(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_missing_argument_and_garbage_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age, ="", s-maxage=, ,,"unterminated')
        self.assertEqual(cc.malformed, ("max-age", "s-maxage"))

    def test_non_ascii_digits_are_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age=٣").malformed, ("max-age",))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        decision = decide(None, "max-age=-5", shared=False, age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_in_shared_cache_is_stale(self) -> None:
        decision = decide(None, "max-age=60, s-maxage=x", shared=True, age=1)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        decision = decide(
            None, "max-age=10, stale-while-revalidate=-3", shared=False, age=11
        )
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=1.0", "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_negative_age_argument_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide(None, "max-age=60", shared=False, age=-1)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_minus_date_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=1100, date=1000), 100)
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_max_age_beats_expires(self) -> None:
        cc = parse_cache_control("max-age=5")
        self.assertEqual(freshness_lifetime(cc, shared=False, expires=2000, date=1000), 5)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1004, now=1010, age_value=3
        )
        # corrected_initial_age = max(4, 3 + 2) = 5; resident_time = 6
        self.assertEqual(age, 11)

    def test_clock_skew_never_yields_negative_age(self) -> None:
        age = current_age(date_value=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_decision_for_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            ("No-Store", "max-age=600, public"),
        ):
            with self.subTest(request=request, response=response):
                decision = decide(request, response, shared=False, age=0)
                self.assertEqual(decision.action, BYPASS)

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=60", shared=False, age=0).action, REVALIDATE)

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        decision = decide("no-cache", "max-age=600, immutable", shared=False, age=5)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_request_max_age_forces_revalidation(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=60", shared=False, age=10).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=70).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=True, age=80).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=80).action, REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        header = "max-age=60, must-revalidate, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=70).action, REVALIDATE)

    def test_proxy_revalidate_applies_to_shared_caches_only(self) -> None:
        header = "max-age=60, proxy-revalidate, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=True, age=70).action, REVALIDATE)
        self.assertEqual(decide(None, header, shared=False, age=70).action, SERVE_STALE)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, stale-while-revalidate=10")
        first = decide(*args, shared=True, age=65)
        self.assertEqual(first, decide(*args, shared=True, age=65))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
