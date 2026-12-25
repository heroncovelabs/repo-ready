import unittest

from repo_ready.http_cache_validator_d25o5_147 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, Immutable, Private, PUBLIC"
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
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_arguments_do_not_split_header(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.malformed, ())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=500, community=UCI")
        self.assertEqual(cc.max_age, 5)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds(self) -> None:
        for value in ("-1", "1.5", "abc", "", None, "1e3", '"5"x', "١"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_directives_recorded_without_crashing(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate, public")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_forces_revalidation(self) -> None:
        decision = decide_cache_action(None, "max-age=abc", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertEqual(decision.freshness_lifetime, 0)

    def test_malformed_s_maxage_only_matters_to_shared_caches(self) -> None:
        header = "max-age=60, s-maxage=-1"
        self.assertEqual(decide_cache_action(None, header, shared=True, age=0).action, REVALIDATE)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=0).action, STORE_FRESH)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide_cache_action("max-age=oops", "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_malformed_stale_while_revalidate_disables_stale_serving(self) -> None:
        decision = decide_cache_action(None, "max-age=10, stale-while-revalidate=-3", shared=False, age=11)
        self.assertEqual(decision.action, REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_falls_back_to_expires_minus_date(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=1300, date=1000), 300)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=900, date=1000), 0)
        self.assertEqual(freshness_lifetime(CacheControl(max_age=5), shared=False, expires=1300, date=1000), 5)

    def test_no_source_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 30
        age = current_age(date=995, request_time=998, response_time=1000, now=1030, age=10)
        self.assertEqual(age, 42)

    def test_apparent_age_dominates_and_clock_skew_clamped(self) -> None:
        self.assertEqual(current_age(date=900, request_time=1000, response_time=1000, now=1000), 100)
        self.assertEqual(current_age(date=1100, request_time=1000, response_time=1000, now=1000), 0)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide_cache_action(None, "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_s_maxage_override_changes_shared_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide_cache_action(None, header, shared=True, age=50).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cases = [
            (None, "no-store, max-age=600, immutable, stale-while-revalidate=60"),
            ("no-store", "max-age=600, public"),
            (None, "No-Cache, NO-STORE"),
        ]
        for request, response in cases:
            for shared in (True, False):
                with self.subTest(request=request, response=response, shared=shared):
                    self.assertEqual(decide_cache_action(request, response, shared=shared, age=0).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide_cache_action(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(decide_cache_action(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide_cache_action(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide_cache_action("no-cache", "max-age=60", shared=False, age=5).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=3", "max-age=60", shared=False, age=5).action, REVALIDATE)
        self.assertEqual(decide_cache_action("max-age=5", "max-age=60", shared=False, age=5).action, STORE_FRESH)

    def test_immutable_fresh_response_skips_request_revalidation(self) -> None:
        decision = decide_cache_action("no-cache", "max-age=60, immutable", shared=False, age=5)
        self.assertEqual(decision.action, STORE_FRESH)
        stale = decide_cache_action("no-cache", "max-age=60, immutable", shared=False, age=60)
        self.assertEqual(stale.action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action(None, header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=89).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        header = "max-age=10, s-maxage=100, stale-while-revalidate=20"
        self.assertEqual(decide_cache_action(None, header, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(decide_cache_action(None, header, shared=False, age=110).action, REVALIDATE)

    def test_request_no_cache_blocks_stale_serving(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide_cache_action("no-cache", header, shared=False, age=70).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=60, s-maxage=30, stale-while-revalidate=10")
        first = decide_cache_action(*args, shared=True, age=35)
        self.assertEqual(first, decide_cache_action(*args, shared=True, age=35))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
