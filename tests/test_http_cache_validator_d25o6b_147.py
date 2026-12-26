import unittest

from repo_ready.http_cache_validator_d25o6b_147 import (
    BYPASS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, Immutable, PRIVATE, Public"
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

    def test_missing_header_yields_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control("  , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="10"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.invalid, ())

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, max-age=5").max_age, 5)

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_huge_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "1e3", " - 3"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertEqual(cc.invalid, ("max-age",))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate=-5")
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("s-maxage", "stale-while-revalidate"))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=-10")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        decision = decide(cc, shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn("malformed max-age", decision.reasons)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        cc = parse_cache_control("max-age=100, s-maxage=1.5")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 100)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        response = parse_cache_control("max-age=100")
        request = parse_cache_control("max-age=oops")
        self.assertEqual(decide(response, request, shared=False, age=1).action, REVALIDATE)

    def test_malformed_age_header_is_ignored(self) -> None:
        self.assertIsNone(parse_age("-3"))
        self.assertIsNone(parse_age("ten"))
        self.assertIsNone(parse_age(None))
        self.assertEqual(parse_age("7, 9"), 7)


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 10)
        self.assertEqual(decide(cc, shared=True, age=100).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=100).action, REVALIDATE)

    def test_no_explicit_lifetime_is_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        # apparent_age = 2, corrected_age_value = 10 + 1, resident_time = 20
        age = current_age(date=1000, request_time=1001, response_time=1002, now=1022, age=10)
        self.assertEqual(age, 31)

    def test_current_age_uses_apparent_age_without_age_header(self) -> None:
        age = current_age(date=990, request_time=1000, response_time=1000, now=1005)
        self.assertEqual(age, 15)

    def test_current_age_clamps_clock_skew(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class DecideTest(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=59)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 59)

    def test_response_at_lifetime_is_stale(self) -> None:
        self.assertEqual(decide(parse_cache_control("max-age=60"), shared=False, age=60).action, REVALIDATE)

    def test_no_store_takes_precedence_over_everything(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, immutable, stale-while-revalidate=60, no-cache")
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("no-store")
        decision = decide(response, request, shared=False, age=0)
        self.assertEqual(decision.action, BYPASS)
        self.assertEqual(decision.reasons, ("request no-store forbids caching",))

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(cc, shared=False, age=0).action, STORE_FRESH)

    def test_public_is_storable_by_shared_cache(self) -> None:
        cc = parse_cache_control("public, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0).action, STORE_FRESH)

    def test_response_no_cache_requires_revalidation(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, shared=False, age=0).action, REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=5")
        self.assertEqual(decide(response, no_cache, shared=False, age=1).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, shared=False, age=6).action, REVALIDATE)
        self.assertEqual(decide(response, max_age, shared=False, age=5).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_request_reload(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache, max-age=0")
        self.assertEqual(decide(response, request, shared=False, age=10).action, STORE_FRESH)
        self.assertEqual(decide(response, request, shared=False, age=600).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=False, age=30).action, STORE_FRESH)
        stale = decide(cc, shared=False, age=75)
        self.assertEqual(stale.action, SERVE_STALE)
        self.assertIn("within stale-while-revalidate window", stale.reasons)
        self.assertEqual(decide(cc, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_in_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(cc, shared=True, age=110).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=40).action, REVALIDATE)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=True, age=70), decide(cc, shared=True, age=70))


if __name__ == "__main__":
    unittest.main()
