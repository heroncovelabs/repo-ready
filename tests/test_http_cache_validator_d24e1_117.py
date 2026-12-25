import unittest

from repo_ready.http_cache_validator_d24e1_117 import (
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
    def test_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public, must-revalidate"
        )
        self.assertEqual(
            cc,
            CacheControl(
                max_age=60,
                s_maxage=120,
                stale_while_revalidate=30,
                no_cache=True,
                no_store=True,
                must_revalidate=True,
                immutable=True,
                private=True,
                public=True,
            ),
        )

    def test_case_insensitive_names(self) -> None:
        cc = parse_cache_control("MAX-AGE=10, S-MaxAge=20, No-Store, PUBLIC")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.public)

    def test_empty_and_none(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="300", no-cache="Set-Cookie, Vary", private')
        self.assertEqual(cc.max_age, 300)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.malformed, ())

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("x-custom=1, max-age=5, community=\"UCI\"")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=50").max_age, 5)

    def test_large_value_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_directive_without_value(self) -> None:
        cc = parse_cache_control("max-age, max-age=")
        self.assertEqual(cc.malformed, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ['max-age="', "=,=,", 'no-cache="unterminated', "max-age=١"]:
            with self.subTest(header=header):
                decision = decide(header, header, age=0)
                self.assertIn(decision.action, (STORE_FRESH, REVALIDATE))

    def test_malformed_max_age_is_stale(self) -> None:
        decision = decide(None, "max-age=-10", age=0)
        self.assertEqual(decision.freshness_lifetime, 0)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60"), 60)

    def test_malformed_stale_while_revalidate_ignored(self) -> None:
        self.assertEqual(
            decide(None, "max-age=10, stale-while-revalidate=-5", age=12).action,
            REVALIDATE,
        )

    def test_malformed_request_max_age_revalidates(self) -> None:
        self.assertEqual(decide("max-age=1.0", "max-age=60", age=0).action, REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        for bad in ("-1", "1e3", "", " ", None, -3, True, "+5"):
            with self.subTest(value=bad):
                self.assertIsNone(parse_delta_seconds(bad))


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600", shared=True), 600)
        self.assertEqual(freshness_lifetime("max-age=600, s-maxage=0", shared=True), 0)

    def test_private_cache_ignores_s_maxage(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=600"), 60)
        self.assertEqual(freshness_lifetime("s-maxage=600"), 0)

    def test_no_directives(self) -> None:
        self.assertEqual(freshness_lifetime(None, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_resident_time_only(self) -> None:
        self.assertEqual(current_age(response_time=1000, now=1030), 30)

    def test_rfc_calculation(self) -> None:
        age = current_age(
            request_time=1000,
            response_time=1002,
            date=995,
            age_header="3",
            now=1010,
        )
        # apparent_age=7, corrected_age_value=3+2=5, initial=7, resident=8
        self.assertEqual(age, 15)

    def test_age_header_used_when_larger(self) -> None:
        age = current_age(response_time=1000, date=1000, age_header=100, now=1000)
        self.assertEqual(age, 100)

    def test_malformed_age_header_ignored(self) -> None:
        for header in ("-5", "abc", "1.5"):
            with self.subTest(header=header):
                self.assertEqual(
                    current_age(response_time=1000, now=1010, age_header=header), 10
                )

    def test_clock_skew_clamped(self) -> None:
        self.assertEqual(current_age(response_time=1000, date=2000, now=1000), 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(None, "max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response(self) -> None:
        self.assertEqual(decide(None, "max-age=60", age=60).action, REVALIDATE)

    def test_s_maxage_override_shared_vs_private(self) -> None:
        response = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, response, age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(None, response, age=50).action, REVALIDATE)

    def test_no_store_precedence(self) -> None:
        response = "no-store, max-age=600, public, immutable, stale-while-revalidate=60"
        self.assertEqual(decide(None, response, age=0).action, BYPASS)
        self.assertEqual(decide(None, "No-Cache, NO-STORE", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide("no-store", "max-age=600", age=0).action, BYPASS)

    def test_private_response(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(None, "private, max-age=60", age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=600", age=0).action, REVALIDATE)

    def test_request_no_cache(self) -> None:
        self.assertEqual(decide("no-cache", "max-age=600", age=0).action, REVALIDATE)

    def test_immutable_ignores_request_no_cache_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide("no-cache", response, age=0).action, STORE_FRESH)
        self.assertEqual(decide("no-cache", response, age=600).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(decide("max-age=5", "max-age=600", age=10).action, REVALIDATE)
        self.assertEqual(decide("max-age=50", "max-age=600", age=10).action, STORE_FRESH)

    def test_stale_while_revalidate(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, response, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_uses_shared_lifetime(self) -> None:
        response = "max-age=10, s-maxage=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, response, age=70, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(None, response, age=70).action, REVALIDATE)

    def test_stale_while_revalidate_blocked(self) -> None:
        self.assertEqual(
            decide(None, "max-age=60, stale-while-revalidate=30, must-revalidate", age=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide("no-cache", "max-age=60, stale-while-revalidate=30", age=70).action,
            REVALIDATE,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        decision = decide(CacheControl(), CacheControl(max_age=30), age=1)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_deterministic(self) -> None:
        args = ("max-age=20", "max-age=60, s-maxage=30, stale-while-revalidate=5")
        self.assertEqual(
            decide(*args, age=32, shared=True), decide(*args, age=32, shared=True)
        )


if __name__ == "__main__":
    unittest.main()
