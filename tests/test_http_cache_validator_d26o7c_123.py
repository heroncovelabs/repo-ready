import unittest

from repo_ready.http_cache_validator_d26o7c_123 import (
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
    def test_parses_all_directives(self) -> None:
        cc = parse_cache_control(
            "max-age=60, s-maxage=120, no-cache, no-store, "
            "stale-while-revalidate=30, immutable, private, public"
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

    def test_names_are_case_insensitive(self) -> None:
        cc = parse_cache_control("Max-Age=10, S-MAXAGE=20, No-Store, IMMUTABLE")
        self.assertEqual(cc.max_age, 10)
        self.assertEqual(cc.s_maxage, 20)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_first_occurrence_wins_and_unknown_ignored(self) -> None:
        cc = parse_cache_control("max-age=5, max-age=50, x-custom=1")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.malformed, ())

    def test_quoted_values(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)

    def test_large_value_is_capped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_garbage_does_not_crash(self) -> None:
        cc = parse_cache_control('max-age=abc, =, "unterminated, max-age=1')
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.malformed, ("max-age",))

    def test_malformed_max_age_is_stale(self) -> None:
        self.assertEqual(decide(None, "max-age=-1", shared=False, age=0), REVALIDATE)
        cc = parse_cache_control("max-age=1e3")
        self.assertEqual(
            freshness_lifetime(cc, shared=False, date=0, expires=600), 0
        )

    def test_malformed_s_maxage_is_stale_for_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=x"
        self.assertEqual(decide(None, header, shared=True, age=10), REVALIDATE)
        self.assertEqual(decide(None, header, shared=False, age=10), STORE_FRESH)

    def test_malformed_swr_disables_stale_serving(self) -> None:
        header = "max-age=10, stale-while-revalidate=-30"
        self.assertEqual(decide(None, header, shared=False, age=15), REVALIDATE)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_max_age_overrides_expires(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 60)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=100, expires=400), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=400, expires=100), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=100, response_time=102, now=130, date=95, age=10
        )
        # apparent 7, corrected age value 12 -> initial 12, resident 28.
        self.assertEqual(age, 40)

    def test_missing_date_and_negative_age(self) -> None:
        age = current_age(request_time=100, response_time=100, now=105, age=-3)
        self.assertEqual(age, 5)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, age=59), STORE_FRESH)
        self.assertEqual(decide(None, "max-age=60", shared=False, age=60), REVALIDATE)

    def test_s_maxage_override_in_decision(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(None, header, shared=True, age=50), STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=50), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        header = "no-store, no-cache, max-age=600, stale-while-revalidate=60, public"
        self.assertEqual(decide(None, header, shared=True, age=0), BYPASS)
        self.assertEqual(decide("No-Store", "max-age=600", shared=False, age=0), BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0), BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=0), STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", shared=False, age=0), REVALIDATE)
        self.assertEqual(decide("no-cache", "max-age=60", shared=False, age=0), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=30), STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=75), SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90), REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        header = "max-age=600, stale-while-revalidate=600"
        self.assertEqual(decide("max-age=10", header, shared=False, age=20), REVALIDATE)
        self.assertEqual(decide("max-age=30", header, shared=False, age=20), STORE_FRESH)

    def test_immutable_fresh_response(self) -> None:
        header = "public, max-age=31536000, immutable"
        self.assertEqual(decide(None, header, shared=True, age=1000), STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
