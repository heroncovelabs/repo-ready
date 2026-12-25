import unittest

from repo_ready.http_cache_validator_d24e1_329 import (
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

    def test_none_and_empty_yield_defaults(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, X-Foo", max-age="30"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.malformed, ())

    def test_multiple_field_lines_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_ages_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.malformed, ("max-age", "s-maxage", "stale-while-revalidate")
        )
        self.assertTrue(cc.public)

    def test_missing_value_and_garbage_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age, =, "unterminated, s-maxage=')
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.malformed)

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=-1")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        for age_header in ("-3", "1.5", "abc", ""):
            self.assertEqual(
                current_age(
                    date=100,
                    request_time=100,
                    response_time=100,
                    now=110,
                    age_header=age_header,
                ),
                10,
            )


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=120, shared=False).action, REVALIDATE)

    def test_no_lifetime_directives_means_zero(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_9111_age_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 20 + 2, resident = 30
        age = current_age(
            date=995, request_time=998, response_time=1000, now=1030, age_header="20"
        )
        self.assertEqual(age, 52)

    def test_clock_skew_does_not_go_negative(self) -> None:
        age = current_age(date=2000, request_time=1000, response_time=1000, now=1000)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "no-store, max-age=600, s-maxage=600, stale-while-revalidate=60, "
            "immutable, public, no-cache"
        )
        for shared in (True, False):
            self.assertEqual(decide(cc, age=0, shared=shared).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            age=0,
            shared=False,
            request=parse_cache_control("No-Store"),
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(cc, age=0, shared=False).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(cc, age=0, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, age=59, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(cc, age=60, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=89, shared=False).action, SERVE_STALE)
        self.assertEqual(decide(cc, age=90, shared=False).action, REVALIDATE)

    def test_stale_without_swr_revalidates(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, age=61, shared=False).action, REVALIDATE)

    def test_request_no_cache_revalidates_unless_immutable_and_fresh(self) -> None:
        request = parse_cache_control("no-cache")
        mutable = parse_cache_control("max-age=60")
        immutable = parse_cache_control("max-age=60, immutable")
        self.assertEqual(
            decide(mutable, age=0, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(immutable, age=0, shared=False, request=request).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide(immutable, age=61, shared=False, request=request).action,
            REVALIDATE,
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(
            decide(response, age=31, shared=False, request=request).action, REVALIDATE
        )
        self.assertEqual(
            decide(response, age=30, shared=False, request=request).action,
            STORE_FRESH,
        )


if __name__ == "__main__":
    unittest.main()
