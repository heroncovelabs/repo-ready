import unittest

from repo_ready.http_cache_validator_d25o6a_174 import (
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

    def test_quoted_value_and_unknown_directive(self) -> None:
        cc = parse_cache_control('max-age="90", x-custom=1')
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.errors, ())

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_huge_value_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc, max-age"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(len(cc.errors), 4)

    def test_malformed_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=ten")
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)
        self.assertEqual(decide_cache_action(cc, 0, shared=False), REVALIDATE)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        for bad in (None, "", "-1", "+1", "1e3", "١٢", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)

    def test_malformed_age_header_is_ignored(self) -> None:
        age = current_age(
            request_time=100, response_time=100, now=110, age_header="-3"
        )
        self.assertEqual(age, 10)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(decide_cache_action(cc, 300, shared=True), STORE_FRESH)
        self.assertEqual(decide_cache_action(cc, 300, shared=False), REVALIDATE)

    def test_current_age_rfc9111_calculation(self) -> None:
        # apparent_age = 5, corrected_age_value = 20 + 2, resident_time = 30
        age = current_age(
            request_time=998,
            response_time=1000,
            now=1030,
            date_value=995,
            age_header="20",
        )
        self.assertEqual(age, 52)

    def test_current_age_uses_apparent_age_when_larger(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1000, date_value=900
        )
        self.assertEqual(age, 100)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        cc = parse_cache_control("public, max-age=60")
        self.assertEqual(decide_cache_action(cc, 59, shared=True), STORE_FRESH)
        self.assertEqual(decide_cache_action(cc, 60, shared=True), REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control("no-store, max-age=600, stale-while-revalidate=60")
        self.assertEqual(decide_cache_action(cc, 0, shared=False), BYPASS)
        fresh = parse_cache_control("max-age=600, immutable")
        self.assertEqual(
            decide_cache_action(
                fresh, 0, shared=False, request=parse_cache_control("no-store")
            ),
            BYPASS,
        )

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide_cache_action(cc, 0, shared=True), BYPASS)
        self.assertEqual(decide_cache_action(cc, 0, shared=False), STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        cc = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide_cache_action(cc, 0, shared=False), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide_cache_action(cc, 75, shared=False), SERVE_STALE)
        self.assertEqual(decide_cache_action(cc, 90, shared=False), REVALIDATE)

    def test_request_directives(self) -> None:
        cc = parse_cache_control("max-age=600, stale-while-revalidate=60")
        no_cache = parse_cache_control("no-cache")
        max_age = parse_cache_control("max-age=10")
        self.assertEqual(
            decide_cache_action(cc, 5, shared=False, request=no_cache), REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(cc, 620, shared=False, request=no_cache), REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(cc, 20, shared=False, request=max_age), REVALIDATE
        )
        self.assertEqual(
            decide_cache_action(cc, 5, shared=False, request=max_age), STORE_FRESH
        )

    def test_immutable_fresh_response_ignores_request_revalidation(self) -> None:
        cc = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(
            decide_cache_action(cc, 5, shared=False, request=request), STORE_FRESH
        )
        self.assertEqual(
            decide_cache_action(cc, 700, shared=False, request=request), REVALIDATE
        )


if __name__ == "__main__":
    unittest.main()
