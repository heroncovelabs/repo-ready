import unittest

from repo_ready.http_cache_validator_d24a6_217 import (
    MAX_DELTA_SECONDS,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_age,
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
        self.assertEqual(parse_cache_control("  "), CacheControl())

    def test_quoted_arguments_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('no-cache="Set-Cookie, Vary", max-age="30"')
        self.assertTrue(cc.no_cache)
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.invalid, frozenset())

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("must-revalidate, x-custom=foo, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_whitespace_around_equals(self) -> None:
        self.assertEqual(parse_cache_control("max-age = 10").max_age, 10)

    def test_huge_values_are_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-1, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, frozenset({"max-age", "s-maxage", "stale-while-revalidate"})
        )

    def test_missing_and_empty_arguments_are_rejected(self) -> None:
        cc = parse_cache_control("max-age, s-maxage=")
        self.assertEqual(cc.invalid, frozenset({"max-age", "s-maxage"}))

    def test_duplicate_directive_is_rejected(self) -> None:
        cc = parse_cache_control("max-age=60, max-age=120")
        self.assertIsNone(cc.max_age)
        self.assertIn("max-age", cc.invalid)

    def test_garbage_does_not_crash(self) -> None:
        for header in (",,,", "=", '"', 'no-cache="unterminated', "max-age=60 junk, no-store"):
            with self.subTest(header=header):
                parse_cache_control(header)
        self.assertTrue(parse_cache_control("max-age=60 junk, no-store").no_store)

    def test_invalid_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        self.assertEqual(decide(response, age=0, shared=False).action, "revalidate")

    def test_invalid_s_maxage_makes_shared_response_stale(self) -> None:
        response = parse_cache_control("max-age=600, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 600)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        self.assertEqual(parse_age("42"), 42)
        for header in (None, "", "-3", "1.5", "soon"):
            with self.subTest(header=header):
                self.assertEqual(parse_age(header), 0)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide(response, age=120, shared=True).action, "store_fresh")
        self.assertEqual(decide(response, age=120, shared=False).action, "revalidate")

    def test_no_freshness_information_means_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            request_time=1000.0,
            response_time=1002.0,
            now=1100.0,
            date_value=990.0,
            age_value=5,
        )
        # apparent_age=12, corrected_age_value=7 -> initial 12, resident 98.
        self.assertEqual(age, 110)

    def test_current_age_uses_age_header_when_larger(self) -> None:
        age = current_age(request_time=0.0, response_time=1.0, now=11.0, age_value=50)
        self.assertEqual(age, 61)

    def test_current_age_ignores_clock_skew(self) -> None:
        age = current_age(request_time=10.0, response_time=10.0, now=10.0, date_value=20.0)
        self.assertEqual(age, 0)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_served(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, "store_fresh")
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        self.assertEqual(
            decide(parse_cache_control("max-age=60"), age=60, shared=False).action,
            "revalidate",
        )

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "no-store, max-age=600, immutable, stale-while-revalidate=60, public"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, "bypass")
        request = parse_cache_control("no-store")
        self.assertEqual(
            decide(parse_cache_control("max-age=600"), age=0, shared=False, request=request).action,
            "bypass",
        )

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, "bypass")
        self.assertEqual(decide(response, age=0, shared=False).action, "store_fresh")

    def test_no_cache_forces_revalidation(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(response, age=0, shared=False).action, "revalidate")
        request = parse_cache_control("No-Cache")
        self.assertEqual(
            decide(parse_cache_control("max-age=60"), age=0, shared=False, request=request).action,
            "revalidate",
        )

    def test_request_max_age_limits_acceptable_age(self) -> None:
        response = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        self.assertEqual(decide(response, age=60, shared=False, request=request).action, "revalidate")
        self.assertEqual(decide(response, age=20, shared=False, request=request).action, "store_fresh")

    def test_immutable_fresh_response_ignores_request_no_cache(self) -> None:
        response = parse_cache_control("max-age=600, immutable")
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(response, age=10, shared=False, request=request).action, "store_fresh")
        self.assertEqual(decide(response, age=700, shared=False, request=request).action, "revalidate")

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59, shared=False).action, "store_fresh")
        self.assertEqual(decide(response, age=60, shared=False).action, "serve_stale")
        self.assertEqual(decide(response, age=89, shared=False).action, "serve_stale")
        self.assertEqual(decide(response, age=90, shared=False).action, "revalidate")

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = parse_cache_control("no-cache, max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=70, shared=False).action, "revalidate")

    def test_stale_while_revalidate_uses_s_maxage_lifetime(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=50")
        self.assertEqual(decide(response, age=120, shared=True).action, "serve_stale")
        self.assertEqual(decide(response, age=120, shared=False).action, "revalidate")


if __name__ == "__main__":
    unittest.main()
