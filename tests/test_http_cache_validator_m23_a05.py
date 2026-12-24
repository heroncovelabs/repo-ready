import unittest

from repo_ready.http_cache_validator_m23_a05 import (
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
            "Stale-While-Revalidate=30, IMMUTABLE, Private, PUBLIC"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.errors, [])

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_quoted_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)
        self.assertEqual(cc.errors, [])

    def test_unknown_directives_ignored(self) -> None:
        cc = parse_cache_control("foo=bar, max-age=5, x-ext")
        self.assertEqual(cc.max_age, 5)
        self.assertEqual(cc.errors, [])

    def test_first_duplicate_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=20").max_age, 10)

    def test_large_value_is_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_delta_seconds_are_rejected(self) -> None:
        for value in ("-1", "1.5", "abc", "", "60s", " ", "١"):
            with self.subTest(value=value):
                cc = parse_cache_control(f"max-age={value}")
                self.assertIsNone(cc.max_age)
                self.assertTrue(cc.is_malformed("max-age"))

    def test_missing_argument_is_malformed(self) -> None:
        cc = parse_cache_control("s-maxage, stale-while-revalidate")
        self.assertIsNone(cc.s_maxage)
        self.assertTrue(cc.is_malformed("S-Maxage"))
        self.assertTrue(cc.is_malformed("stale-while-revalidate"))

    def test_malformed_max_age_is_stale(self) -> None:
        cc = parse_cache_control("max-age=-5")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=600), 0)
        self.assertEqual(decide(cc, shared=False, age=0).action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_for_shared_only(self) -> None:
        cc = parse_cache_control("s-maxage=abc, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_malformed_stale_while_revalidate_does_not_serve_stale(self) -> None:
        cc = parse_cache_control("max-age=10, stale-while-revalidate=1.5")
        self.assertEqual(decide(cc, shared=False, age=11).action, REVALIDATE)

    def test_malformed_age_header_counts_as_zero(self) -> None:
        age = current_age(request_time=100, response_time=100, now=110, age_header="-3")
        self.assertEqual(age, 10)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_s_maxage_override_changes_decision(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(decide(cc, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=120).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = parse_cache_control("public")
        future = freshness_lifetime(cc, shared=True, date=1000, expires=1600)
        past = freshness_lifetime(cc, shared=True, date=1000, expires=900)
        self.assertEqual(future, 600)
        self.assertEqual(past, 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date=990, age_header="5"
        )
        # apparent 12, corrected age value 5 + 2 = 7, initial 12, resident 48.
        self.assertEqual(age, 60)

    def test_age_header_dominates_apparent_age(self) -> None:
        age = current_age(
            request_time=1000, response_time=1000, now=1000, age_header="30"
        )
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_age_equal_to_lifetime_is_stale(self) -> None:
        cc = parse_cache_control("max-age=60")
        self.assertEqual(decide(cc, shared=False, age=60).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        cc = parse_cache_control(
            "max-age=600, s-maxage=600, public, immutable, no-store, "
            "stale-while-revalidate=60"
        )
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.assertEqual(decide(cc, shared=shared, age=0).action, BYPASS)

    def test_request_no_store_bypasses(self) -> None:
        decision = decide(
            parse_cache_control("max-age=600"),
            shared=False,
            age=0,
            request=parse_cache_control("no-store"),
        )
        self.assertEqual(decision.action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        cc = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(cc, shared=True, age=0).action, BYPASS)
        self.assertEqual(decide(cc, shared=False, age=0).action, STORE_FRESH)

    def test_response_no_cache_revalidates(self) -> None:
        cc = parse_cache_control("no-cache, max-age=600")
        self.assertEqual(decide(cc, shared=False, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(cc, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(cc, shared=False, age=75).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=90).action, SERVE_STALE)
        self.assertEqual(decide(cc, shared=False, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_not_used_with_request_no_cache(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        request = parse_cache_control("no-cache")
        decision = decide(cc, shared=False, age=75, request=request)
        self.assertEqual(decision.action, REVALIDATE)

    def test_request_no_cache_and_immutable(self) -> None:
        request = parse_cache_control("no-cache")
        plain = parse_cache_control("max-age=600")
        immutable = parse_cache_control("max-age=600, immutable")
        plain_decision = decide(plain, shared=False, age=0, request=request)
        immutable_decision = decide(immutable, shared=False, age=0, request=request)
        self.assertEqual(plain_decision.action, REVALIDATE)
        self.assertEqual(immutable_decision.action, STORE_FRESH)

    def test_request_max_age(self) -> None:
        cc = parse_cache_control("max-age=600")
        request = parse_cache_control("max-age=30")
        young = decide(cc, shared=False, age=20, request=request)
        old = decide(cc, shared=False, age=40, request=request)
        self.assertEqual(young.action, STORE_FRESH)
        self.assertEqual(old.action, REVALIDATE)

    def test_explicit_lifetime_from_expires(self) -> None:
        cc = parse_cache_control("public")
        lifetime = freshness_lifetime(cc, shared=True, date=0, expires=300)
        decision = decide(cc, shared=True, age=100, lifetime=lifetime)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        cc = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(cc, shared=True, age=70)
        self.assertEqual(first, decide(cc, shared=True, age=70))


if __name__ == "__main__":
    unittest.main()
