import unittest

from repo_ready.http_cache_validator_d24a6_117 import (
    BYPASS,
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
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, "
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

    def test_quoted_values_and_qualified_flags(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Id", private')
        self.assertEqual(cc.max_age, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_unknown_directives_ignored(self) -> None:
        self.assertEqual(parse_cache_control("must-understand, foo=bar"), CacheControl())

    def test_malformed_age_directives_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(" 7 "), 7)
        self.assertEqual(parse_delta_seconds("99999999999"), 2**31)
        for bad in (None, "", "-1", "+1", "abc", "1e3", "١٢", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(cc, shared=True), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1300), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)

    def test_malformed_freshness_makes_response_stale(self) -> None:
        cc = parse_cache_control("max-age=abc")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=500), 0)
        cc = parse_cache_control("s-maxage=-1, max-age=60")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)

    def test_current_age_follows_rfc_9111(self) -> None:
        age = current_age(
            now=1100, response_time=1000, request_time=990, date=980, age="5"
        )
        # apparent 20, corrected age value 5 + 10 = 15, resident 100.
        self.assertEqual(age, 120)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        self.assertEqual(current_age(now=1010, response_time=1000, age="-3"), 10)
        self.assertEqual(current_age(now=1000, response_time=1000, age="x"), 0)


class TestDecide(unittest.TestCase):
    def _decide(self, response: str | None, *, age: int, request: str | None = None, **kw):
        return decide(request, response, now=1000 + age, response_time=1000, **kw)

    def test_fresh_response(self) -> None:
        decision = self._decide("max-age=60", age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)

    def test_stale_response_revalidates(self) -> None:
        self.assertEqual(self._decide("max-age=60", age=60).action, REVALIDATE)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        self.assertEqual(self._decide("max-age=10, s-maxage=100", age=50, shared=True).action, STORE_FRESH)
        self.assertEqual(self._decide("max-age=10, s-maxage=100", age=50).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        response = "max-age=600, immutable, public, stale-while-revalidate=60, no-store"
        self.assertEqual(self._decide(response, age=0).action, BYPASS)
        self.assertEqual(self._decide("max-age=600", age=0, request="no-store").action, BYPASS)
        self.assertEqual(self._decide("NO-STORE, no-cache", age=0, shared=True).action, BYPASS)

    def test_private_response_in_shared_cache(self) -> None:
        self.assertEqual(self._decide("private, max-age=60", age=0, shared=True).action, BYPASS)
        self.assertEqual(self._decide("private, max-age=60", age=0).action, STORE_FRESH)

    def test_authorized_request_needs_public_in_shared_cache(self) -> None:
        kw = {"shared": True, "authorized": True}
        self.assertEqual(self._decide("max-age=60", age=0, **kw).action, BYPASS)
        self.assertEqual(self._decide("public, max-age=60", age=0, **kw).action, STORE_FRESH)
        self.assertEqual(self._decide("s-maxage=60", age=0, **kw).action, STORE_FRESH)

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(self._decide("no-cache, max-age=60", age=0).action, REVALIDATE)
        self.assertEqual(self._decide("max-age=60", age=0, request="no-cache").action, REVALIDATE)

    def test_request_max_age_limits_reuse(self) -> None:
        self.assertEqual(self._decide("max-age=60", age=20, request="max-age=10").action, REVALIDATE)
        self.assertEqual(self._decide("max-age=60", age=5, request="max-age=10").action, STORE_FRESH)

    def test_immutable_fresh_response_skips_request_no_cache(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(self._decide(response, age=10, request="no-cache").action, STORE_FRESH)
        self.assertEqual(self._decide(response, age=700, request="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(self._decide(response, age=30).action, STORE_FRESH)
        self.assertEqual(self._decide(response, age=75).action, SERVE_STALE)
        self.assertEqual(self._decide(response, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_does_not_override_no_cache(self) -> None:
        response = "no-cache, max-age=60, stale-while-revalidate=30"
        self.assertEqual(self._decide(response, age=75).action, REVALIDATE)

    def test_malformed_headers_never_crash(self) -> None:
        self.assertEqual(self._decide("max-age=-1", age=0).action, REVALIDATE)
        self.assertEqual(self._decide("max-age=1.5, stale-while-revalidate=x", age=0).action, REVALIDATE)
        self.assertEqual(self._decide('max-age="60', age=0).action, REVALIDATE)
        self.assertEqual(self._decide("=,,=;max-age", age=0, request="max-age=-1").action, REVALIDATE)
        decision = decide("max-age=bogus", "max-age=60", now=1000, response_time=1000, age="x")
        self.assertEqual(decision.action, STORE_FRESH)


if __name__ == "__main__":
    unittest.main()
