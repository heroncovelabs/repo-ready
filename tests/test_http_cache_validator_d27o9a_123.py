import unittest

from repo_ready.http_cache_validator_d27o9a_123 import (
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

NO_REQUEST = CacheControl()


class ParseCacheControlTest(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Id", max-age="15"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 15)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("foo=bar, baz"), CacheControl())

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class MalformedHeaderTest(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_invalid(self) -> None:
        self.assertEqual(parse_cache_control("max-age, max-age=5").invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ['max-age="', "=,=,", 'no-cache="unterminated', "max-age=١٢"]:
            parse_cache_control(header)
        self.assertEqual(parse_cache_control("max-age=١٢").invalid, ("max-age",))

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        for value in (None, "", "-1", "+1", "1e3", "4.0", "ten"):
            self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_is_stale(self) -> None:
        response = parse_cache_control("max-age=-60")
        self.assertEqual(freshness_lifetime(response, shared=False), 0)
        decision = decide(NO_REQUEST, response, age=0, shared=False)
        self.assertEqual(decision.action, REVALIDATE)

    def test_malformed_s_maxage_is_stale_in_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=x")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_request_max_age_forces_revalidation(self) -> None:
        request = parse_cache_control("max-age=soon")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=1, shared=False).action, REVALIDATE)


class FreshnessTest(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(response, shared=True), 600)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide(NO_REQUEST, response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(NO_REQUEST, response, age=120, shared=False).action, REVALIDATE)

    def test_no_explicit_expiration_has_zero_lifetime(self) -> None:
        self.assertEqual(freshness_lifetime(CacheControl(), shared=True), 0)

    def test_current_age(self) -> None:
        age = current_age(
            date_value=1000, request_time=1002, response_time=1005, now=1100, age_header="10"
        )
        # corrected_initial_age = max(5, 10 + 3) = 13; resident_time = 95.
        self.assertEqual(age, 108)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        age = current_age(
            date_value=1000, request_time=1000, response_time=1000, now=1030, age_header="-7"
        )
        self.assertEqual(age, 30)


class DecideTest(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide(NO_REQUEST, parse_cache_control("max-age=60"), age=10, shared=False)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (60, 10))

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control(
            "max-age=600, no-cache, stale-while-revalidate=60, immutable, public, no-store"
        )
        for shared in (True, False):
            self.assertEqual(decide(NO_REQUEST, response, age=0, shared=shared).action, BYPASS)
        request = parse_cache_control("no-store")
        fresh = parse_cache_control("max-age=600")
        self.assertEqual(decide(request, fresh, age=0, shared=False).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        response = parse_cache_control("no-cache, max-age=60")
        self.assertEqual(decide(NO_REQUEST, response, age=0, shared=False).action, REVALIDATE)
        request = parse_cache_control("no-cache")
        fresh = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, fresh, age=0, shared=False).action, REVALIDATE)

    def test_immutable_fresh_response_skips_request_no_cache(self) -> None:
        request = parse_cache_control("no-cache")
        response = parse_cache_control("max-age=60, immutable")
        self.assertEqual(decide(request, response, age=10, shared=False).action, STORE_FRESH)
        self.assertEqual(decide(request, response, age=90, shared=False).action, REVALIDATE)

    def test_request_max_age_limits_acceptable_age(self) -> None:
        request = parse_cache_control("max-age=5")
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(request, response, age=10, shared=False).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=80, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=90, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(NO_REQUEST, response, age=91, shared=True).action, REVALIDATE)

    def test_must_revalidate_forbids_serving_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False).action, REVALIDATE)

    def test_s_maxage_implies_proxy_revalidate_in_shared_cache(self) -> None:
        response = parse_cache_control("s-maxage=60, max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(NO_REQUEST, response, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        first = decide(NO_REQUEST, response, age=75, shared=True)
        self.assertEqual(first, decide(NO_REQUEST, response, age=75, shared=True))


if __name__ == "__main__":
    unittest.main()
