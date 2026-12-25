import unittest

from repo_ready.http_cache_validator_d25o3_135 import (
    ACTIONS,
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
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "MAX-AGE=60, S-MaxAge=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "Immutable, Private, PUBLIC, Must-Revalidate, Proxy-Revalidate"
        )
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.immutable)
        self.assertTrue(cc.private)
        self.assertTrue(cc.public)
        self.assertTrue(cc.must_revalidate)
        self.assertTrue(cc.proxy_revalidate)
        self.assertEqual(cc.invalid, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_qualified_forms(self) -> None:
        cc = parse_cache_control('max-age="30", no-cache="Set-Cookie, X-Token", private="Authorization"')
        self.assertEqual(cc.max_age, 30)
        self.assertFalse(cc.no_cache)
        self.assertEqual(cc.no_cache_fields, ("set-cookie", "x-token"))
        self.assertFalse(cc.private)
        self.assertEqual(cc.private_fields, ("authorization",))

    def test_multiple_field_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_unknown_directives_are_ignored(self) -> None:
        cc = parse_cache_control("community=UCI, max-age=5")
        self.assertEqual(cc, CacheControl(max_age=5))

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, MAX_DELTA_SECONDS)


class TestMalformedHeaders(unittest.TestCase):
    def test_malformed_age_directives_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate"))

    def test_missing_value_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, ("max-age",))

    def test_garbage_does_not_crash(self) -> None:
        for header in ('max-age="', "=,=", 'no-cache="unterminated', "max-age=5 junk, public", "\x00;;"):
            with self.subTest(header=header):
                self.assertIsInstance(parse_cache_control(header), CacheControl)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "42" '), 42)
        for value in (None, "", "-1", "+1", "1.0", "1e3", "ten"):
            with self.subTest(value=value):
                self.assertIsNone(parse_delta_seconds(value))

    def test_malformed_max_age_makes_response_stale(self) -> None:
        response = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(response, date=0, expires=3600), 0)
        self.assertEqual(decide(response, age=0).action, REVALIDATE)

    def test_malformed_s_maxage_makes_response_stale_for_shared_cache_only(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=oops")
        self.assertEqual(freshness_lifetime(response, shared=True), 0)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        response = parse_cache_control("max-age=10, stale-while-revalidate=-3")
        self.assertEqual(decide(response, age=11).action, REVALIDATE)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_in_shared_cache(self) -> None:
        response = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(response, shared=True), 300)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)
        self.assertEqual(decide(response, age=120, shared=True).action, STORE_FRESH)
        self.assertEqual(decide(response, age=120, shared=False).action, REVALIDATE)

    def test_expires_fallback(self) -> None:
        response = CacheControl()
        self.assertEqual(freshness_lifetime(response, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(response, date=1000, expires=900), 0)
        self.assertEqual(freshness_lifetime(response), 0)

    def test_current_age(self) -> None:
        # apparent_age = 2, corrected_age_value = 10 + 1; resident time = 50.
        age = current_age(date=1000, request_time=1001, response_time=1002, now=1052, age_header="10")
        self.assertEqual(age, 61)

    def test_current_age_ignores_malformed_age_header(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1000, now=1030, age_header="-7")
        self.assertEqual(age, 30)

    def test_current_age_uses_first_list_member(self) -> None:
        age = current_age(date=1000, request_time=1000, response_time=1000, now=1000, age_header="5, 900")
        self.assertEqual(age, 5)


class TestDecide(unittest.TestCase):
    def test_actions_are_from_known_set(self) -> None:
        self.assertEqual(set(ACTIONS), {STORE_FRESH, REVALIDATE, SERVE_STALE, BYPASS})

    def test_fresh_response(self) -> None:
        decision = decide(parse_cache_control("max-age=60"), age=10)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertTrue(decision.is_fresh)

    def test_no_store_takes_precedence(self) -> None:
        response = parse_cache_control("no-store, max-age=600, stale-while-revalidate=60, immutable, public")
        for shared in (False, True):
            with self.subTest(shared=shared):
                self.assertEqual(decide(response, age=0, shared=shared).action, BYPASS)
        request = parse_cache_control("no-store")
        self.assertEqual(decide(parse_cache_control("max-age=600"), age=0, request=request).action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        response = parse_cache_control("private, max-age=60")
        self.assertEqual(decide(response, age=0, shared=True).action, BYPASS)
        self.assertEqual(decide(response, age=0, shared=False).action, STORE_FRESH)
        qualified = parse_cache_control('private="Set-Cookie", max-age=60')
        self.assertEqual(decide(qualified, age=0, shared=True).action, STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide(parse_cache_control("no-cache, max-age=60"), age=0).action, REVALIDATE)
        request = parse_cache_control("no-cache")
        self.assertEqual(decide(parse_cache_control("max-age=60"), age=0, request=request).action, REVALIDATE)

    def test_request_max_age(self) -> None:
        response = parse_cache_control("max-age=600")
        self.assertEqual(decide(response, age=30, request=parse_cache_control("max-age=10")).action, REVALIDATE)
        self.assertEqual(decide(response, age=5, request=parse_cache_control("max-age=10")).action, STORE_FRESH)

    def test_immutable_fresh_response_ignores_reload(self) -> None:
        request = parse_cache_control("no-cache, max-age=0")
        response = parse_cache_control("max-age=600, immutable")
        self.assertEqual(decide(response, age=30, request=request).action, STORE_FRESH)
        self.assertEqual(decide(response, age=700, request=request).action, REVALIDATE)

    def test_stale_while_revalidate(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=59).action, STORE_FRESH)
        self.assertEqual(decide(response, age=60).action, SERVE_STALE)
        self.assertEqual(decide(response, age=90).action, SERVE_STALE)
        self.assertEqual(decide(response, age=91).action, REVALIDATE)

    def test_stale_while_revalidate_uses_s_maxage_lifetime(self) -> None:
        response = parse_cache_control("max-age=10, s-maxage=100, stale-while-revalidate=20")
        self.assertEqual(decide(response, age=110, shared=True).action, SERVE_STALE)
        self.assertEqual(decide(response, age=110, shared=False).action, REVALIDATE)

    def test_must_revalidate_blocks_serve_stale(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30, must-revalidate")
        self.assertEqual(decide(response, age=70).action, REVALIDATE)
        proxy = parse_cache_control("max-age=60, stale-while-revalidate=30, proxy-revalidate")
        self.assertEqual(decide(proxy, age=70, shared=True).action, REVALIDATE)
        self.assertEqual(decide(proxy, age=70, shared=False).action, SERVE_STALE)

    def test_decisions_are_deterministic(self) -> None:
        response = parse_cache_control("max-age=60, stale-while-revalidate=30")
        self.assertEqual(decide(response, age=75), decide(response, age=75))


if __name__ == "__main__":
    unittest.main()
