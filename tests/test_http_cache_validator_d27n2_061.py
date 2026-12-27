import unittest

from repo_ready.http_cache_validator_d27n2_061 import (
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
        self.assertEqual(cc.errors, ())

    def test_empty_and_missing_headers(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(""), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_quoted_values_and_commas_inside_quotes(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", max-age="90"')
        self.assertTrue(cc.private)
        self.assertEqual(cc.max_age, 90)

    def test_multiple_header_lines_and_first_occurrence_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, public"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.public)

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999").max_age, 2**31)

    def test_unknown_directives_are_ignored(self) -> None:
        self.assertEqual(parse_cache_control("x-custom=1, community=UCI"), CacheControl())


class TestMalformedDirectives(unittest.TestCase):
    def test_negative_non_integer_and_missing_values_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-5, s-maxage=1.5, stale-while-revalidate=abc"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(
            cc.invalid, {"max-age", "s-maxage", "stale-while-revalidate"}
        )
        self.assertEqual(len(cc.errors), 3)
        self.assertIn("max-age: invalid delta-seconds '-5'", cc.errors)

    def test_valueless_delta_directive_is_rejected(self) -> None:
        cc = parse_cache_control("max-age, max-age=")
        self.assertIsNone(cc.max_age)
        self.assertEqual(cc.invalid, {"max-age"})

    def test_unbalanced_quotes_do_not_crash(self) -> None:
        cc = parse_cache_control('max-age="60, no-store')
        self.assertIsNone(cc.max_age)
        self.assertFalse(cc.no_store)
        self.assertIn("max-age", cc.invalid)

    def test_malformed_max_age_makes_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=-1", shared=False), 0)
        decision = decide(None, "max-age=ten", shared=False, age=0)
        self.assertEqual(decision.action, REVALIDATE)
        self.assertIn("response max-age: invalid delta-seconds 'ten'", decision.reasons)

    def test_malformed_s_maxage_makes_shared_response_stale(self) -> None:
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=True), 0)
        self.assertEqual(freshness_lifetime("s-maxage=x, max-age=60", shared=False), 60)

    def test_malformed_request_max_age_is_ignored(self) -> None:
        decision = decide("max-age=-3", "max-age=60", shared=False, age=10)
        self.assertEqual(decision.action, STORE_FRESH)

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("42"), 42)
        self.assertEqual(parse_delta_seconds(7), 7)
        for bad in ("-1", "1.0", "", "+5", "1e3", -1, True, None, 2.0):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(freshness_lifetime(header, shared=True), 600)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_expires_fallback_and_default(self) -> None:
        self.assertEqual(
            freshness_lifetime("public", shared=False, expires=1300, date=1000), 300
        )
        self.assertEqual(
            freshness_lifetime("public", shared=False, expires=900, date=1000), 0
        )
        self.assertEqual(
            freshness_lifetime("max-age=5", shared=False, expires=1300, date=1000), 5
        )
        self.assertEqual(freshness_lifetime(None, shared=True), 0)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000, response_time=1002, now=1050, date=995, age="10"
        )
        # corrected_initial_age = max(1002 - 995, 10 + 2) = 12; resident 48.
        self.assertEqual(age, 60)

    def test_apparent_age_dominates(self) -> None:
        age = current_age(request_time=1000, response_time=1001, now=1001, date=900)
        self.assertEqual(age, 101)

    def test_invalid_age_header_is_ignored(self) -> None:
        for bad in ("-5", "abc", "1.5", None):
            age = current_age(request_time=10, response_time=10, now=20, age=bad)
            self.assertEqual(age, 10, bad)

    def test_list_age_header_uses_first_member(self) -> None:
        age = current_age(request_time=0, response_time=0, now=0, age="30, 40")
        self.assertEqual(age, 30)


class TestDecide(unittest.TestCase):
    def test_fresh_response_is_stored(self) -> None:
        decision = decide(None, "max-age=60", shared=False, age=30)
        self.assertEqual(decision.action, STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 30)

    def test_stale_response_is_revalidated(self) -> None:
        self.assertEqual(decide(None, "max-age=60", shared=False, age=60).action, REVALIDATE)

    def test_s_maxage_override_in_decisions(self) -> None:
        header = "max-age=60, s-maxage=600"
        self.assertEqual(decide(None, header, shared=True, age=120).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=120).action, REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for request, response in (
            (None, "no-store, max-age=600, public, stale-while-revalidate=60"),
            ("no-store", "max-age=600, immutable"),
            ("no-cache, no-store", "no-cache, max-age=600"),
        ):
            for shared in (True, False):
                decision = decide(request, response, shared=shared, age=0)
                self.assertEqual(decision.action, BYPASS, (request, response))

    def test_private_response_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide(None, "private, max-age=60", shared=True, age=0).action, BYPASS)
        self.assertEqual(
            decide(None, "private, max-age=60", shared=False, age=0).action, STORE_FRESH
        )

    def test_no_cache_requires_revalidation(self) -> None:
        self.assertEqual(decide(None, "no-cache, max-age=60", shared=False, age=0).action, REVALIDATE)
        self.assertEqual(decide("No-Cache", "max-age=60", shared=True, age=0).action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(None, header, shared=False, age=59).action, STORE_FRESH)
        self.assertEqual(decide(None, header, shared=False, age=60).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=True, age=89).action, SERVE_STALE)
        self.assertEqual(decide(None, header, shared=False, age=90).action, REVALIDATE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        swr = "stale-while-revalidate=30"
        self.assertEqual(
            decide(None, f"max-age=60, must-revalidate, {swr}", shared=False, age=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(None, f"max-age=60, proxy-revalidate, {swr}", shared=True, age=70).action,
            REVALIDATE,
        )
        self.assertEqual(
            decide(None, f"max-age=60, proxy-revalidate, {swr}", shared=False, age=70).action,
            SERVE_STALE,
        )
        self.assertEqual(
            decide(None, f"s-maxage=60, {swr}", shared=True, age=70).action, REVALIDATE
        )

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(decide("max-age=0", "max-age=600", shared=False, age=5).action, REVALIDATE)
        self.assertEqual(
            decide("max-age=0", "max-age=600, immutable", shared=False, age=5).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=0", "max-age=600, immutable", shared=False, age=600).action,
            REVALIDATE,
        )

    def test_accepts_parsed_cache_control(self) -> None:
        response = parse_cache_control("max-age=60")
        self.assertEqual(decide(CacheControl(), response, shared=True, age=1).action, STORE_FRESH)

    def test_decisions_are_deterministic(self) -> None:
        args = ("max-age=0", "max-age=-1, s-maxage=30, stale-while-revalidate=5")
        first = decide(*args, shared=True, age=31)
        self.assertEqual(first, decide(*args, shared=True, age=31))
        self.assertEqual(first.action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
