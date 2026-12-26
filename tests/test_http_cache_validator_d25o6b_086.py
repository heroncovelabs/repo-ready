import unittest

from repo_ready.http_cache_validator_d25o6b_086 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
    parse_delta_seconds,
)


class TestParseCacheControl(unittest.TestCase):
    def test_parses_response_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "PUBLIC, Max-Age=60, S-MAXAGE=120, Stale-While-Revalidate=30, IMMUTABLE"
        )
        self.assertTrue(cc.public)
        self.assertEqual(cc.max_age, 60)
        self.assertEqual(cc.s_maxage, 120)
        self.assertEqual(cc.stale_while_revalidate, 30)
        self.assertTrue(cc.immutable)
        self.assertEqual(cc.invalid, ())

    def test_parses_request_directives(self) -> None:
        cc = parse_cache_control("No-Cache, no-store, max-stale, min-fresh=5")
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.no_store)
        self.assertTrue(cc.max_stale_any)
        self.assertEqual(cc.min_fresh, 5)

    def test_qualified_directives_keep_quoted_commas(self) -> None:
        cc = parse_cache_control('private="Set-Cookie, X-Token", no-cache="ETag", max-age=10')
        self.assertTrue(cc.private)
        self.assertEqual(cc.private_fields, ("set-cookie", "x-token"))
        self.assertEqual(cc.no_cache_fields, ("etag",))
        self.assertEqual(cc.max_age, 10)

    def test_multiple_field_lines_and_first_duplicate_wins(self) -> None:
        cc = parse_cache_control(["max-age=10", "max-age=99, private"])
        self.assertEqual(cc.max_age, 10)
        self.assertTrue(cc.private)

    def test_quoted_value_and_extensions(self) -> None:
        cc = parse_cache_control('max-age="30", community="UCI"')
        self.assertEqual(cc.max_age, 30)
        self.assertEqual(cc.extensions, {"community": '"UCI"'})

    def test_empty_or_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate=abc, min-fresh, max-stale=-3"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertIsNone(cc.min_fresh)
        self.assertIsNone(cc.max_stale)
        self.assertEqual(
            cc.invalid,
            ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh", "max-stale"),
        )

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(" 42 "), 42)
        self.assertEqual(parse_delta_seconds("99999999999"), MAX_DELTA_SECONDS)
        for bad in (None, "", "-1", "+1", "1e3", "١٢", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_cache_only(self) -> None:
        header = "max-age=60, s-maxage=300"
        self.assertEqual(freshness_lifetime(header, shared=True), 300)
        self.assertEqual(freshness_lifetime(header, shared=False), 60)

    def test_expires_fallback(self) -> None:
        self.assertEqual(freshness_lifetime("public", expires=1100.0, date=1000.0), 100)
        self.assertEqual(freshness_lifetime("public", expires=900.0, date=1000.0), 0)
        self.assertEqual(freshness_lifetime("max-age=5", expires=1100.0, date=1000.0), 5)

    def test_no_freshness_information_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime(None), 0)

    def test_malformed_applicable_directive_is_stale(self) -> None:
        self.assertEqual(freshness_lifetime("max-age=abc"), 0)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-5", shared=True), 0)
        self.assertEqual(freshness_lifetime("max-age=60, s-maxage=-5", shared=False), 60)


class TestCurrentAge(unittest.TestCase):
    def test_rfc_age_calculation(self) -> None:
        age = current_age(
            request_time=1000.0, response_time=1002.0, now=1010.0, date=995.0, age_header="3"
        )
        # apparent age 7 beats corrected age 3 + 2; resident time adds 8.
        self.assertEqual(age, 15.0)

    def test_age_header_beats_apparent_age(self) -> None:
        age = current_age(
            request_time=1000.0, response_time=1001.0, now=1001.0, date=1001.0, age_header=50
        )
        self.assertEqual(age, 51.0)

    def test_malformed_age_header_is_ignored(self) -> None:
        for header in ("-5", "abc", "1.5", ""):
            age = current_age(
                request_time=1000.0, response_time=1000.0, now=1004.0, age_header=header
            )
            self.assertEqual(age, 4.0, header)

    def test_list_age_header_uses_first_member(self) -> None:
        age = current_age(request_time=0.0, response_time=0.0, now=0.0, age_header="7, 9")
        self.assertEqual(age, 7.0)


class TestDecide(unittest.TestCase):
    def test_fresh_response(self) -> None:
        decision = decide("max-age=60", age=10)
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 60)
        self.assertEqual(decision.current_age, 10)
        self.assertEqual(decision.action.value, "store_fresh")

    def test_s_maxage_override_in_shared_cache(self) -> None:
        header = "max-age=10, s-maxage=100"
        self.assertEqual(decide(header, age=50, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header, age=50, shared=False).action, CacheAction.REVALIDATE)

    def test_no_store_takes_precedence(self) -> None:
        for response, request in (
            ("max-age=600, immutable, stale-while-revalidate=60, no-store", None),
            ("max-age=600, public", "max-stale, No-Store"),
            ("no-cache, NO-STORE", None),
        ):
            decision = decide(response, request, age=1)
            self.assertEqual(decision.action, CacheAction.BYPASS, (response, request))
        self.assertEqual(decide("no-store", age=0).reason, "response no-store")

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", age=1, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(decide("private, max-age=60", age=1).action, CacheAction.STORE_FRESH)

    def test_response_no_cache_revalidates_even_when_fresh(self) -> None:
        self.assertEqual(decide("max-age=600, no-cache", age=0).action, CacheAction.REVALIDATE)

    def test_request_no_cache_and_max_age(self) -> None:
        self.assertEqual(decide("max-age=600", "no-cache", age=5).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=0", age=5).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=600", "max-age=10", age=5).action, CacheAction.STORE_FRESH)

    def test_immutable_ignores_reload_while_fresh(self) -> None:
        response = "max-age=600, immutable"
        self.assertEqual(decide(response, "no-cache", age=5).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(response, "no-cache", age=700).action, CacheAction.REVALIDATE)

    def test_request_min_fresh(self) -> None:
        self.assertEqual(decide("max-age=60", "min-fresh=30", age=40).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=60", "min-fresh=30", age=20).action, CacheAction.STORE_FRESH)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(response, age=59).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(response, age=60).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(response, age=90).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide(response, age=91).action, CacheAction.REVALIDATE)
        self.assertEqual(decide(response, age=70, shared=True).action, CacheAction.SERVE_STALE)

    def test_stale_while_revalidate_blocked_by_revalidation_directives(self) -> None:
        swr = "stale-while-revalidate=30"
        self.assertEqual(
            decide(f"max-age=60, must-revalidate, {swr}", age=70).action, CacheAction.REVALIDATE
        )
        self.assertEqual(
            decide(f"max-age=60, proxy-revalidate, {swr}", age=70, shared=True).action,
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            decide(f"max-age=60, proxy-revalidate, {swr}", age=70).action, CacheAction.SERVE_STALE
        )
        self.assertEqual(
            decide(f"s-maxage=60, {swr}", age=70, shared=True).action, CacheAction.REVALIDATE
        )
        self.assertEqual(
            decide(f"max-age=60, {swr}", "no-cache", age=70).action, CacheAction.REVALIDATE
        )

    def test_request_max_stale(self) -> None:
        self.assertEqual(decide("max-age=60", "max-stale=10", age=65).action, CacheAction.SERVE_STALE)
        self.assertEqual(decide("max-age=60", "max-stale=10", age=75).action, CacheAction.REVALIDATE)
        self.assertEqual(decide("max-age=60", "max-stale", age=10_000).action, CacheAction.SERVE_STALE)

    def test_stale_without_extensions_revalidates(self) -> None:
        self.assertEqual(decide("max-age=60", age=61).action, CacheAction.REVALIDATE)
        self.assertEqual(decide(None, age=0).action, CacheAction.REVALIDATE)

    def test_malformed_headers_do_not_crash(self) -> None:
        cases = (
            "max-age=-1",
            "max-age=abc",
            "max-age=1.5, stale-while-revalidate=-2",
            '=,,=",max-age=="',
            "s-maxage",
            '"unterminated, max-age=5',
        )
        for header in cases:
            for shared in (False, True):
                decision = decide(header, "max-age=oops, min-fresh=-1", age=1, shared=shared)
                self.assertEqual(decision.action, CacheAction.REVALIDATE, (header, shared))

    def test_malformed_s_maxage_falls_back_to_stale_only_for_shared(self) -> None:
        header = "max-age=60, s-maxage=-1"
        self.assertEqual(decide(header, age=5, shared=True).action, CacheAction.REVALIDATE)
        self.assertEqual(decide(header, age=5).action, CacheAction.STORE_FRESH)

    def test_accepts_parsed_cache_control(self) -> None:
        parsed = parse_cache_control("max-age=60")
        self.assertEqual(decide(parsed, age=1).action, CacheAction.STORE_FRESH)

    def test_negative_age_rejected(self) -> None:
        with self.assertRaises(ValueError):
            decide("max-age=60", age=-1)

    def test_decision_is_deterministic(self) -> None:
        args = ("max-age=60, stale-while-revalidate=30", "max-stale=5")
        self.assertEqual(decide(*args, age=63), decide(*args, age=63))


if __name__ == "__main__":
    unittest.main()
