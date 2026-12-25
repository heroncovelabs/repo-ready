import unittest

from repo_ready.http_cache_validator_d25o3_174 import (
    CacheAction,
    CacheControl,
    current_age,
    decide,
    evaluate,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

DATE = "Thu, 24 Dec 2026 12:00:00 GMT"
DATE_TS = 1798113600.0


def action(response: str, *, shared: bool, age: int, request: str | None = None) -> CacheAction:
    cc = parse_cache_control(response)
    return decide(
        cc,
        shared=shared,
        freshness_lifetime=freshness_lifetime(cc, shared=shared),
        current_age=age,
        request_cc=parse_cache_control(request),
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

    def test_quoted_arguments_and_unknown_directives(self) -> None:
        cc = parse_cache_control('max-age="90", private="Set-Cookie, X-Id", ext=1')
        self.assertEqual(cc.max_age, 90)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, frozenset())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_empty_and_missing_header(self) -> None:
        self.assertEqual(parse_cache_control(None), CacheControl())
        self.assertEqual(parse_cache_control(" , ,"), CacheControl())

    def test_large_values_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=99999999999999").max_age, 2**31)


class TestMalformedHeaders(unittest.TestCase):
    def test_negative_and_non_integer_values_are_rejected(self) -> None:
        cc = parse_cache_control("max-age=-5, s-maxage=1.5, stale-while-revalidate=abc")
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertEqual(cc.invalid, {"max-age", "s-maxage", "stale-while-revalidate"})

    def test_missing_argument_is_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age, s-maxage=").invalid, {"max-age", "s-maxage"})

    def test_garbage_does_not_crash(self) -> None:
        for value in ['"unterminated, max-age=5', "=,==,", "max-age==3", "\x00;;"]:
            parse_cache_control(value)

    def test_invalid_max_age_is_treated_as_stale(self) -> None:
        cc = parse_cache_control("max-age=-1")
        self.assertEqual(freshness_lifetime(cc, shared=False, date=0, expires=3600), 0)
        self.assertEqual(action("max-age=-1", shared=False, age=0), CacheAction.REVALIDATE)

    def test_invalid_s_maxage_makes_shared_cache_stale(self) -> None:
        cc = parse_cache_control("max-age=600, s-maxage=x")
        self.assertEqual(freshness_lifetime(cc, shared=True), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 600)

    def test_invalid_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            action("max-age=10, stale-while-revalidate=-3", shared=False, age=11),
            CacheAction.REVALIDATE,
        )

    def test_invalid_age_header_is_ignored(self) -> None:
        self.assertEqual(parse_age("-10"), 0)
        self.assertEqual(parse_age("1.5"), 0)
        self.assertEqual(parse_age("30, 40"), 30)
        self.assertEqual(parse_age(None), 0)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_for_shared_caches_only(self) -> None:
        cc = parse_cache_control("max-age=60, s-maxage=300")
        self.assertEqual(freshness_lifetime(cc, shared=True), 300)
        self.assertEqual(freshness_lifetime(cc, shared=False), 60)
        self.assertEqual(action("max-age=60, s-maxage=300", shared=True, age=200), CacheAction.STORE_FRESH)
        self.assertEqual(action("max-age=60, s-maxage=300", shared=False, age=200), CacheAction.REVALIDATE)

    def test_expires_fallback(self) -> None:
        cc = CacheControl()
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=1600), 600)
        self.assertEqual(freshness_lifetime(cc, shared=False, date=1000, expires=500), 0)
        self.assertEqual(freshness_lifetime(cc, shared=False), 0)

    def test_current_age_follows_rfc_9111(self) -> None:
        # apparent_age = 5, corrected_age_value = 10 + 2, resident_time = 100
        self.assertEqual(
            current_age(request_time=1003, response_time=1005, now=1105, date=1000, age=10),
            112,
        )
        self.assertEqual(current_age(request_time=0, response_time=0, now=0, date=50), 0)


class TestDecide(unittest.TestCase):
    def test_no_store_takes_precedence(self) -> None:
        for response in ["no-store, max-age=600, immutable", "max-age=600, NO-STORE, stale-while-revalidate=60"]:
            self.assertEqual(action(response, shared=False, age=0), CacheAction.BYPASS)
        self.assertEqual(action("max-age=600", shared=True, age=0, request="no-store"), CacheAction.BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(action("private, max-age=60", shared=True, age=0), CacheAction.BYPASS)
        self.assertEqual(action("private, max-age=60", shared=False, age=0), CacheAction.STORE_FRESH)

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(action("no-cache, max-age=600", shared=False, age=0), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", shared=False, age=0, request="no-cache"), CacheAction.REVALIDATE)

    def test_request_max_age(self) -> None:
        self.assertEqual(action("max-age=600", shared=False, age=100, request="max-age=50"), CacheAction.REVALIDATE)
        self.assertEqual(action("max-age=600", shared=False, age=10, request="max-age=50"), CacheAction.STORE_FRESH)

    def test_immutable_fresh_response_skips_reload_revalidation(self) -> None:
        self.assertEqual(
            action("max-age=600, immutable", shared=False, age=10, request="no-cache"),
            CacheAction.STORE_FRESH,
        )
        self.assertEqual(action("max-age=600, immutable", shared=False, age=600), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        response = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(action(response, shared=False, age=59), CacheAction.STORE_FRESH)
        self.assertEqual(action(response, shared=False, age=60), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, shared=False, age=90), CacheAction.SERVE_STALE)
        self.assertEqual(action(response, shared=False, age=91), CacheAction.REVALIDATE)

    def test_stale_while_revalidate_yields_to_revalidation_rules(self) -> None:
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30, must-revalidate", shared=False, age=70),
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30, proxy-revalidate", shared=True, age=70),
            CacheAction.REVALIDATE,
        )
        self.assertEqual(
            action("max-age=60, stale-while-revalidate=30, proxy-revalidate", shared=False, age=70),
            CacheAction.SERVE_STALE,
        )
        self.assertEqual(
            action("s-maxage=60, stale-while-revalidate=30", shared=True, age=70),
            CacheAction.REVALIDATE,
        )


class TestEvaluate(unittest.TestCase):
    def test_evaluates_raw_headers(self) -> None:
        decision = evaluate(
            {"CACHE-CONTROL": "max-age=60, s-maxage=300", "date": DATE, "Age": "20"},
            request_time=DATE_TS,
            response_time=DATE_TS,
            now=DATE_TS + 100,
            shared=True,
        )
        self.assertEqual(decision.action, CacheAction.STORE_FRESH)
        self.assertEqual(decision.freshness_lifetime, 300)
        self.assertEqual(decision.current_age, 120)

    def test_expires_header_and_invalid_expires(self) -> None:
        headers = {"Date": DATE, "Expires": "Thu, 24 Dec 2026 12:10:00 GMT"}
        fresh = evaluate(headers, request_time=DATE_TS, response_time=DATE_TS, now=DATE_TS + 60, shared=False)
        self.assertEqual((fresh.action, fresh.freshness_lifetime), (CacheAction.STORE_FRESH, 600))
        expired = evaluate(
            {"Date": DATE, "Expires": "0"}, request_time=DATE_TS, response_time=DATE_TS, now=DATE_TS, shared=False
        )
        self.assertEqual((expired.action, expired.freshness_lifetime), (CacheAction.REVALIDATE, 0))

    def test_malformed_headers_do_not_crash(self) -> None:
        decision = evaluate(
            {"Cache-Control": "max-age=-1", "Date": "garbage", "Age": "-4"},
            request_time=100,
            response_time=100,
            now=130,
            shared=False,
            request_cache_control="max-age=oops",
        )
        self.assertEqual(decision.action, CacheAction.REVALIDATE)
        self.assertEqual((decision.freshness_lifetime, decision.current_age), (0, 30))


if __name__ == "__main__":
    unittest.main()
