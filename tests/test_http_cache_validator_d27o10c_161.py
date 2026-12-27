import unittest

from repo_ready.http_cache_validator_d27o10c_161 import (
    BYPASS,
    MAX_DELTA_SECONDS,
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

DATE = "Sun, 06 Nov 1994 08:49:37 GMT"
DATE_EPOCH = 784111777.0


def decide(cache_control, *, shared=False, elapsed=0, request=None, **headers):
    response_headers = {"Date": DATE, **headers}
    if cache_control is not None:
        response_headers["Cache-Control"] = cache_control
    return decide_cache_action(
        response_headers,
        shared=shared,
        request_time=DATE_EPOCH,
        response_time=DATE_EPOCH,
        now=DATE_EPOCH + elapsed,
        request_cache_control=request,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_parses_all_directives_case_insensitively(self) -> None:
        cc = parse_cache_control(
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=30, IMMUTABLE, Private, Public"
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
        cc = parse_cache_control('max-age="60", no-cache="Set-Cookie, X-Foo", private')
        self.assertEqual(cc.max_age, 60)
        self.assertTrue(cc.no_cache)
        self.assertTrue(cc.private)
        self.assertEqual(cc.invalid, ())

    def test_first_occurrence_wins(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=99").max_age, 10)

    def test_oversized_value_is_clamped(self) -> None:
        cc = parse_cache_control("max-age=99999999999999999999")
        self.assertEqual(cc.max_age, MAX_DELTA_SECONDS)

    def test_malformed_delta_seconds_are_rejected(self) -> None:
        cc = parse_cache_control(
            "max-age=-1, s-maxage=1.5, stale-while-revalidate, public"
        )
        self.assertIsNone(cc.max_age)
        self.assertIsNone(cc.s_maxage)
        self.assertIsNone(cc.stale_while_revalidate)
        self.assertTrue(cc.public)
        self.assertEqual(
            cc.invalid, ("max-age", "s-maxage", "stale-while-revalidate")
        )

    def test_parse_delta_seconds(self) -> None:
        self.assertEqual(parse_delta_seconds("0"), 0)
        self.assertEqual(parse_delta_seconds(' "15" '), 15)
        for bad in (None, "", "-5", "abc", "1e3", "+5", '"'):
            self.assertIsNone(parse_delta_seconds(bad), bad)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_for_shared_caches(self) -> None:
        headers = {"cache-control": "max-age=60, s-maxage=600"}
        self.assertEqual(
            freshness_lifetime(headers, shared=True, response_time=DATE_EPOCH), 600
        )
        self.assertEqual(
            freshness_lifetime(headers, shared=False, response_time=DATE_EPOCH), 60
        )

    def test_expires_minus_date(self) -> None:
        headers = {"Date": DATE, "Expires": "Sun, 06 Nov 1994 08:59:37 GMT"}
        self.assertEqual(
            freshness_lifetime(headers, shared=False, response_time=DATE_EPOCH), 600
        )

    def test_invalid_freshness_information_is_stale(self) -> None:
        for headers in (
            {"Cache-Control": "max-age=abc"},
            {"Cache-Control": "s-maxage=-1, max-age=60"},
            {"Expires": "0"},
            {},
        ):
            self.assertEqual(
                freshness_lifetime(headers, shared=True, response_time=DATE_EPOCH),
                0,
                headers,
            )

    def test_current_age(self) -> None:
        headers = {"Date": DATE, "Age": "30"}
        age = current_age(
            headers,
            request_time=DATE_EPOCH - 2,
            response_time=DATE_EPOCH + 5,
            now=DATE_EPOCH + 105,
        )
        # corrected_initial_age = max(5, 30 + 7) = 37; resident_time = 100.
        self.assertEqual(age, 137)

    def test_malformed_age_header_is_ignored(self) -> None:
        for bad in ("-10", "ten", "1.5"):
            age = current_age(
                {"Date": DATE, "Age": bad},
                request_time=DATE_EPOCH,
                response_time=DATE_EPOCH,
                now=DATE_EPOCH + 10,
            )
            self.assertEqual(age, 10, bad)


class TestDecideCacheAction(unittest.TestCase):
    def test_fresh_response(self) -> None:
        result = decide("max-age=60", elapsed=10)
        self.assertEqual(result.action, STORE_FRESH)
        self.assertEqual(result.freshness_lifetime, 60)
        self.assertEqual(result.current_age, 10)

    def test_s_maxage_override_in_shared_cache(self) -> None:
        self.assertEqual(
            decide("max-age=10, s-maxage=300", shared=True, elapsed=100).action,
            STORE_FRESH,
        )
        self.assertEqual(
            decide("max-age=10, s-maxage=300", shared=False, elapsed=100).action,
            REVALIDATE,
        )

    def test_no_store_takes_precedence(self) -> None:
        result = decide(
            "no-store, max-age=600, immutable, stale-while-revalidate=60", elapsed=1
        )
        self.assertEqual(result.action, BYPASS)
        self.assertEqual(decide("max-age=600", request="no-store").action, BYPASS)
        self.assertEqual(decide("NO-STORE, no-cache").action, BYPASS)

    def test_private_bypasses_shared_cache_only(self) -> None:
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(
            decide("private, max-age=60", shared=False).action, STORE_FRESH
        )

    def test_no_cache_forces_revalidation(self) -> None:
        self.assertEqual(decide("no-cache, max-age=60").action, REVALIDATE)
        self.assertEqual(decide("max-age=60", request="no-cache").action, REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        cc = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(cc, elapsed=59).action, STORE_FRESH)
        self.assertEqual(decide(cc, elapsed=60).action, SERVE_STALE)
        self.assertEqual(decide(cc, elapsed=90).action, SERVE_STALE)
        self.assertEqual(decide(cc, elapsed=91).action, REVALIDATE)

    def test_must_revalidate_blocks_serving_stale(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=30, must-revalidate", elapsed=70)
            .action,
            REVALIDATE,
        )
        cc = "max-age=60, stale-while-revalidate=30, proxy-revalidate"
        self.assertEqual(decide(cc, shared=True, elapsed=70).action, REVALIDATE)
        self.assertEqual(decide(cc, shared=False, elapsed=70).action, SERVE_STALE)

    def test_request_max_age_and_immutable(self) -> None:
        self.assertEqual(
            decide("max-age=600", elapsed=30, request="max-age=0").action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=600, immutable", elapsed=30, request="max-age=0").action,
            STORE_FRESH,
        )

    def test_malformed_headers_do_not_crash(self) -> None:
        malformed = ("max-age=-60", "max-age=sixty", "max-age=", "=,,;;", '"', "s-maxage=1e9")
        for cc in malformed:
            result = decide(cc, shared=True, elapsed=5, Age="-1", Date="garbage")
            self.assertEqual(result.action, REVALIDATE, cc)
            self.assertEqual(result.freshness_lifetime, 0, cc)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(
            decide("max-age=60, stale-while-revalidate=-5", elapsed=61).action,
            REVALIDATE,
        )


if __name__ == "__main__":
    unittest.main()
