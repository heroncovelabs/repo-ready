import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d24a6_105 import (
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    evaluate_cache,
    parse_cache_control,
)

T0 = 1_700_000_000


def decide(cache_control, age=0, *, shared=False, request=None, headers=None, **kw):
    response = dict(headers or {})
    if cache_control is not None:
        response["Cache-Control"] = cache_control
    request_headers = None if request is None else {"Cache-Control": request}
    kw.setdefault("request_headers", request_headers)
    return evaluate_cache(
        response, shared=shared, response_time=T0, now=T0 + age, **kw
    )


class ParseTests(unittest.TestCase):
    def test_names_are_case_insensitive(self):
        parsed = parse_cache_control(
            "Max-Age=60, S-MAXAGE=30, No-Cache, NO-STORE, "
            "Stale-While-Revalidate=5, Immutable, PRIVATE, Public"
        )
        self.assertEqual(parsed.seconds("max-age"), 60)
        self.assertEqual(parsed.seconds("S-MaxAge"), 30)
        self.assertEqual(parsed.seconds("stale-while-revalidate"), 5)
        for name in ("no-cache", "no-store", "immutable", "private", "public"):
            self.assertTrue(parsed.has(name), name)

    def test_quoted_strings_and_multiple_lines(self):
        parsed = parse_cache_control(
            ['private="Set-Cookie, no-store", max-age="10"', "public"]
        )
        self.assertFalse(parsed.has("no-store"))
        self.assertTrue(parsed.has("public"))
        self.assertEqual(parsed.seconds("max-age"), 10)

    def test_unterminated_quote_does_not_hide_directives(self):
        self.assertTrue(parse_cache_control('x="abc, no-store').has("no-store"))

    def test_malformed_delta_seconds_are_rejected(self):
        for value in ("-1", "1.5", "abc", "", "+5", "1e3", "\u0663", " 5"):
            parsed = parse_cache_control(f"max-age={value}")
            self.assertIsNone(parsed.seconds("max-age"), repr(value))
            self.assertIn("max-age", parsed.invalid, repr(value))

    def test_conflicting_duplicates_and_huge_values(self):
        self.assertIsNone(
            parse_cache_control("max-age=1, max-age=2").seconds("max-age")
        )
        self.assertEqual(
            parse_cache_control("max-age=" + "9" * 5000).seconds("max-age"),
            MAX_DELTA_SECONDS,
        )

    def test_garbage_and_empty_input(self):
        self.assertEqual(parse_cache_control(None).directives, ())
        parsed = parse_cache_control(",, =5, bad name, ;")
        self.assertEqual(parsed.directives, ())
        self.assertEqual(parsed.malformed, ("=5", "bad name", ";"))


class FreshnessTests(unittest.TestCase):
    def test_s_maxage_overrides_only_in_shared_cache(self):
        value = "max-age=60, s-maxage=600"
        shared = decide(value, 120, shared=True)
        private = decide(value, 120)
        self.assertEqual((shared.freshness_lifetime, shared.action), (600, STORE_FRESH))
        self.assertEqual((private.freshness_lifetime, private.action), (60, REVALIDATE))

    def test_current_age_follows_rfc_calculation(self):
        headers = {"Date": formatdate(T0 - 30, usegmt=True), "Age": "10"}
        result = evaluate_cache(
            headers,
            shared=False,
            request_time=T0 - 25,
            response_time=T0,
            now=T0 + 5,
        )
        self.assertEqual(result.current_age, 40)  # max(30, 10 + 25) + 5

    def test_invalid_age_field_is_ignored(self):
        for value in ("-5", "1.5", "soon"):
            result = decide("max-age=60", 7, headers={"Age": value})
            self.assertEqual(result.current_age, 7, value)

    def test_expires_and_heuristic_lifetimes(self):
        date = formatdate(T0, usegmt=True)
        expires = {"Date": date, "Expires": formatdate(T0 + 90, usegmt=True)}
        self.assertEqual(decide(None, headers=expires).freshness_lifetime, 90)
        self.assertEqual(decide(None, headers={"Expires": "0"}).action, REVALIDATE)
        modified = {
            "Date": date,
            "Last-Modified": formatdate(T0 - 1000, usegmt=True),
        }
        self.assertEqual(decide(None, headers=modified).freshness_lifetime, 100)

    def test_malformed_freshness_is_stale(self):
        for value in ("max-age=-1", "max-age=ten", "max-age=1.5"):
            result = decide(value + ", stale-while-revalidate=60")
            self.assertEqual(result.freshness_lifetime, 0, value)
            self.assertEqual(result.action, REVALIDATE, value)


class ActionTests(unittest.TestCase):
    def test_no_store_takes_precedence(self):
        value = "public, max-age=600, immutable, stale-while-revalidate=60, no-store"
        for shared in (True, False):
            result = decide(value, shared=shared)
            self.assertEqual((result.action, result.storable), (BYPASS, False))
        self.assertEqual(decide("max-age=600", request="no-store").action, BYPASS)

    def test_private_and_authorization_in_shared_cache(self):
        self.assertEqual(decide("private, max-age=60", shared=True).action, BYPASS)
        self.assertEqual(decide("private, max-age=60").action, STORE_FRESH)
        auth = {"Authorization": "Bearer x"}
        self.assertEqual(
            decide("max-age=60", shared=True, request_headers=auth).action, BYPASS
        )
        self.assertEqual(
            decide("public, max-age=60", shared=True, request_headers=auth).action,
            STORE_FRESH,
        )

    def test_uncacheable_method_and_status(self):
        self.assertEqual(decide("max-age=60", method="POST").action, BYPASS)
        self.assertEqual(decide(None, status=500).action, BYPASS)

    def test_stale_while_revalidate_window(self):
        value = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(decide(value, 59).action, STORE_FRESH)
        self.assertEqual(decide(value, 60).action, SERVE_STALE)
        self.assertEqual(decide(value, 90).action, SERVE_STALE)
        self.assertEqual(decide(value, 91).action, REVALIDATE)

    def test_revalidation_directives_forbid_stale(self):
        base = "max-age=60, stale-while-revalidate=30, "
        self.assertEqual(decide(base + "must-revalidate", 70).action, REVALIDATE)
        self.assertEqual(
            decide(base + "proxy-revalidate", 70, shared=True).action, REVALIDATE
        )
        self.assertEqual(decide(base + "proxy-revalidate", 70).action, SERVE_STALE)
        self.assertEqual(decide(base + "no-cache", 1).action, REVALIDATE)

    def test_request_directives(self):
        self.assertEqual(decide("max-age=60", 1, request="no-cache").action, REVALIDATE)
        self.assertEqual(
            decide("max-age=60", 20, request="max-age=10").action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60", 50, request="min-fresh=20").action, REVALIDATE
        )
        self.assertEqual(
            decide("max-age=60", 90, request="max-stale=30").action, SERVE_STALE
        )
        self.assertEqual(
            decide("max-age=60", 900, request="max-stale").action, SERVE_STALE
        )
        self.assertEqual(
            decide("max-age=60", 90, request="max-stale=-1").action, REVALIDATE
        )
        self.assertTrue(
            decide("max-age=60", 90, request="only-if-cached").gateway_timeout
        )

    def test_immutable_reload_in_private_cache(self):
        value = "max-age=60, immutable"
        self.assertEqual(decide(value, 5, request="max-age=0").action, STORE_FRESH)
        self.assertEqual(
            decide(value, 5, request="max-age=0", shared=True).action, REVALIDATE
        )
        self.assertEqual(decide(value, 61, request="max-age=0").action, REVALIDATE)


if __name__ == "__main__":
    unittest.main()
