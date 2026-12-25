import unittest

from repo_ready.http_cache_validator_d25o1_091 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    CacheDecision,
    current_age,
    evaluate_cache,
    freshness_lifetime,
    parse_age,
    parse_cache_control,
)

# Sun, 06 Nov 1994 08:49:37 GMT
T0 = 784111777
T0_DATE = "Sun, 06 Nov 1994 08:49:37 GMT"

MALFORMED_AGES = ("-1", "+5", "1.5", "abc", "", " 10", "1e3", '"-1"', '"10', "\u0661", "\u00b2")


def evaluate(cache_control: object, age: int = 0, request: object = None, shared: bool = False) -> CacheDecision:
    request_headers = {} if request is None else {"Cache-Control": request}
    return evaluate_cache(
        {"Cache-Control": cache_control}, request_headers, shared=shared, now=T0 + age, response_time=T0
    )


def action(cache_control: object, age: int = 0, request: object = None, shared: bool = False) -> str:
    return evaluate(cache_control, age, request, shared).action


class TestParse(unittest.TestCase):
    def test_response_directives_are_case_insensitive(self) -> None:
        for transform in (str.lower, str.upper, str.title):
            header = transform(
                "max-age=60, s-maxage=120, no-cache, no-store, stale-while-revalidate=30, "
                "immutable, private, public, must-revalidate, proxy-revalidate"
            )
            with self.subTest(header=header):
                self.assertEqual(
                    parse_cache_control(header),
                    CacheControl(
                        max_age=60,
                        s_maxage=120,
                        stale_while_revalidate=30,
                        no_cache=True,
                        no_store=True,
                        immutable=True,
                        private=True,
                        public=True,
                        must_revalidate=True,
                        proxy_revalidate=True,
                    ),
                )

    def test_request_directives(self) -> None:
        self.assertEqual(
            parse_cache_control("Max-Age=0, MAX-STALE=5, min-Fresh=7, No-Cache, No-Store"),
            CacheControl(max_age=0, max_stale=5, min_fresh=7, no_cache=True, no_store=True),
        )
        self.assertEqual(parse_cache_control("max-stale").max_stale, MAX_DELTA_SECONDS)

    def test_absent_and_empty_headers(self) -> None:
        for header in (None, "", " , ,", []):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header), CacheControl())

    def test_quoted_values_and_field_names(self) -> None:
        parsed = parse_cache_control('private="Set-Cookie, X-User", no-cache="X-A", max-age="60"')
        self.assertTrue(parsed.private)
        self.assertEqual(parsed.private_fields, ("set-cookie", "x-user"))
        self.assertTrue(parsed.no_cache)
        self.assertEqual(parsed.no_cache_fields, ("x-a",))
        self.assertEqual(parsed.max_age, 60)

    def test_multiple_lines_and_first_duplicate_wins(self) -> None:
        self.assertEqual(
            parse_cache_control(["max-age=10", "public, max-age=99"]), CacheControl(max_age=10, public=True)
        )

    def test_extensions_are_kept(self) -> None:
        parsed = parse_cache_control('foo, Community="a, \\"b\\""')
        self.assertEqual(parsed.extensions, (("community", 'a, "b"'), ("foo", None)))

    def test_to_dict(self) -> None:
        self.assertEqual(parse_cache_control("max-age=1").to_dict()["max_age"], 1)


class TestMalformed(unittest.TestCase):
    def test_malformed_ages_are_rejected(self) -> None:
        for name in ("max-age", "s-maxage", "stale-while-revalidate", "max-stale", "min-fresh"):
            for value in MALFORMED_AGES:
                with self.subTest(name=name, value=value):
                    parsed = parse_cache_control(f"{name}={value}, public")
                    self.assertEqual(parsed, CacheControl(public=True, malformed=(name,)))

    def test_age_without_value_is_rejected(self) -> None:
        self.assertEqual(parse_cache_control("max-age"), CacheControl(malformed=("max-age",)))

    def test_malformed_duplicate_invalidates_directive(self) -> None:
        self.assertEqual(parse_cache_control("max-age=10, max-age=-1"), CacheControl(malformed=("max-age",)))

    def test_huge_age_is_clamped(self) -> None:
        for value in ("2147483649", "9" * 10000):
            self.assertEqual(parse_cache_control(f"max-age={value}").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=" + "0" * 5000 + "7").max_age, 7)

    def test_garbage_does_not_hide_other_directives(self) -> None:
        parsed = parse_cache_control('=, =5, b@d, private="oops, no-store')
        self.assertTrue(parsed.private)
        self.assertTrue(parsed.no_store)
        self.assertEqual(parsed.malformed, ("", "b@d"))

    def test_malformed_freshness_is_stale(self) -> None:
        for value in MALFORMED_AGES:
            with self.subTest(value=value):
                self.assertEqual(action(f"max-age={value}, stale-while-revalidate=60"), REVALIDATE)
        self.assertEqual(action("max-age=60, s-maxage=-1", shared=True), REVALIDATE)
        self.assertEqual(action("max-age=60, s-maxage=-1", shared=False), STORE_FRESH)

    def test_malformed_stale_while_revalidate_is_ignored(self) -> None:
        self.assertEqual(action("max-age=10, stale-while-revalidate=-5", 11), REVALIDATE)

    def test_malformed_request_limits_revalidate(self) -> None:
        self.assertEqual(action("max-age=60", request="max-age=-1"), REVALIDATE)
        self.assertEqual(action("max-age=60", request="min-fresh=x"), REVALIDATE)

    def test_parse_age(self) -> None:
        self.assertEqual(parse_age(" 12 "), 12)
        self.assertEqual(parse_age("12, 99"), 12)
        for value in (None, "", "-1", "1.5", "abc"):
            with self.subTest(value=value):
                self.assertIsNone(parse_age(value))

    def test_malformed_age_and_date_headers_are_ignored(self) -> None:
        for value in ("-5", "1.5", "soon"):
            result = evaluate_cache(
                {"Cache-Control": "max-age=60", "Age": value, "Date": value},
                shared=False,
                now=T0 + 10,
                response_time=T0,
            )
            with self.subTest(value=value):
                self.assertEqual((result.action, result.current_age), (STORE_FRESH, 10))


class TestCalculations(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_when_shared(self) -> None:
        parsed = parse_cache_control("max-age=60, s-maxage=600")
        self.assertEqual(freshness_lifetime(parsed, shared=True), 600)
        self.assertEqual(freshness_lifetime(parsed, shared=False), 60)

    def test_expires_is_the_fallback(self) -> None:
        expires = "Sun, 06 Nov 1994 08:50:37 GMT"
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=expires, date=T0), 60)
        self.assertEqual(freshness_lifetime(CacheControl(max_age=5), shared=False, expires=expires, date=T0), 5)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires="0", date=T0), 0)
        self.assertEqual(freshness_lifetime(CacheControl(), shared=False, expires=T0_DATE, date=T0 + 9), 0)
        self.assertIsNone(freshness_lifetime(CacheControl(), shared=False))

    def test_current_age(self) -> None:
        self.assertEqual(current_age(now=T0 + 10, response_time=T0), 10)
        # The Age header plus the response delay exceeds the apparent age.
        self.assertEqual(
            current_age(now=T0 + 10, response_time=T0, request_time=T0 - 2, date=T0 - 3, age=20), 32
        )
        # The apparent age exceeds the Age header.
        self.assertEqual(current_age(now=T0 + 10, response_time=T0, date=T0 - 50, age=20), 60)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        self.assertEqual(
            current_age(now=T0 - 5, response_time=T0, request_time=T0 + 5, date=T0 + 100), 0
        )

    def test_evaluate_reads_headers_case_insensitively(self) -> None:
        result = evaluate_cache(
            {"DATE": T0_DATE, "expires": "Sun, 06 Nov 1994 08:50:37 GMT", "aGe": "5"},
            shared=True,
            now=T0 + 20,
            response_time=T0 + 2,
            request_time=T0 + 1,
        )
        self.assertEqual(result, CacheDecision(STORE_FRESH, "fresh", 60, 24))
        self.assertEqual(result.to_dict()["action"], "store_fresh")


class TestActions(unittest.TestCase):
    def test_action_names(self) -> None:
        self.assertEqual(ACTIONS, ("store_fresh", "revalidate", "serve_stale", "bypass"))

    def test_fresh_until_lifetime_is_reached(self) -> None:
        for shared in (True, False):
            self.assertEqual(action("max-age=60", 59, shared=shared), STORE_FRESH)
            self.assertEqual(action("max-age=60", 60, shared=shared), REVALIDATE)

    def test_s_maxage_override(self) -> None:
        self.assertEqual(action("max-age=10, s-maxage=100", 50, shared=True), STORE_FRESH)
        self.assertEqual(action("max-age=10, s-maxage=100", 50, shared=False), REVALIDATE)
        self.assertEqual(action("max-age=100, s-maxage=0", 50, shared=True), REVALIDATE)
        self.assertEqual(action("max-age=100, s-maxage=0", 50, shared=False), STORE_FRESH)

    def test_no_store_takes_precedence(self) -> None:
        header = "public, max-age=600, s-maxage=600, immutable, no-cache, stale-while-revalidate=60, No-Store"
        for shared in (True, False):
            for age in (0, 610, 9999):
                with self.subTest(shared=shared, age=age):
                    self.assertEqual(action(header, age, shared=shared), BYPASS)
            self.assertEqual(action("max-age=600", request="no-store", shared=shared), BYPASS)

    def test_private_bypasses_only_shared_caches(self) -> None:
        for header in ("private, max-age=60", 'private="set-cookie", max-age=60'):
            self.assertEqual(action(header, shared=True), BYPASS)
            self.assertEqual(action(header, shared=False), STORE_FRESH)

    def test_no_cache_revalidates(self) -> None:
        self.assertEqual(action("no-cache, max-age=60, stale-while-revalidate=60"), REVALIDATE)
        self.assertEqual(action("max-age=60, immutable", request="no-cache"), REVALIDATE)

    def test_missing_freshness_information_revalidates(self) -> None:
        self.assertEqual(action("public, stale-while-revalidate=60"), REVALIDATE)

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        for shared in (True, False):
            for age, expected in ((59, STORE_FRESH), (60, SERVE_STALE), (90, SERVE_STALE), (91, REVALIDATE)):
                with self.subTest(shared=shared, age=age):
                    self.assertEqual(action(header, age, shared=shared), expected)

    def test_stale_serving_is_prohibited(self) -> None:
        tail = ", max-age=60, stale-while-revalidate=30"
        for name, private_action in (
            ("must-revalidate", REVALIDATE),
            ("proxy-revalidate", SERVE_STALE),
            ("s-maxage=60", SERVE_STALE),
        ):
            with self.subTest(name=name):
                self.assertEqual(action(name + tail, 70, "max-stale", shared=True), REVALIDATE)
                self.assertEqual(action(name + tail, 70, "max-stale", shared=False), private_action)

    def test_request_max_stale(self) -> None:
        self.assertEqual(action("max-age=60", 70, "max-stale=10"), SERVE_STALE)
        self.assertEqual(action("max-age=60", 71, "max-stale=10"), REVALIDATE)
        self.assertEqual(action("max-age=60", 9999, "max-stale"), SERVE_STALE)

    def test_request_max_age_and_min_fresh(self) -> None:
        self.assertEqual(action("max-age=60", 10, "max-age=10"), STORE_FRESH)
        self.assertEqual(action("max-age=60", 11, "max-age=10"), REVALIDATE)
        self.assertEqual(action("max-age=60", 0, "max-age=0"), REVALIDATE)
        self.assertEqual(action("max-age=60", 40, "min-fresh=20"), STORE_FRESH)
        self.assertEqual(action("max-age=60", 41, "min-fresh=20"), REVALIDATE)

    def test_immutable_skips_reload_validation_only_while_fresh(self) -> None:
        self.assertEqual(action("max-age=60, immutable", 10, "max-age=0"), STORE_FRESH)
        self.assertEqual(action("max-age=60, immutable", 60, "max-age=0"), REVALIDATE)
        self.assertEqual(action("max-age=60, immutable", 60), REVALIDATE)

    def test_authorization_restricts_shared_caches(self) -> None:
        for header, shared, expected in (
            ("max-age=60", True, BYPASS),
            ("max-age=60", False, STORE_FRESH),
            ("max-age=60, public", True, STORE_FRESH),
            ("max-age=60, must-revalidate", True, STORE_FRESH),
            ("s-maxage=60", True, STORE_FRESH),
        ):
            with self.subTest(header=header, shared=shared):
                result = evaluate_cache(
                    {"Cache-Control": header},
                    {"authorization": "Basic abc"},
                    shared=shared,
                    now=T0,
                    response_time=T0,
                )
                self.assertEqual(result.action, expected)
