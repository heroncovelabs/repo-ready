import json
import math
import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d25o6b_011 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    CacheDecision,
    StoredResponse,
    current_age,
    decide,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_700_000_000


def stored(cache_control: str, **headers: str) -> StoredResponse:
    return StoredResponse.from_headers(
        {"Cache-Control": cache_control, **headers}, request_time=T0, response_time=T0
    )


def decision(
    response: str, age: float = 0, *, shared: bool = False, request: str = "", authorized: bool = False
) -> CacheDecision:
    return decide(
        stored(response),
        now=T0 + age,
        shared=shared,
        request=parse_cache_control(request),
        authorized=authorized,
    )


class TestParse(unittest.TestCase):
    def test_response_directives_are_case_insensitive(self) -> None:
        header = (
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "IMMUTABLE, Private, pUbLiC, Must-Revalidate, Proxy-Revalidate"
        )
        expected = CacheControl(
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
        )
        for text in (header, header.lower(), header.upper()):
            with self.subTest(text=text):
                self.assertEqual(parse_cache_control(text), expected)

    def test_request_directives(self) -> None:
        self.assertEqual(
            parse_cache_control("MAX-AGE=0, Max-Stale=5, min-FRESH=7, No-Cache"),
            CacheControl(max_age=0, max_stale=5, min_fresh=7, no_cache=True),
        )
        self.assertEqual(parse_cache_control("max-stale").max_stale, MAX_DELTA_SECONDS)

    def test_empty_unknown_and_repeated_lines(self) -> None:
        for header in (None, "", " , ,", [], "community=\"UCI\", foo"):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header), CacheControl())
        self.assertEqual(
            parse_cache_control(["max-age=5", "public, max-age=9"]),
            CacheControl(max_age=5, public=True),
        )

    def test_quoted_values(self) -> None:
        parsed = parse_cache_control('private="X-A, no-store", ext="a\\", no-cache", max-age="10"')
        self.assertEqual(parsed, CacheControl(private=True, max_age=10))

    def test_unterminated_quote_does_not_hide_no_store(self) -> None:
        self.assertTrue(parse_cache_control('private="x, no-store').no_store)

    def test_malformed_ages_are_rejected(self) -> None:
        for value in ("=-1", "=abc", "=1.5", "=+5", "=", "", "= 5", " =5", '="5', '="-5"', "=\u0665", "=5 6"):
            for name in ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh"):
                with self.subTest(name=name, value=value):
                    parsed = parse_cache_control(f"public, {name}{value}")
                    self.assertIsNone(getattr(parsed, name.replace("-", "_")))
                    self.assertEqual(parsed.invalid_ages, {name})
                    self.assertEqual(parsed.malformed, (f"{name}{value}",))
                    self.assertTrue(parsed.public)

    def test_malformed_duplicate_rejects_directive(self) -> None:
        self.assertIsNone(parse_cache_control("max-age=60, max-age=-1").max_age)
        self.assertIsNone(parse_cache_control("max-age=x, max-age=60").max_age)

    def test_malformed_names_are_reported(self) -> None:
        self.assertEqual(parse_cache_control("=5, max age=1, public").malformed, ("=5", "max age=1"))

    def test_huge_ages_are_clamped(self) -> None:
        for digits in ("2147483649", "9" * 10_000):
            self.assertEqual(parse_cache_control(f"max-age={digits}").max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=" + "0" * 5_000 + "7").max_age, 7)


class TestFreshnessAndAge(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_in_shared_cache(self) -> None:
        response = stored("max-age=60, s-maxage=10")
        self.assertEqual(freshness_lifetime(response, shared=True), 10)
        self.assertEqual(freshness_lifetime(response, shared=False), 60)

    def test_expires_is_used_after_max_age(self) -> None:
        dates = {"DATE": formatdate(T0, usegmt=True), "expires": formatdate(T0 + 90, usegmt=True)}
        self.assertEqual(freshness_lifetime(stored("public", **dates), shared=False), 90)
        self.assertEqual(freshness_lifetime(stored("max-age=5", **dates), shared=False), 5)
        self.assertEqual(freshness_lifetime(stored("max-age=-5", **dates), shared=False), 0)
        self.assertEqual(freshness_lifetime(stored("public", Expires="0"), shared=False), 0)
        self.assertEqual(freshness_lifetime(stored("public"), shared=False), 0)

    def test_current_age(self) -> None:
        def age(date: float, age_value: int) -> float:
            response = StoredResponse(
                CacheControl(), request_time=T0, response_time=T0 + 4, age_value=age_value, date_value=date
            )
            return current_age(response, now=T0 + 10)

        self.assertEqual(age(T0, 20), 20 + 4 + 6)  # Age plus response delay dominates
        self.assertEqual(age(T0 - 100, 20), 104 + 6)  # apparent age dominates
        self.assertEqual(age(T0 + 50, 0), 4 + 6)  # origin clock ahead of ours

    def test_age_header(self) -> None:
        for value, expected in (("7", 7), ("7, 9", 7), ("-7", 0), ("x", 0), ("1.5", 0), ("", 0)):
            with self.subTest(value=value):
                self.assertEqual(current_age(stored("", Age=value), now=T0), expected)

    def test_invalid_date_and_backwards_clock(self) -> None:
        self.assertEqual(current_age(stored("", Date="nonsense"), now=T0 + 3), 3)
        self.assertEqual(current_age(stored(""), now=T0 - 3), 0)

    def test_times_are_validated(self) -> None:
        with self.assertRaises(ValueError):
            current_age(stored(""), now=math.nan)
        with self.assertRaises(TypeError):
            StoredResponse(CacheControl(), request_time="0", response_time=0)
        with self.assertRaises(ValueError):
            StoredResponse(CacheControl(), request_time=0, response_time=0, age_value=-1)
        with self.assertRaises(ValueError):
            StoredResponse(CacheControl(), request_time=0, response_time=0, date_value=math.nan)

    def test_header_without_values_counts_as_absent(self) -> None:
        headers = {"Cache-Control": ["max-age=60"], "Age": [], "Date": [], "Expires": []}
        response = StoredResponse.from_headers(headers, request_time=T0, response_time=T0)
        self.assertEqual(response, stored("max-age=60"))


class TestDecide(unittest.TestCase):
    def check(self, expected: CacheAction, response: str, age: float = 0, **kwargs: object) -> None:
        with self.subTest(response=response, age=age, **kwargs):
            self.assertIs(decision(response, age, **kwargs).action, expected)

    def test_fresh_until_lifetime_is_reached(self) -> None:
        for shared in (False, True):
            self.check(CacheAction.STORE_FRESH, "max-age=60", 59, shared=shared)
            self.check(CacheAction.REVALIDATE, "max-age=60", 60, shared=shared)

    def test_s_maxage_override(self) -> None:
        self.check(CacheAction.REVALIDATE, "max-age=60, s-maxage=10", 30, shared=True)
        self.check(CacheAction.STORE_FRESH, "max-age=60, s-maxage=10", 30, shared=False)
        self.check(CacheAction.STORE_FRESH, "max-age=0, s-maxage=60", 30, shared=True)
        self.check(CacheAction.REVALIDATE, "max-age=0, s-maxage=60", 30, shared=False)

    def test_no_store_takes_precedence(self) -> None:
        everything = "public, immutable, no-cache, max-age=60, s-maxage=60, stale-while-revalidate=60"
        for shared in (False, True):
            self.check(CacheAction.BYPASS, f"{everything}, no-store", shared=shared)
            self.check(CacheAction.BYPASS, everything, shared=shared, request="no-cache, no-store")

    def test_private_only_bypasses_shared_cache(self) -> None:
        for header in ("private, max-age=60", 'private="x", max-age=60', "public, private, max-age=60"):
            self.check(CacheAction.BYPASS, header, shared=True)
            self.check(CacheAction.STORE_FRESH, header, shared=False)

    def test_authorized_responses_need_permission_in_shared_cache(self) -> None:
        self.check(CacheAction.BYPASS, "max-age=60", shared=True, authorized=True)
        self.check(CacheAction.STORE_FRESH, "max-age=60", shared=False, authorized=True)
        for permission in ("public", "must-revalidate", "s-maxage=60"):
            self.check(CacheAction.STORE_FRESH, f"max-age=60, {permission}", shared=True, authorized=True)

    def test_no_cache_revalidates_even_when_fresh(self) -> None:
        self.check(CacheAction.REVALIDATE, "no-cache, max-age=60, stale-while-revalidate=60")
        self.check(CacheAction.REVALIDATE, "max-age=60", request="no-cache")

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        for shared in (False, True):
            self.check(CacheAction.STORE_FRESH, header, 59, shared=shared)
            self.check(CacheAction.SERVE_STALE, header, 60, shared=shared)
            self.check(CacheAction.SERVE_STALE, header, 90, shared=shared)
            self.check(CacheAction.REVALIDATE, header, 91, shared=shared)
        self.check(CacheAction.REVALIDATE, "max-age=60, stale-while-revalidate=0", 60)

    def test_stale_use_can_be_forbidden(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        self.check(CacheAction.REVALIDATE, f"{header}, must-revalidate", 70)
        for directive in ("proxy-revalidate", "s-maxage=60"):
            self.check(CacheAction.REVALIDATE, f"{header}, {directive}", 70, shared=True)
            self.check(CacheAction.SERVE_STALE, f"{header}, {directive}", 70, shared=False)

    def test_request_limits(self) -> None:
        self.check(CacheAction.STORE_FRESH, "max-age=60", 10, request="max-age=10")
        self.check(CacheAction.REVALIDATE, "max-age=60", 11, request="max-age=10")
        self.check(CacheAction.STORE_FRESH, "max-age=60", 40, request="min-fresh=20")
        self.check(CacheAction.REVALIDATE, "max-age=60", 41, request="min-fresh=20")
        self.check(CacheAction.SERVE_STALE, "max-age=60", 65, request="max-stale=5")
        self.check(CacheAction.REVALIDATE, "max-age=60", 66, request="max-stale=5")
        self.check(CacheAction.SERVE_STALE, "max-age=60", 9999, request="max-stale")
        swr = "max-age=60, stale-while-revalidate=30"
        self.check(CacheAction.REVALIDATE, swr, 70, request="max-stale=5")
        self.check(CacheAction.REVALIDATE, swr, 70, request="max-age=100")

    def test_immutable_ignores_reload_while_fresh(self) -> None:
        self.check(CacheAction.STORE_FRESH, "max-age=60, immutable", 10, request="max-age=0")
        self.check(CacheAction.REVALIDATE, "max-age=60, immutable", 10, request="no-cache")
        self.check(CacheAction.REVALIDATE, "max-age=60, immutable", 60, request="max-age=0")

    def test_malformed_headers_never_yield_reuse(self) -> None:
        for value in ("-1", "abc", "1.5", ""):
            self.check(CacheAction.REVALIDATE, f"max-age={value}, stale-while-revalidate=60")
            self.check(CacheAction.REVALIDATE, f"max-age=60, s-maxage={value}", shared=True)
            self.check(CacheAction.STORE_FRESH, f"max-age=60, s-maxage={value}", shared=False)
            self.check(CacheAction.STORE_FRESH, f"max-age={value}, s-maxage=60", shared=True)
            self.check(CacheAction.REVALIDATE, f"max-age=60, stale-while-revalidate={value}", 61)
            self.check(CacheAction.REVALIDATE, "max-age=60", request=f"max-age={value}")
        self.check(CacheAction.BYPASS, "max-age=-1, no-store")

    def test_decision_is_deterministic_and_serializable(self) -> None:
        first = decision("max-age=60, stale-while-revalidate=30", 70)
        self.assertEqual(first, decision("max-age=60, stale-while-revalidate=30", 70))
        self.assertEqual(
            json.loads(json.dumps(first.to_dict())),
            {
                "action": "serve_stale",
                "reason": "within stale-while-revalidate",
                "freshness_lifetime": 60,
                "current_age": 70,
            },
        )


if __name__ == "__main__":
    unittest.main()
