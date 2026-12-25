import json
import unittest

from repo_ready.http_cache_validator_d25o3_186 import (
    MAX_DELTA_SECONDS,
    CacheAction,
    CacheControl,
    CacheDecision,
    compute_current_age,
    compute_freshness_lifetime,
    decide_cache_action,
    parse_cache_control,
    parse_delta_seconds,
)

# Sun, 06 Nov 1994 08:49:37 GMT
T0 = 784111777
DATE = "Sun, 06 Nov 1994 08:49:37 GMT"
DATE_PLUS_60 = "Sun, 06 Nov 1994 08:50:37 GMT"


def decide(
    response: str, *, age: int = 0, request: str = "", shared: bool = False, **request_headers: str
) -> CacheDecision:
    return decide_cache_action(
        {"Cache-Control": request, **request_headers},
        {"Cache-Control": response, "Date": DATE},
        shared=shared,
        now=T0 + age,
        response_time=T0,
    )


class TestParseCacheControl(unittest.TestCase):
    def test_all_directives_case_insensitively(self) -> None:
        header = (
            "Max-Age=60, S-MAXAGE=120, No-Cache, NO-STORE, Stale-While-Revalidate=30, "
            "Immutable, PRIVATE, Public, Must-Revalidate, Proxy-Revalidate"
        )
        expected = CacheControl(
            max_age=60,
            s_maxage=120,
            stale_while_revalidate=30,
            no_cache=True,
            no_store=True,
            private=True,
            public=True,
            immutable=True,
            must_revalidate=True,
            proxy_revalidate=True,
        )
        for value in (header, header.lower(), header.upper()):
            with self.subTest(value=value):
                self.assertEqual(parse_cache_control(value), expected)

    def test_request_directives(self) -> None:
        parsed = parse_cache_control("MAX-AGE=0, Max-Stale=5, Min-Fresh=10, no-cache")
        self.assertEqual(
            parsed, CacheControl(max_age=0, max_stale=5, min_fresh=10, no_cache=True)
        )
        self.assertEqual(parse_cache_control("max-stale").max_stale, MAX_DELTA_SECONDS)

    def test_empty_and_unknown(self) -> None:
        for value in (None, "", " , ,", "community=UCI, x-flag"):
            with self.subTest(value=value):
                self.assertEqual(parse_cache_control(value), CacheControl())

    def test_quoted_arguments(self) -> None:
        parsed = parse_cache_control('private="set-cookie, no-store", max-age="60"')
        self.assertEqual(parsed, CacheControl(private=True, max_age=60))

    def test_unterminated_quote_does_not_hide_later_directives(self) -> None:
        self.assertTrue(parse_cache_control('private="x, no-store').no_store)

    def test_malformed_durations_are_rejected(self) -> None:
        for value in ("-1", "1.5", "+5", "abc", "", '"', "1 2", "\u0663", "1_0", "0x10"):
            for name in ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh"):
                with self.subTest(name=name, value=value):
                    parsed = parse_cache_control(f"{name}={value}, public")
                    self.assertEqual(parsed.rejected, {name})
                    self.assertEqual(parsed.malformed, (f"{name}={value}",))
                    self.assertIsNone(getattr(parsed, name.replace("-", "_")))
                    self.assertTrue(parsed.public)

    def test_missing_argument_and_bad_name(self) -> None:
        parsed = parse_cache_control("max-age, =5, no store, public")
        self.assertEqual(parsed.malformed, ("max-age", "=5", "no store"))
        self.assertTrue(parsed.public)

    def test_duplicates(self) -> None:
        self.assertEqual(parse_cache_control("max-age=5, max-age=9").max_age, 5)
        for value in ("max-age=5, max-age=x", "max-age=x, max-age=5"):
            with self.subTest(value=value):
                self.assertIsNone(parse_cache_control(value).max_age)

    def test_large_values_are_clamped(self) -> None:
        self.assertEqual(parse_delta_seconds("9" * 10000), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("2147483649"), MAX_DELTA_SECONDS)
        self.assertEqual(parse_delta_seconds("0" * 10000 + "7"), 7)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_when_shared(self) -> None:
        headers = {"cache-control": "max-age=60, s-maxage=10", "Expires": DATE}
        self.assertEqual(compute_freshness_lifetime(headers, shared=True), 10)
        self.assertEqual(compute_freshness_lifetime(headers, shared=False), 60)

    def test_expires(self) -> None:
        headers = {"EXPIRES": DATE_PLUS_60, "date": DATE}
        self.assertEqual(compute_freshness_lifetime(headers, shared=False), 60)
        del headers["date"]
        self.assertEqual(
            compute_freshness_lifetime(headers, shared=False, response_time=T0 + 20), 40
        )
        self.assertEqual(compute_freshness_lifetime(headers, shared=False), 0)

    def test_past_invalid_or_missing_expiration_is_zero(self) -> None:
        for headers in (
            {},
            {"Expires": "0", "Date": DATE},
            {"Expires": DATE, "Date": DATE_PLUS_60},
            {"Expires": DATE_PLUS_60, "Date": DATE, "Cache-Control": "max-age=-1"},
        ):
            with self.subTest(headers=headers):
                self.assertEqual(compute_freshness_lifetime(headers, shared=False), 0)

    def test_malformed_s_maxage_only_affects_shared_caches(self) -> None:
        headers = {"Cache-Control": "max-age=60, s-maxage=-5"}
        self.assertEqual(compute_freshness_lifetime(headers, shared=True), 0)
        self.assertEqual(compute_freshness_lifetime(headers, shared=False), 60)

    def test_repeated_header_lines_are_combined(self) -> None:
        headers = [("Cache-Control", "public"), ("cache-control", "max-age=7")]
        self.assertEqual(compute_freshness_lifetime(headers, shared=False), 7)


class TestCurrentAge(unittest.TestCase):
    def test_age_plus_delay_and_resident_time(self) -> None:
        age = compute_current_age(
            {"Age": "10", "Date": DATE}, now=T0 + 9, response_time=T0 + 4, request_time=T0 + 1
        )
        self.assertEqual(age, 18)

    def test_apparent_age_wins_when_larger(self) -> None:
        age = compute_current_age({"Age": "10", "Date": DATE}, now=T0 + 35, response_time=T0 + 30)
        self.assertEqual(age, 35)

    def test_malformed_age_and_date_are_ignored(self) -> None:
        for value in ("-5", "1.5", "abc", ""):
            with self.subTest(value=value):
                headers = {"Age": value, "Date": "not a date"}
                self.assertEqual(compute_current_age(headers, now=T0 + 3, response_time=T0), 3)

    def test_first_age_member_is_used(self) -> None:
        self.assertEqual(compute_current_age({"Age": "5, 9"}, now=T0, response_time=T0), 5)

    def test_clock_skew_never_gives_negative_age(self) -> None:
        age = compute_current_age(
            {"Date": DATE_PLUS_60}, now=T0 - 5, response_time=T0, request_time=T0 + 5
        )
        self.assertEqual(age, 0)


class TestDecideCacheAction(unittest.TestCase):
    def check(self, decision: CacheDecision, action: CacheAction, reason: str) -> None:
        self.assertEqual((decision.action, decision.reason), (action, reason))

    def test_fresh_until_lifetime_is_reached(self) -> None:
        self.check(decide("max-age=60", age=59), CacheAction.STORE_FRESH, "fresh")
        self.check(decide("max-age=60", age=60), CacheAction.REVALIDATE, "stale")

    def test_s_maxage_override(self) -> None:
        header = "max-age=60, s-maxage=10"
        self.assertEqual(decide(header, age=20).action, CacheAction.STORE_FRESH)
        self.check(
            decide(header, age=20, shared=True), CacheAction.REVALIDATE, "stale with s-maxage"
        )
        self.assertEqual(
            decide("max-age=0, s-maxage=60", age=20, shared=True).action, CacheAction.STORE_FRESH
        )

    def test_no_store_takes_precedence(self) -> None:
        everything = "public, max-age=60, s-maxage=60, immutable, no-cache, No-Store"
        for shared in (True, False):
            with self.subTest(shared=shared):
                self.check(
                    decide(everything, shared=shared), CacheAction.BYPASS, "response no-store"
                )
                self.check(
                    decide("max-age=60", request="no-store, max-stale", shared=shared),
                    CacheAction.BYPASS,
                    "request no-store",
                )

    def test_private_bypasses_only_shared_caches(self) -> None:
        header = "private, public, max-age=60"
        self.assertEqual(decide(header, shared=True).action, CacheAction.BYPASS)
        self.assertEqual(decide(header, shared=False).action, CacheAction.STORE_FRESH)

    def test_authorization_in_shared_cache(self) -> None:
        auth = {"Authorization": "Bearer x"}
        self.assertEqual(decide("max-age=60", shared=True, **auth).action, CacheAction.BYPASS)
        self.assertEqual(decide("max-age=60", **auth).action, CacheAction.STORE_FRESH)
        for extra in ("public", "s-maxage=60", "must-revalidate"):
            with self.subTest(extra=extra):
                decision = decide(f"max-age=60, {extra}", shared=True, **auth)
                self.assertEqual(decision.action, CacheAction.STORE_FRESH)

    def test_no_cache_revalidates_fresh_response(self) -> None:
        self.check(decide("max-age=60, no-cache"), CacheAction.REVALIDATE, "response no-cache")
        self.check(
            decide("max-age=60, immutable", request="no-cache"),
            CacheAction.REVALIDATE,
            "request no-cache",
        )

    def test_stale_while_revalidate_window(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        for shared in (True, False):
            for age, action in (
                (59, CacheAction.STORE_FRESH),
                (60, CacheAction.SERVE_STALE),
                (90, CacheAction.SERVE_STALE),
                (91, CacheAction.REVALIDATE),
            ):
                with self.subTest(shared=shared, age=age):
                    self.assertEqual(decide(header, age=age, shared=shared).action, action)

    def test_stale_while_revalidate_prohibited(self) -> None:
        swr = "max-age=60, stale-while-revalidate=30"
        self.assertEqual(
            decide(f"{swr}, must-revalidate", age=70).action, CacheAction.REVALIDATE
        )
        for extra in ("proxy-revalidate", "s-maxage=60"):
            with self.subTest(extra=extra):
                header = f"{swr}, {extra}"
                self.assertEqual(
                    decide(header, age=70, shared=True).action, CacheAction.REVALIDATE
                )
                self.assertEqual(decide(header, age=70).action, CacheAction.SERVE_STALE)
        self.check(
            decide(swr, age=70, request="max-age=100"),
            CacheAction.REVALIDATE,
            "request max-age refuses stale",
        )
        self.check(
            decide(swr, age=70, request="max-stale=5"),
            CacheAction.REVALIDATE,
            "request max-stale exceeded",
        )

    def test_request_limits(self) -> None:
        cases = (
            ("max-age=10", 10, CacheAction.STORE_FRESH),
            ("max-age=10", 11, CacheAction.REVALIDATE),
            ("min-fresh=20", 40, CacheAction.STORE_FRESH),
            ("min-fresh=20", 41, CacheAction.REVALIDATE),
            ("max-stale=5", 65, CacheAction.SERVE_STALE),
            ("max-stale=5", 66, CacheAction.REVALIDATE),
            ("max-stale", 5000, CacheAction.SERVE_STALE),
        )
        for request, age, action in cases:
            with self.subTest(request=request, age=age):
                self.assertEqual(decide("max-age=60", age=age, request=request).action, action)

    def test_immutable_ignores_reload_only_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.assertEqual(
            decide(header, age=30, request="max-age=0").action, CacheAction.STORE_FRESH
        )
        self.assertEqual(
            decide(header, age=70, request="max-age=0").action, CacheAction.REVALIDATE
        )

    def test_malformed_headers_revalidate(self) -> None:
        for value in ("-1", "1.5", "abc", ""):
            with self.subTest(value=value):
                self.check(
                    decide(f"max-age={value}, stale-while-revalidate=60"),
                    CacheAction.REVALIDATE,
                    "malformed response max-age",
                )
                self.check(
                    decide(f"max-age=60, s-maxage={value}", shared=True),
                    CacheAction.REVALIDATE,
                    "malformed response s-maxage",
                )
                self.check(
                    decide("max-age=60", request=f"max-age={value}"),
                    CacheAction.REVALIDATE,
                    "malformed request max-age",
                )
                self.check(
                    decide("max-age=60", request=f"min-fresh={value}"),
                    CacheAction.REVALIDATE,
                    "malformed request min-fresh",
                )
                self.check(
                    decide(f"max-age=60, stale-while-revalidate={value}", age=61),
                    CacheAction.REVALIDATE,
                    "stale",
                )

    def test_valid_s_maxage_outranks_malformed_max_age_when_shared(self) -> None:
        header = "max-age=-1, s-maxage=60"
        self.assertEqual(decide(header, shared=True).action, CacheAction.STORE_FRESH)
        self.assertEqual(decide(header).action, CacheAction.REVALIDATE)

    def test_deterministic_and_json_serializable(self) -> None:
        decision = decide("max-age=60", age=5)
        self.assertEqual(decision, decide("max-age=60", age=5))
        data = json.loads(json.dumps(decision.to_dict()))
        self.assertEqual(
            data,
            {
                "action": "store_fresh",
                "reason": "fresh",
                "freshness_lifetime": 60,
                "current_age": 5,
            },
        )


if __name__ == "__main__":
    unittest.main()
