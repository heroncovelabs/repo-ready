import unittest
from email.utils import formatdate

from repo_ready.http_cache_validator_d24a6_129 import (
    ACTIONS,
    BYPASS,
    MAX_DELTA_SECONDS,
    REVALIDATE,
    SERVE_STALE,
    STORE_FRESH,
    CacheControl,
    CacheDecision,
    Freshness,
    current_age,
    decide_cache_action,
    freshness_lifetime,
    parse_cache_control,
)

T0 = 1_750_000_000
MALFORMED_AGES = (
    "=-1", "=+1", "=1.5", "=abc", "=", "", "=1 2", "= 60", " =60", '="-1"', '="60', "=\u0661"
)


def decide(
    response: str | None = None,
    request: str | None = None,
    *,
    age: float = 0,
    shared: bool = False,
    headers: dict | None = None,
    request_headers: dict | None = None,
    **kwargs,
) -> CacheDecision:
    response_headers = dict(headers or {})
    if response is not None:
        response_headers["Cache-Control"] = response
    sent = dict(request_headers or {})
    if request is not None:
        sent["Cache-Control"] = request
    return decide_cache_action(
        sent,
        response_headers,
        shared=shared,
        request_time=T0,
        response_time=T0,
        now=T0 + age,
        **kwargs,
    )


def lifetime(headers: dict, *, shared: bool = False, status: int = 200) -> Freshness:
    return freshness_lifetime(headers, shared=shared, response_time=T0, status=status)


class TestParse(unittest.TestCase):
    def test_response_directives_are_case_insensitive(self) -> None:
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
        header = (
            "max-age=60, s-maxage=120, stale-while-revalidate=30, no-cache, no-store, "
            "private, public, immutable, must-revalidate, proxy-revalidate"
        )
        for text in (header, header.upper(), header.title()):
            with self.subTest(text=text):
                self.assertEqual(parse_cache_control(text), expected)

    def test_request_directives(self) -> None:
        self.assertEqual(
            parse_cache_control("Max-Age=0, MAX-STALE=5, Min-Fresh=7, Only-If-Cached, No-Cache"),
            CacheControl(max_age=0, max_stale=5, min_fresh=7, only_if_cached=True, no_cache=True),
        )
        self.assertEqual(parse_cache_control("max-stale").max_stale, MAX_DELTA_SECONDS)

    def test_empty_unknown_and_repeated_headers(self) -> None:
        for header in (None, "", " , ,", [], "community=\"UCI, no-store\", foo"):
            with self.subTest(header=header):
                self.assertEqual(parse_cache_control(header), CacheControl())
        self.assertEqual(
            parse_cache_control(["max-age=5", "public"]), CacheControl(max_age=5, public=True)
        )

    def test_quoted_arguments_and_duplicates(self) -> None:
        self.assertEqual(parse_cache_control('max-age="60"').max_age, 60)
        self.assertEqual(parse_cache_control("max-age=60, max-age=90").max_age, 60)
        self.assertEqual(
            parse_cache_control('private="a, no-store", no-cache="b"'),
            CacheControl(private=True, no_cache=True),
        )

    def test_large_ages_are_capped(self) -> None:
        self.assertEqual(parse_cache_control("max-age=" + "9" * 5000).max_age, MAX_DELTA_SECONDS)
        self.assertEqual(parse_cache_control("max-age=" + "0" * 5000 + "7").max_age, 7)

    def test_malformed_ages_are_rejected(self) -> None:
        for name in ("max-age", "s-maxage", "stale-while-revalidate", "min-fresh"):
            for argument in MALFORMED_AGES:
                with self.subTest(name=name, argument=argument):
                    self.assertEqual(
                        parse_cache_control(f"{name}{argument}, public"),
                        CacheControl(public=True, malformed=(name,)),
                    )
        self.assertEqual(
            parse_cache_control("max-stale=-1"), CacheControl(malformed=("max-stale",))
        )
        self.assertEqual(
            parse_cache_control("max-age=60, max-age=x"), CacheControl(malformed=("max-age",))
        )

    def test_malformed_members_do_not_hide_later_directives(self) -> None:
        for header in ('=5, no-store', 'max-age="60, no-store', '@@@, no-store', 'a"b, no-store'):
            with self.subTest(header=header):
                control = parse_cache_control(header)
                self.assertTrue(control.no_store)
                self.assertEqual(len(control.malformed), 1)


class TestFreshnessLifetime(unittest.TestCase):
    def test_s_maxage_overrides_max_age_only_in_shared_caches(self) -> None:
        headers = {"cache-control": "max-age=60, s-maxage=600"}
        self.assertEqual(lifetime(headers, shared=True), Freshness(600, "s-maxage"))
        self.assertEqual(lifetime(headers), Freshness(60, "max-age"))

    def test_expires(self) -> None:
        headers = {
            "Date": formatdate(T0, usegmt=True),
            "Expires": formatdate(T0 + 90, usegmt=True),
        }
        self.assertEqual(lifetime(headers), Freshness(90, "expires"))
        self.assertEqual(
            lifetime({**headers, "Cache-Control": "max-age=0"}), Freshness(0, "max-age")
        )
        self.assertEqual(lifetime({"Expires": headers["Expires"]}), Freshness(90, "expires"))
        for expires in ("0", "", "garbage", formatdate(T0 - 5, usegmt=True)):
            with self.subTest(expires=expires):
                self.assertEqual(
                    lifetime({**headers, "Expires": expires}), Freshness(0, "expires")
                )

    def test_heuristic(self) -> None:
        headers = {"Last-Modified": formatdate(T0 - 1000, usegmt=True)}
        self.assertEqual(lifetime(headers), Freshness(100, "heuristic"))
        self.assertEqual(lifetime(headers, status=302), Freshness(0, "none"))
        old = {"Last-Modified": formatdate(0, usegmt=True)}
        self.assertEqual(lifetime(old), Freshness(86400, "heuristic"))
        self.assertEqual(lifetime({}), Freshness(0, "none"))

    def test_malformed_applicable_age_gives_zero(self) -> None:
        headers = {"Cache-Control": "s-maxage=-1, max-age=60"}
        self.assertEqual(lifetime(headers, shared=True), Freshness(0, "invalid"))
        self.assertEqual(lifetime(headers), Freshness(60, "max-age"))


class TestCurrentAge(unittest.TestCase):
    def age(self, headers: dict, now: float = T0 + 10) -> float:
        return current_age(headers, request_time=T0 - 2, response_time=T0, now=now)

    def test_age_calculation(self) -> None:
        self.assertEqual(self.age({}), 12)
        self.assertEqual(self.age({"AGE": "30"}), 42)
        self.assertEqual(self.age({"Date": formatdate(T0 - 50, usegmt=True)}), 60)
        self.assertEqual(self.age({"Date": formatdate(T0 - 50, usegmt=True), "Age": "100"}), 112)
        self.assertEqual(self.age({"Age": "5, 900"}), 17)

    def test_invalid_fields_and_clock_skew(self) -> None:
        for headers in ({"Age": "-5"}, {"Age": "1.5"}, {"Age": ""}, {"Date": "nope"}):
            with self.subTest(headers=headers):
                self.assertEqual(self.age(headers), 12)
        self.assertEqual(self.age({"Date": formatdate(T0 + 500, usegmt=True)}, now=T0 - 9), 2)


class TestDecision(unittest.TestCase):
    def check(self, action: str, *args, **kwargs) -> CacheDecision:
        result = decide(*args, **kwargs)
        self.assertEqual(result.action, action, result)
        self.assertIn(result.action, ACTIONS)
        self.assertEqual(result, decide(*args, **kwargs))
        return result

    def test_fresh_until_lifetime_is_reached(self) -> None:
        self.assertEqual(
            self.check(STORE_FRESH, "max-age=60", age=59),
            CacheDecision(STORE_FRESH, "fresh", 60, 59),
        )
        self.check(REVALIDATE, "max-age=60", age=60)
        self.check(REVALIDATE)

    def test_s_maxage_override(self) -> None:
        longer = "max-age=10, s-maxage=100"
        self.check(STORE_FRESH, longer, age=50, shared=True)
        self.check(REVALIDATE, longer, age=50)
        shorter = "max-age=100, s-maxage=10"
        self.check(REVALIDATE, shorter, age=50, shared=True)
        self.check(STORE_FRESH, shorter, age=50)

    def test_no_store_takes_precedence(self) -> None:
        everything = (
            "public, max-age=60, s-maxage=60, immutable, no-cache, "
            "stale-while-revalidate=60, NO-STORE"
        )
        for shared in (True, False):
            for age in (0, 90):
                with self.subTest(shared=shared, age=age):
                    self.check(BYPASS, everything, age=age, shared=shared)
                    self.check(BYPASS, "max-age=60", "no-store, max-stale", age=age, shared=shared)
        self.check(BYPASS, "no-store, max-age=-1")

    def test_private_and_public(self) -> None:
        self.check(BYPASS, "private, max-age=60", shared=True)
        self.check(BYPASS, "private, public, max-age=60", shared=True)
        self.check(STORE_FRESH, "private, max-age=60")
        self.check(STORE_FRESH, "public, max-age=60", shared=True)

    def test_authorization_in_shared_cache(self) -> None:
        auth = {"Authorization": "Bearer x"}
        self.check(BYPASS, "max-age=60", request_headers=auth, shared=True)
        self.check(STORE_FRESH, "max-age=60", request_headers=auth)
        for extra in ("public", "must-revalidate", "s-maxage=60"):
            with self.subTest(extra=extra):
                self.check(
                    STORE_FRESH, f"max-age=60, {extra}", request_headers=auth, shared=True
                )

    def test_method_and_status(self) -> None:
        self.check(BYPASS, "max-age=60", method="POST")
        self.check(BYPASS, "max-age=60", status=206)
        self.check(BYPASS, status=302)
        self.check(STORE_FRESH, "max-age=60", status=302)
        self.check(BYPASS, "s-maxage=60", status=302)

    def test_no_cache(self) -> None:
        self.check(REVALIDATE, "no-cache, max-age=60, stale-while-revalidate=60")
        self.check(REVALIDATE, "max-age=60, immutable", "no-cache")

    def test_stale_while_revalidate(self) -> None:
        header = "max-age=60, stale-while-revalidate=30"
        for shared in (True, False):
            with self.subTest(shared=shared):
                fresh = self.check(STORE_FRESH, header, age=59, shared=shared)
                self.assertFalse(fresh.background_revalidate)
                for age in (60, 90):
                    stale = self.check(SERVE_STALE, header, age=age, shared=shared)
                    self.assertTrue(stale.background_revalidate)
                self.check(REVALIDATE, header, age=91, shared=shared)
        self.check(REVALIDATE, "max-age=60, stale-while-revalidate=0", age=60)

    def test_directives_that_prohibit_stale(self) -> None:
        base = "max-age=60, stale-while-revalidate=30"
        self.check(REVALIDATE, f"{base}, must-revalidate", "max-stale", age=70)
        for extra in ("proxy-revalidate", "s-maxage=60"):
            with self.subTest(extra=extra):
                self.check(REVALIDATE, f"{base}, {extra}", "max-stale", age=70, shared=True)
                self.check(SERVE_STALE, f"{base}, {extra}", age=70)

    def test_request_constraints(self) -> None:
        self.check(REVALIDATE, "max-age=60", "max-age=5", age=6)
        self.check(STORE_FRESH, "max-age=60", "max-age=5", age=5)
        self.check(REVALIDATE, "max-age=60", "min-fresh=20", age=41)
        self.check(STORE_FRESH, "max-age=60", "min-fresh=20", age=40)
        stale = self.check(SERVE_STALE, "max-age=60", "max-stale=10", age=70)
        self.assertFalse(stale.background_revalidate)
        self.check(REVALIDATE, "max-age=60", "max-stale=10", age=71)
        self.check(SERVE_STALE, "max-age=60", "max-stale", age=10**6)

    def test_immutable_skips_reload_validation_while_fresh(self) -> None:
        header = "max-age=60, immutable"
        self.check(STORE_FRESH, header, "max-age=0", age=30)
        self.check(REVALIDATE, header, "max-age=0", age=60)
        self.check(REVALIDATE, header, "max-age=0", age=30, shared=True)
        self.check(REVALIDATE, "max-age=60", "max-age=0", age=30)

    def test_malformed_headers_are_never_fresh(self) -> None:
        for argument in MALFORMED_AGES:
            with self.subTest(argument=argument):
                self.check(
                    REVALIDATE, f"max-age{argument}, stale-while-revalidate=60", "max-stale"
                )
                self.check(REVALIDATE, f"max-age=60, s-maxage{argument}", shared=True)
                self.check(REVALIDATE, "max-age=60", f"max-age{argument}")
                self.check(
                    REVALIDATE, f"max-age=60, stale-while-revalidate{argument}", age=60
                )
        self.check(REVALIDATE, "max-age=60", "max-stale=-1", age=61)


if __name__ == "__main__":
    unittest.main()
