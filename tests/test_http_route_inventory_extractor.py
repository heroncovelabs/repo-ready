import json
import textwrap
import unittest

from repo_ready.http_route_inventory_extractor import (
    ExtractionIssue,
    RouteEntry,
    RouteInventory,
    build_route_inventory,
    extract_routes_from_source,
    render_route_inventory_markdown,
)


def _extract(source: str, file: str = "app/main.py") -> RouteInventory:
    return extract_routes_from_source(textwrap.dedent(source), file)


def _summary(inventory: RouteInventory) -> list[tuple[str, str, str]]:
    return [(route.method, route.path, route.handler) for route in inventory.routes]


class DecoratorRouteTest(unittest.TestCase):
    def test_every_http_method_decorator(self) -> None:
        inventory = _extract(
            """
            from fastapi import FastAPI

            app = FastAPI()

            @app.get("/items")
            def list_items(): ...

            @app.post("/items")
            async def create_item(): ...

            @app.put("/items/{item_id}")
            def replace_item(item_id: int): ...

            @app.patch("/items/{item_id}")
            def update_item(item_id: int): ...

            @app.delete("/items/{item_id}")
            def delete_item(item_id: int): ...

            @app.head("/health")
            def head_health(): ...

            @app.options("/health")
            def options_health(): ...

            @app.trace("/health")
            def trace_health(): ...
            """
        )
        self.assertEqual(
            _summary(inventory),
            [
                ("GET", "/items", "list_items"),
                ("POST", "/items", "create_item"),
                ("PUT", "/items/{item_id}", "replace_item"),
                ("PATCH", "/items/{item_id}", "update_item"),
                ("DELETE", "/items/{item_id}", "delete_item"),
                ("HEAD", "/health", "head_health"),
                ("OPTIONS", "/health", "options_health"),
                ("TRACE", "/health", "trace_health"),
            ],
        )
        self.assertEqual(inventory.issues, ())

    def test_route_entry_fields(self) -> None:
        inventory = _extract(
            """
            @app.get("/ping")
            def ping(): ...
            """
        )
        self.assertEqual(
            inventory.routes,
            (RouteEntry("app/main.py", 2, "GET", "/ping", "/ping", "ping", "app"),),
        )

    def test_path_keyword_and_extra_arguments(self) -> None:
        inventory = _extract(
            """
            @app.get(path="/users", response_model=list, status_code=200)
            def users(): ...
            """
        )
        self.assertEqual(_summary(inventory), [("GET", "/users", "users")])

    def test_router_prefix_is_prepended(self) -> None:
        inventory = _extract(
            """
            from fastapi import APIRouter

            router = APIRouter(prefix="/v1/orders", tags=["orders"])

            @router.get("/")
            def list_orders(): ...

            @router.get("")
            def list_orders_bare(): ...

            @router.get("/{order_id}")
            def get_order(order_id: int): ...
            """
        )
        self.assertEqual(
            _summary(inventory),
            [
                ("GET", "/v1/orders/", "list_orders"),
                ("GET", "/v1/orders", "list_orders_bare"),
                ("GET", "/v1/orders/{order_id}", "get_order"),
            ],
        )
        self.assertEqual([route.route_path for route in inventory.routes], ["/", "", "/{order_id}"])

    def test_qualified_factory_and_annotated_assignment(self) -> None:
        inventory = _extract(
            """
            import fastapi

            router: fastapi.APIRouter = fastapi.APIRouter(prefix="/admin")

            @router.delete("/cache")
            def clear_cache(): ...
            """
        )
        self.assertEqual(_summary(inventory), [("DELETE", "/admin/cache", "clear_cache")])

    def test_unknown_receiver_has_no_prefix(self) -> None:
        inventory = _extract(
            """
            from .routers import router

            @router.get("/status")
            def status(): ...
            """
        )
        self.assertEqual(_summary(inventory), [("GET", "/status", "status")])

    def test_dotted_receiver(self) -> None:
        inventory = _extract(
            """
            @api.router.post("/jobs")
            def submit_job(): ...
            """
        )
        self.assertEqual(inventory.routes[0].receiver, "api.router")
        self.assertEqual(_summary(inventory), [("POST", "/jobs", "submit_job")])

    def test_api_route_methods(self) -> None:
        inventory = _extract(
            """
            @app.api_route("/multi", methods=["post", "GET", "GET"])
            def multi(): ...

            @app.api_route("/default")
            def default(): ...
            """
        )
        self.assertEqual(
            _summary(inventory),
            [
                ("GET", "/multi", "multi"),
                ("POST", "/multi", "multi"),
                ("GET", "/default", "default"),
            ],
        )

    def test_websocket_decorator(self) -> None:
        inventory = _extract(
            """
            @app.websocket("/ws")
            async def stream(websocket): ...
            """
        )
        self.assertEqual(_summary(inventory), [("WEBSOCKET", "/ws", "stream")])

    def test_stacked_decorators_and_unrelated_decorators(self) -> None:
        inventory = _extract(
            """
            import functools

            @functools.cache
            @app.get("/a")
            @app.get("/b")
            @require_login
            def shared(): ...
            """
        )
        self.assertEqual(
            _summary(inventory), [("GET", "/a", "shared"), ("GET", "/b", "shared")]
        )

    def test_class_and_nested_handlers_use_qualified_names(self) -> None:
        inventory = _extract(
            """
            class Controller:
                @router.get("/reports")
                def list_reports(self): ...

            def build():
                @router.get("/inner")
                def inner(): ...
            """
        )
        self.assertEqual(
            _summary(inventory),
            [("GET", "/reports", "Controller.list_reports"), ("GET", "/inner", "build.inner")],
        )

    def test_non_route_lookalikes_are_ignored(self) -> None:
        inventory = _extract(
            """
            @cache.get("session-key")
            def cached(): ...

            @app.GET("/upper")
            def upper(): ...

            @app.get
            def bare(): ...

            @factory().get("/call")
            def from_call(): ...

            value = settings.get("/not-a-decorator")
            """
        )
        self.assertEqual(inventory.routes, ())
        self.assertEqual(inventory.issues, ())


class AddApiRouteTest(unittest.TestCase):
    def test_add_api_route_positional_and_keyword(self) -> None:
        inventory = _extract(
            """
            from . import handlers

            router = APIRouter(prefix="/v2")
            router.add_api_route("/items", handlers.list_items, methods=["GET", "HEAD"])
            router.add_api_route(path="/items", endpoint=create_item, methods=("POST",))
            app.add_api_route("/plain", plain)
            """
        )
        self.assertEqual(
            _summary(inventory),
            [
                ("GET", "/v2/items", "handlers.list_items"),
                ("HEAD", "/v2/items", "handlers.list_items"),
                ("POST", "/v2/items", "create_item"),
                ("GET", "/plain", "plain"),
            ],
        )

    def test_add_api_websocket_route(self) -> None:
        inventory = _extract('app.add_api_websocket_route("/ws", stream)\n')
        self.assertEqual(_summary(inventory), [("WEBSOCKET", "/ws", "stream")])

    def test_non_name_endpoint_is_an_issue(self) -> None:
        inventory = _extract('app.add_api_route("/x", lambda: None)\n')
        self.assertEqual(inventory.routes, ())
        self.assertEqual(
            inventory.issues,
            (ExtractionIssue("app/main.py", 1, "route endpoint is not a plain or dotted name"),),
        )

    def test_missing_endpoint_is_an_issue(self) -> None:
        inventory = _extract('app.add_api_route("/x")\n')
        self.assertEqual(
            [issue.message for issue in inventory.issues],
            ["route endpoint is not a plain or dotted name"],
        )


class IssueTest(unittest.TestCase):
    def _messages(self, source: str) -> list[str]:
        inventory = _extract(source)
        self.assertEqual(inventory.routes, ())
        return [issue.message for issue in inventory.issues]

    def test_dynamic_path(self) -> None:
        self.assertEqual(
            self._messages(
                """
                @app.get(PREFIX + "/x")
                def x(): ...

                @app.get(f"/{name}")
                def y(): ...
                """
            ),
            ["route path is not a string literal", "route path is not a string literal"],
        )

    def test_missing_path(self) -> None:
        self.assertEqual(
            self._messages("@app.get()\ndef x(): ...\n"), ["route registration has no path"]
        )

    def test_dynamic_methods(self) -> None:
        self.assertEqual(
            self._messages('@app.api_route("/x", methods=METHODS)\ndef x(): ...\n'),
            ["route methods are not a literal list, tuple or set"],
        )

    def test_non_literal_method_element(self) -> None:
        self.assertEqual(
            self._messages('@app.api_route("/x", methods=[VERB])\ndef x(): ...\n'),
            ["route method is not a string literal"],
        )

    def test_unknown_method(self) -> None:
        self.assertEqual(
            self._messages('@app.api_route("/x", methods=["FETCH"])\ndef x(): ...\n'),
            ["unknown HTTP method 'FETCH'"],
        )

    def test_empty_methods(self) -> None:
        self.assertEqual(
            self._messages('@app.api_route("/x", methods=[])\ndef x(): ...\n'),
            ["route methods list is empty"],
        )

    def test_dynamic_prefix_is_reported_and_ignored(self) -> None:
        inventory = _extract(
            """
            router = APIRouter(prefix=BASE)

            @router.get("/x")
            def x(): ...
            """
        )
        self.assertEqual(_summary(inventory), [("GET", "/x", "x")])
        self.assertEqual(
            inventory.issues,
            (ExtractionIssue("app/main.py", 2, "router prefix is not a string literal"),),
        )

    def test_syntax_error(self) -> None:
        inventory = extract_routes_from_source("def broken(:\n", "bad.py")
        self.assertEqual(inventory.routes, ())
        self.assertEqual(len(inventory.issues), 1)
        self.assertEqual(inventory.issues[0].file, "bad.py")
        self.assertEqual(inventory.issues[0].line, 1)
        self.assertTrue(inventory.issues[0].message.startswith("syntax error: "))

    def test_null_byte_source(self) -> None:
        inventory = extract_routes_from_source("x = 1\0\n", "nul.py")
        self.assertEqual(inventory.routes, ())
        self.assertEqual(len(inventory.issues), 1)
        self.assertEqual(inventory.issues[0].file, "nul.py")

    def test_empty_source(self) -> None:
        self.assertEqual(extract_routes_from_source(""), RouteInventory((), ()))


class InputValidationTest(unittest.TestCase):
    def test_source_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            extract_routes_from_source(b"@app.get('/x')\ndef x(): ...\n")  # type: ignore[arg-type]

    def test_file_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            extract_routes_from_source("", 3)  # type: ignore[arg-type]

    def test_file_must_not_be_empty(self) -> None:
        with self.assertRaises(ValueError):
            extract_routes_from_source("", "")

    def test_files_must_be_mapping(self) -> None:
        with self.assertRaises(TypeError):
            build_route_inventory([("a.py", "")])  # type: ignore[arg-type]

    def test_paths_must_be_str(self) -> None:
        with self.assertRaises(TypeError):
            build_route_inventory({1: ""})  # type: ignore[dict-item]

    def test_content_must_be_str_or_bytes(self) -> None:
        with self.assertRaises(TypeError):
            build_route_inventory({"a.py": 42})  # type: ignore[dict-item]

    def test_render_requires_inventory(self) -> None:
        with self.assertRaises(TypeError):
            render_route_inventory_markdown({"routes": []})  # type: ignore[arg-type]


class BuildInventoryTest(unittest.TestCase):
    FILES = {
        "services/b.py": '@router.post("/b")\ndef make_b(): ...\n',
        "services/a.py": b'@router.get("/a")\ndef get_a(): ...\n',
        "README.md": '@app.get("/docs-only")',
        "services/broken.py": "def (:\n",
        "services/latin.py": b"\xff\xfe",
        "stubs/api.pyi": '@app.get("/stub")\ndef stub(): ...\n',
    }

    def test_combines_python_files_sorted(self) -> None:
        inventory = build_route_inventory(self.FILES)
        self.assertEqual(
            [(route.file, route.method, route.path, route.handler) for route in inventory.routes],
            [
                ("services/a.py", "GET", "/a", "get_a"),
                ("services/b.py", "POST", "/b", "make_b"),
                ("stubs/api.pyi", "GET", "/stub", "stub"),
            ],
        )
        self.assertEqual(
            [(issue.file, issue.message.split(":")[0]) for issue in inventory.issues],
            [
                ("services/broken.py", "syntax error"),
                ("services/latin.py", "content is not valid UTF-8"),
            ],
        )

    def test_deterministic_regardless_of_mapping_order(self) -> None:
        reversed_files = dict(reversed(list(self.FILES.items())))
        self.assertEqual(build_route_inventory(self.FILES), build_route_inventory(reversed_files))

    def test_empty_mapping(self) -> None:
        self.assertEqual(build_route_inventory({}), RouteInventory((), ()))


class OutputTest(unittest.TestCase):
    def _inventory(self) -> RouteInventory:
        return _extract(
            """
            @app.api_route("/a|b", methods=["DELETE", "GET"])
            def pipe(): ...

            @app.post("/z")
            def zed(): ...

            @app.get(dynamic)
            def dyn(): ...
            """
        )

    def test_to_dict_is_json_ready(self) -> None:
        data = self._inventory().to_dict()
        self.assertEqual(
            data["summary"],
            {"route_count": 3, "issue_count": 1, "methods": {"GET": 1, "POST": 1, "DELETE": 1}},
        )
        self.assertEqual(
            data["routes"][0],
            {
                "file": "app/main.py",
                "line": 2,
                "method": "GET",
                "path": "/a|b",
                "route_path": "/a|b",
                "handler": "pipe",
                "receiver": "app",
            },
        )
        self.assertEqual(json.loads(json.dumps(data, sort_keys=True)), data)

    def test_markdown_report(self) -> None:
        self.assertEqual(
            render_route_inventory_markdown(self._inventory()),
            "\n".join(
                [
                    "# HTTP route inventory",
                    "",
                    "| Method | Path | Handler | Location |",
                    "| --- | --- | --- | --- |",
                    "| GET | `/a\\|b` | `pipe` | app/main.py:2 |",
                    "| DELETE | `/a\\|b` | `pipe` | app/main.py:2 |",
                    "| POST | `/z` | `zed` | app/main.py:5 |",
                    "",
                    "## Issues",
                    "",
                    "- app/main.py:8: route path is not a string literal",
                    "",
                    "Prepared by The Ormas team.",
                    "",
                ]
            ),
        )

    def test_markdown_report_without_routes(self) -> None:
        self.assertEqual(
            render_route_inventory_markdown(RouteInventory((), ())),
            "# HTTP route inventory\n\nNo HTTP routes found.\n\nPrepared by The Ormas team.\n",
        )

    def test_repeated_runs_are_identical(self) -> None:
        first = render_route_inventory_markdown(self._inventory())
        second = render_route_inventory_markdown(self._inventory())
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
