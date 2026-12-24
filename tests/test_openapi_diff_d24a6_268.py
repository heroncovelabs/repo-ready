import copy
import unittest

from repo_ready.openapi_diff_d24a6_268 import (
    BREAKING_KINDS,
    OpenApiChange,
    OpenApiDiffResult,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(schema):
    return {"content": {"application/json": {"schema": schema}}}


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": _body({"type": "object", "properties": {
                    "id": {"type": "string"},
                    "email": {"type": "string"},
                }})},
            },
            "post": {
                "requestBody": _body({"type": "object", "properties": {
                    "name": {"type": "string"},
                }}),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _kinds(result):
    return [(c.kind, c.path, c.method, c.subject) for c in result.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        result = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents(self) -> None:
        result = compare_openapi({}, {})
        self.assertEqual(result, OpenApiDiffResult(changes=(), has_breaking_changes=False))

    def test_breaking_kinds_are_the_six_gate_kinds(self) -> None:
        self.assertEqual(
            BREAKING_KINDS,
            frozenset({
                "endpoint_removed",
                "param_required_added",
                "request_field_required_added",
                "enum_narrowed",
                "response_property_removed",
                "response_status_removed",
            }),
        )


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        result = compare_openapi(BASE, after)
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(_kinds(result), [
            ("endpoint_removed", "/users", "post", None),
        ])
        first = result.changes[0]
        self.assertEqual(first.message, "endpoint POST /users was removed")
        self.assertTrue(first.breaking)
        self.assertIsNone(first.subject)

    def test_removed_path_removes_all_its_endpoints(self) -> None:
        result = compare_openapi(BASE, _spec({}))
        self.assertEqual(_kinds(result), [
            ("endpoint_removed", "/health", "get", None),
            ("endpoint_removed", "/users", "get", None),
            ("endpoint_removed", "/users", "post", None),
        ])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]["get"]["responses"]["200"]
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("response_status_removed", "/health", "get", "200"),
        ])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message,
                         "GET /health: response status 200 was removed")


class TestAdditiveChangesAreNotBreaking(unittest.TestCase):
    def test_added_endpoint_and_optional_parameter(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {}}
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("endpoint_added", "/orders", "get", None),
            ("param_added", "/users", "get", "query:q"),
        ])
        self.assertFalse(result.has_breaking_changes)
        self.assertEqual(result.breaking(), ())

    def test_added_optional_request_field_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["nickname"] = {"type": "string"}
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("request_field_added", "/users", "post", "nickname"),
        ])
        self.assertFalse(result.has_breaking_changes)

    def test_added_response_property_and_status_are_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["name"] = {"type": "string"}
        after["paths"]["/users"]["get"]["responses"]["404"] = {"description": "none"}
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("response_status_added", "/users", "get", "404"),
            ("response_property_added", "/users", "get", "name"),
        ])
        self.assertFalse(result.has_breaking_changes)


class TestRequiredParameters(unittest.TestCase):
    def test_new_required_header_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Token", "in": "header", "required": True}
        ]
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("param_required_added", "/health", "get", "header:X-Token"),
        ])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message,
                         "GET /health now requires header parameter 'X-Token'")

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("param_required_added", "/users", "get", "query:limit"),
        ])
        self.assertTrue(result.has_breaking_changes)

    def test_parameter_becoming_optional_is_not_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query", "required": True},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        result = compare_openapi(before, after)
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_required_parameter_applies_to_each_operation(self) -> None:
        before = _spec({"/a": {"get": {}, "put": {}}})
        after = _spec({"/a": {
            "parameters": [{"name": "tenant", "in": "query", "required": True}],
            "get": {},
            "put": {},
        }})
        self.assertEqual(_kinds(compare_openapi(before, after)), [
            ("param_required_added", "/a", "get", "query:tenant"),
            ("param_required_added", "/a", "put", "query:tenant"),
        ])

    def test_operation_parameter_overrides_path_level(self) -> None:
        before = _spec({"/a": {"get": {}}})
        after = _spec({"/a": {
            "parameters": [{"name": "t", "in": "query", "required": True}],
            "get": {"parameters": [{"name": "t", "in": "query", "required": False}]},
        }})
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("param_added", "/a", "get", "query:t"),
        ])
        self.assertFalse(result.has_breaking_changes)

    def test_path_parameters_are_always_required(self) -> None:
        before = _spec({"/a/{id}": {"get": {}}})
        after = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        self.assertEqual(_kinds(compare_openapi(before, after)), [
            ("param_required_added", "/a/{id}", "get", "path:id"),
        ])

    def test_ref_parameter_is_resolved(self) -> None:
        components = {"parameters": {"Page": {"name": "page", "in": "query", "required": True}}}
        before = _spec({"/a": {"get": {}}}, components=components)
        after = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Page"}]}}},
            components=components,
        )
        self.assertEqual(_kinds(compare_openapi(before, after)), [
            ("param_required_added", "/a", "get", "query:page"),
        ])

    def test_unresolvable_or_external_ref_raises(self) -> None:
        before = _spec({"/a": {"get": {}}})
        for ref in ("#/components/parameters/Missing", "other.json#/Page"):
            after = _spec({"/a": {"get": {"parameters": [{"$ref": ref}]}}})
            with self.subTest(ref=ref), self.assertRaises(ValueError):
                compare_openapi(before, after)


def _post_spec(schema):
    return _spec({"/users": {"post": {"requestBody": _body(schema)}}})


class TestRequestFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        before = _post_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        after = _post_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"],
        })
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("request_field_required_added", "/users", "post", "email"),
        ])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message,
                         "POST /users: new request field email is required")

    def test_existing_optional_field_becoming_required_is_breaking(self) -> None:
        before = _post_spec({"type": "object", "properties": {"name": {"type": "string"}}})
        after = _post_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        self.assertEqual(_kinds(compare_openapi(before, after)), [
            ("request_field_required_added", "/users", "post", "name"),
        ])

    def test_new_optional_field_with_required_list_elsewhere_is_not_breaking(self) -> None:
        before = _post_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        after = _post_spec({
            "type": "object",
            "properties": {"name": {"type": "string"}, "tag": {"type": "string"}},
            "required": ["name"],
        })
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("request_field_added", "/users", "post", "tag"),
        ])
        self.assertFalse(result.has_breaking_changes)


class TestEnumsAndResponses(unittest.TestCase):
    def test_narrowed_enum_is_breaking(self) -> None:
        before = _post_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green", "blue"]},
        }})
        after = _post_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "green"]},
        }})
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [("enum_narrowed", "/users", "post", "color")])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message,
                         "POST /users: enum of color lost values ['blue']")

    def test_widened_enum_is_not_breaking(self) -> None:
        before = _post_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red"]},
        }})
        after = _post_spec({"type": "object", "properties": {
            "color": {"type": "string", "enum": ["red", "blue"]},
        }})
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [("enum_widened", "/users", "post", "color")])
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["email"]
        result = compare_openapi(BASE, after)
        self.assertEqual(_kinds(result), [
            ("response_property_removed", "/users", "get", "email"),
        ])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message,
                         "GET /users: response property email was removed")


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_required_is_breaking(self) -> None:
        before = _post_spec({"type": "object", "properties": {
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
        }})
        after = _post_spec({"type": "object", "properties": {
            "address": {"type": "object",
                        "properties": {"zip": {"type": "string"}, "city": {"type": "string"}},
                        "required": ["city"]},
        }})
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("request_field_required_added", "/users", "post", "address.city"),
        ])

    def test_nested_response_property_removed_uses_dotted_name(self) -> None:
        before = _spec({"/a": {"get": {"responses": {"200": _body({
            "type": "object", "properties": {"owner": {
                "type": "object", "properties": {"id": {"type": "string"}},
            }},
        })}}}})
        after = copy.deepcopy(before)
        del after["paths"]["/a"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["owner"]["properties"]["id"]
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("response_property_removed", "/a", "get", "owner.id"),
        ])

    def test_array_items_use_brackets_in_field_name(self) -> None:
        before = _spec({"/a": {"get": {"responses": {"200": _body({
            "type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "tag": {"type": "string"},
            }},
        })}}}})
        after = copy.deepcopy(before)
        del after["paths"]["/a"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["items"]["properties"]["tag"]
        result = compare_openapi(before, after)
        self.assertEqual(_kinds(result), [
            ("response_property_removed", "/a", "get", "[].tag"),
        ])


class TestOrderingAndValidation(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self) -> None:
        before = _spec({
            "/b": {"post": {}, "get": {}},
            "/a": {"get": {}, "delete": {}},
        })
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "z", "in": "query", "required": True},
            {"name": "a", "in": "query", "required": True},
        ]}}})
        expected = [
            ("param_required_added", "/a", "get", "query:a"),
            ("param_required_added", "/a", "get", "query:z"),
            ("endpoint_removed", "/a", "delete", None),
            ("endpoint_removed", "/b", "get", None),
            ("endpoint_removed", "/b", "post", None),
        ]
        self.assertEqual(_kinds(compare_openapi(before, after)), expected)
        reordered = _spec(dict(reversed(list(before["paths"].items()))))
        self.assertEqual(_kinds(compare_openapi(reordered, after)), expected)

    def test_result_to_dict(self) -> None:
        change = OpenApiChange("endpoint_removed", "/a", "get", None, True, "m")
        self.assertEqual(change.to_dict(), {
            "kind": "endpoint_removed", "path": "/a", "method": "get",
            "subject": None, "breaking": True, "message": "m",
        })
        result = OpenApiDiffResult(changes=(change,), has_breaking_changes=True)
        self.assertEqual(result.to_dict()["has_breaking_changes"], True)
        self.assertEqual(result.to_dict()["changes"][0]["kind"], "endpoint_removed")

    def test_does_not_mutate_inputs(self) -> None:
        before = copy.deepcopy(BASE)
        compare_openapi(before, _spec({}))
        self.assertEqual(before, BASE)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, None)
        for bad in (
            {"paths": []},
            {"paths": {"/a": "nope"}},
            {"paths": {"/a": {"get": []}}},
            {"paths": {"/a": {"get": {"parameters": {}}}}},
            {"paths": {"/a": {"get": {"parameters": ["x"]}}}},
            {"paths": {"/a": {"get": {"parameters": [{"name": "x"}]}}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_openapi({"paths": {"/a": {"get": {}}}}, bad)


if __name__ == "__main__":
    unittest.main()
