import copy
import json
import unittest

from repo_ready.openapi_diff_d26o7c_102 import (
    CHANGE_KINDS,
    ChangeRecord,
    DiffReport,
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
                    "id": {"type": "string"}, "name": {"type": "string"},
                }})},
            },
            "post": {
                "requestBody": _body({
                    "type": "object",
                    "required": ["name"],
                    "properties": {
                        "name": {"type": "string"},
                        "role": {"type": "string", "enum": ["admin", "user", "guest"]},
                    },
                }),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _summary(report):
    return [(c.kind, c.path, c.method, c.subject, c.breaking) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report, DiffReport(changes=(), has_breaking_changes=False))

    def test_empty_documents(self) -> None:
        report = compare_openapi({}, {"openapi": "3.0.3"})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_json_text_inputs(self) -> None:
        report = compare_openapi(json.dumps(BASE), json.dumps(BASE).encode())
        self.assertFalse(report.has_breaking_changes)


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_endpoint_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        report = compare_openapi(BASE, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(_summary(report), [("endpoint_removed", "/health", None, None, True)])
        self.assertEqual(report.changes[0].message, "path /health was removed")

    def test_removed_method_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        report = compare_openapi(BASE, after)
        self.assertEqual(_summary(report), [("method_removed", "/users", "post", None, True)])
        self.assertTrue(report.has_breaking_changes)

    def test_removed_response_status_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["responses"]["201"]
        after["paths"]["/users"]["post"]["responses"]["400"] = {"description": "bad"}
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report), [("response_removed", "/users", "post", "201", True)]
        )

    def test_added_response_status_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["responses"]["503"] = {"description": "down"}
        report = compare_openapi(BASE, after)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_response_property_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["name"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("response_property_removed", "/users", "get", "name", True)],
        )
        self.assertEqual(
            report.changes[0].message, "response property name was removed"
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/health"]["get"]["parameters"] = [
            {"name": "X-Token", "in": "header", "required": True}
        ]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report), [("parameter_added", "/health", "get", "X-Token", True)]
        )
        self.assertTrue(report.has_breaking_changes)

    def test_new_optional_parameter_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "offset", "in": "query"}
        )
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report), [("parameter_added", "/users", "get", "offset", False)]
        )
        self.assertFalse(report.has_breaking_changes)

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("parameter_required", "/users", "get", "limit", True)],
        )

    def test_removed_parameter_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"] = []
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("parameter_removed", "/users", "get", "limit", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self) -> None:
        before = _spec({"/a/{id}": {"get": {}}})
        after = _spec({"/a/{id}": {"get": {"parameters": [{"name": "id", "in": "path"}]}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report), [("parameter_added", "/a/{id}", "get", "id", True)]
        )


class TestRequestSchema(unittest.TestCase):
    def test_additive_optional_field_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["nickname"] = {"type": "string"}
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("request_field_added", "/users", "post", "nickname", False)],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_field_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["email"] = {"type": "string"}
        schema["required"].append("email")
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("request_field_required", "/users", "post", "email", True)],
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["required"].append("role")
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("request_field_required", "/users", "post", "role", True)],
        )

    def test_removed_request_field_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        del schema["properties"]["role"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("request_field_removed", "/users", "post", "role", True)],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["role"]["enum"] = ["admin", "user"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [("enum_narrowed", "/users", "post", "role", True)],
        )
        self.assertEqual(report.changes[0].message, "role enum value \"guest\" was removed")

    def test_widened_enum_is_not_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        schema = after["paths"]["/users"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]
        schema["properties"]["role"]["enum"].append("owner")
        report = compare_openapi(BASE, after)
        self.assertEqual(report.changes, ())


class TestNestedSchemas(unittest.TestCase):
    def _with_address(self, address_props, required=()):
        return _spec({"/p": {"post": {"requestBody": _body({
            "type": "object",
            "properties": {"address": {
                "type": "object",
                "required": list(required),
                "properties": address_props,
            }},
        })}}})

    def test_nested_added_optional_field(self) -> None:
        before = self._with_address({"zip": {"type": "string"}})
        after = self._with_address({"zip": {"type": "string"},
                                    "geo": {"type": "string"}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [("request_field_added", "/p", "post", "address.geo", False)],
        )

    def test_nested_new_required_field_is_breaking(self) -> None:
        before = self._with_address({"zip": {"type": "string"}})
        after = self._with_address({"zip": {"type": "string"},
                                    "city": {"type": "string"}}, required=["city"])
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [("request_field_required", "/p", "post", "address.city", True)],
        )

    def test_nested_removed_field_is_breaking(self) -> None:
        before = self._with_address({"zip": {"type": "string"}, "geo": {"type": "string"}})
        after = self._with_address({"zip": {"type": "string"}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [("request_field_removed", "/p", "post", "address.geo", True)],
        )

    def test_array_items_are_compared(self) -> None:
        def spec(item_props):
            return _spec({"/p": {"post": {"requestBody": _body({
                "type": "object",
                "properties": {"tags": {"type": "array", "items": {
                    "type": "object", "properties": item_props,
                }}},
            })}}})
        before = spec({"k": {"type": "string"}, "v": {"type": "string"}})
        after = spec({"k": {"type": "string"}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [("request_field_removed", "/p", "post", "tags[].v", True)],
        )

    def test_ref_schemas_are_resolved(self) -> None:
        components = {"schemas": {"Pet": {"type": "object", "properties": {
            "age": {"type": "integer"}}}}}
        before = _spec({"/p": {"put": {"requestBody": _body({"$ref": "#/components/schemas/Pet"})}}},
                       components=components)
        after_components = copy.deepcopy(components)
        after_components["schemas"]["Pet"]["required"] = ["age"]
        after = _spec({"/p": {"put": {"requestBody": _body({"$ref": "#/components/schemas/Pet"})}}},
                      components=after_components)
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [("request_field_required", "/p", "put", "age", True)],
        )


class TestOrderingAndValidation(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self) -> None:
        before = _spec({
            "/b": {"post": {}, "get": {}},
            "/a": {"get": {}, "delete": {}},
            "/c": {"get": {}},
        })
        after = _spec({"/a": {"get": {"parameters": [
            {"name": "z", "in": "query", "required": True},
            {"name": "a", "in": "query", "required": True},
        ]}}, "/b": {"get": {}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            [(c.kind, c.path, c.method, c.subject) for c in report.changes],
            [
                ("parameter_added", "/a", "get", "a"),
                ("parameter_added", "/a", "get", "z"),
                ("method_removed", "/a", "delete", None),
                ("method_removed", "/b", "post", None),
                ("endpoint_removed", "/c", None, None),
            ],
        )
        self.assertTrue(report.has_breaking_changes)

    def test_breaking_helper_and_to_dict(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        report = compare_openapi(BASE, after)
        self.assertEqual(len(report.breaking()), 1)
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)
        self.assertEqual(
            report.to_dict()["changes"][0]["kind"], "endpoint_removed"
        )

    def test_change_kinds_are_exposed(self) -> None:
        self.assertIn("request_field_required", CHANGE_KINDS)
        self.assertIn("enum_narrowed", CHANGE_KINDS)
        self.assertEqual(
            ChangeRecord("endpoint_removed", "/a", None, None, True, "m").to_dict(),
            {"kind": "endpoint_removed", "path": "/a", "method": None,
             "subject": None, "breaking": True, "message": "m"},
        )

    def test_inputs_are_not_mutated(self) -> None:
        before = copy.deepcopy(BASE)
        compare_openapi(before, _spec({}))
        self.assertEqual(before, BASE)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{bad json", {})
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, None)
        for bad in (
            {"paths": []},
            {"paths": {"/a": "nope"}},
            {"paths": {"/a": {"get": []}}},
            {"paths": {"/a": {"get": {"parameters": {}}}}},
            {"paths": {"/a": {"get": {"parameters": [{"name": "x"}]}}}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                compare_openapi({"paths": {"/a": {"get": {}}}}, bad)

    def test_non_local_body_ref_raises(self) -> None:
        base = _spec({"/a": {"post": {"requestBody": _body({"type": "object"})}}})
        candidate = _spec({"/a": {"post": {"requestBody": _body({"$ref": "other.json#/X"})}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, candidate)


if __name__ == "__main__":
    unittest.main()
