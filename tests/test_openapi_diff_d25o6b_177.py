import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6b_177 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    DiffResult,
    compare_specs,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(properties, required=None, enum_schema=None):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def _ok(properties, required=None):
    return {
        "200": {
            "description": "ok",
            "content": {
                "application/json": {
                    "schema": {"type": "object", "properties": properties,
                               "required": required or []}
                }
            },
        }
    }


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": _ok({"id": {"type": "string"}, "name": {"type": "string"}}),
            },
            "post": {
                **_body(
                    {"name": {"type": "string"},
                     "role": {"type": "string", "enum": ["admin", "user", "guest"]}},
                    required=["name"],
                ),
                "responses": {"201": {"description": "created"}},
            },
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _summary(result: DiffResult):
    return [
        (c.severity, c.kind, c.path, c.method, c.subject) for c in result.changes
    ]


class TestNoChanges(unittest.TestCase):
    def test_identical_specs_have_no_changes(self) -> None:
        result = compare_specs(BASE, json.loads(json.dumps(BASE)))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_empty_documents(self) -> None:
        result = compare_specs({}, {"openapi": "3.0.3"})
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        result = compare_specs(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(result.changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        result = compare_specs(BASE, after)
        self.assertEqual(_summary(result), [(BREAKING, "path_removed", "/health", None, None)])
        self.assertTrue(result.has_breaking_changes)
        self.assertEqual(result.changes[0].message, "path /health was removed")

    def test_removed_operation_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result), [(BREAKING, "operation_removed", "/users", "post", None)]
        )
        self.assertTrue(result.has_breaking_changes)

    def test_removed_status_code_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["responses"]["201"]
        after["paths"]["/users"]["post"]["responses"]["400"] = {"description": "bad"}
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [
                (NON_BREAKING, "status_code_added", "/users", "post", "400"),
                (BREAKING, "status_code_removed", "/users", "post", "201"),
            ],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["200"]["content"][
            "application/json"]["schema"]["properties"]["name"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "response_field_removed", "/users", "get", "name")],
        )


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "header", "required": True}
        )
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "required_parameter_added", "/users", "get", "header:tenant")],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "parameter_became_required", "/users", "get", "query:limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", "query:q")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"] = []
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "parameter_removed", "/users", "get", "query:limit")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_path_level_parameter_is_inherited_by_operations(self) -> None:
        before = _spec({"/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {},
        }})
        after = _spec({"/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"parameters": [{"name": "fields", "in": "query", "required": True}]},
        }})
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "required_parameter_added", "/items/{id}", "get", "query:fields")],
        )

    def test_ref_parameter_is_resolved(self) -> None:
        before = _spec({"/a": {"get": {}}}, components={"parameters": {
            "Limit": {"name": "limit", "in": "query", "required": True}}})
        after = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
                      components=before["components"])
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "required_parameter_added", "/a", "get", "query:limit")],
        )


class TestRequestFields(unittest.TestCase):
    def test_new_required_request_field_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["required"] = ["name", "role"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "request_field_required", "/users", "post", "role")],
        )

    def test_additive_optional_request_field_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["nickname"] = {"type": "string"}
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "request_field_added", "/users", "post", "nickname")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_narrowed_enum_in_request_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["role"]["enum"] = ["admin", "user"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "enum_narrowed", "/users", "post", "role")],
        )

    def test_widened_enum_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["post"]["requestBody"]["content"]["application/json"][
            "schema"]["properties"]["role"]["enum"] = ["admin", "user", "guest", "owner"]
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [(NON_BREAKING, "enum_widened", "/users", "post", "role")],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_nested_object_required_field_is_breaking(self) -> None:
        before = _spec({"/orders": {"post": {
            **_body({"address": {"type": "object",
                                 "properties": {"zip": {"type": "string"}}}}),
        }}})
        after = copy.deepcopy(before)
        address = after["paths"]["/orders"]["post"]["requestBody"]["content"][
            "application/json"]["schema"]["properties"]["address"]
        address["properties"]["city"] = {"type": "string"}
        address["required"] = ["zip", "city"]
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [
                (BREAKING, "request_field_required", "/orders", "post", "address.city"),
                (BREAKING, "request_field_required", "/orders", "post", "address.zip"),
            ],
        )

    def test_nested_array_item_field_removed_from_response_is_breaking(self) -> None:
        def spec(item_props):
            return _spec({"/list": {"get": {"responses": {"200": {"content": {
                "application/json": {"schema": {
                    "type": "array",
                    "items": {"type": "object", "properties": item_props},
                }}}}}}}})
        before = spec({"id": {"type": "string"}, "tag": {"type": "string"}})
        after = spec({"id": {"type": "string"}})
        result = compare_specs(before, after)
        self.assertEqual(
            _summary(result),
            [(BREAKING, "response_field_removed", "/list", "get", "tag")],
        )


class TestResultShape(unittest.TestCase):
    def test_changes_are_sorted_by_path_then_method(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        del after["paths"]["/users"]["post"]
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "k", "in": "query", "required": True})
        result = compare_specs(BASE, after)
        self.assertEqual(
            _summary(result),
            [
                (BREAKING, "path_removed", "/health", None, None),
                (BREAKING, "required_parameter_added", "/users", "get", "query:k"),
                (BREAKING, "operation_removed", "/users", "post", None),
            ],
        )

    def test_breaking_and_non_breaking_views(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        result = compare_specs(BASE, after)
        self.assertEqual(len(result.breaking), 1)
        self.assertEqual(len(result.non_breaking), 1)
        self.assertEqual(result.breaking[0].kind, "path_removed")

    def test_to_dict_is_json_serialisable(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        data = compare_specs(BASE, after).to_dict()
        self.assertEqual(data["has_breaking_changes"], True)
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertEqual(data["changes"][0]["method"], None)
        json.dumps(data)

    def test_record_dataclass_fields(self) -> None:
        record = ChangeRecord(BREAKING, "path_removed", "/a", None, None, "m")
        self.assertEqual(record.severity, BREAKING)
        self.assertEqual(record.message, "m")


class TestErrors(unittest.TestCase):
    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_specs([], BASE)
        with self.assertRaises(TypeError):
            compare_specs(BASE, 42)

    def test_invalid_json_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_specs("{not json", BASE)

    def test_non_mapping_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_specs(_spec([]), BASE)

    def test_non_local_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/x"}]}}})
        with self.assertRaises(ValueError):
            compare_specs(_spec({"/a": {"get": {}}}), bad)

    def test_unresolved_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/nope"}]}}})
        with self.assertRaises(ValueError):
            compare_specs(_spec({"/a": {"get": {}}}), bad)

    def test_circular_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/a"}]}}},
                    components={"a": {"$ref": "#/components/a"}})
        with self.assertRaises(ValueError):
            compare_specs(_spec({"/a": {"get": {}}}), bad)


if __name__ == "__main__":
    unittest.main()
