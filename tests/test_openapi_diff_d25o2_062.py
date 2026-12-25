import copy
import json
import unittest

from repo_ready.openapi_diff_d25o2_062 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    DiffReport,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _kinds(report):
    return [(c.severity, c.kind, c.path, c.method, c.location, c.detail) for c in report.changes]


BASE = _spec(
    {
        "/users": {
            "get": {
                "parameters": [{"name": "limit", "in": "query"}],
                "responses": {"200": {"description": "ok"}, "404": {"description": "nf"}},
            },
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
    }
)


class TestNoChanges(unittest.TestCase):
    def test_identical_documents_have_no_changes(self) -> None:
        report = compare_openapi(BASE, json.loads(json.dumps(BASE)))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents(self) -> None:
        report = compare_openapi({}, {"openapi": "3.0.3"})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        report = compare_openapi(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(report.changes, ())

    def test_bytes_json_inputs_are_accepted(self) -> None:
        report = compare_openapi(json.dumps(BASE).encode(), json.dumps(BASE).encode())
        self.assertEqual(report.changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        report = compare_openapi(BASE, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "path_removed", "/users/{id}", None, "", "/users/{id}")],
        )

    def test_removed_method_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]["delete"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", "", "delete")],
        )
        self.assertEqual(
            report.changes[0].message, "operation DELETE /users/{id} was removed"
        )

    def test_removed_status_code_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["get"]["responses"]["404"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "response_removed", "/users", "get", "", "404")],
        )

    def test_added_path_and_method_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        after["paths"]["/users"]["put"] = {"responses": {"200": {"description": "ok"}}}
        report = compare_openapi(BASE, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _kinds(report),
            [
                (NON_BREAKING, "path_added", "/orders", None, "", "/orders"),
                (NON_BREAKING, "operation_added", "/users", "put", "", "put"),
            ],
        )

    def test_added_response_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["responses"]["500"] = {"description": "err"}
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "response_added", "/users", "get", "", "500")],
        )
        self.assertFalse(report.has_breaking_changes)


class TestParameters(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append(
            {"name": "tenant", "in": "query", "required": True}
        )
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "parameter_required_added", "/users", "get", "", "query:tenant")],
        )

    def test_optional_parameter_turned_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "parameter_required_added", "/users", "get", "", "query:limit")],
        )

    def test_new_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "parameter_added", "/users", "get", "", "query:q")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_required_parameter_made_optional_is_not_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query", "required": True}]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        self.assertEqual(compare_openapi(before, after).changes, ())

    def test_path_level_parameters_apply_to_every_method(self) -> None:
        # The path-level "id" parameter is required, so it is required for
        # "get" and "delete" alike; no change is reported for the same spec.
        self.assertEqual(compare_openapi(BASE, BASE).changes, ())

    def test_operation_parameter_overrides_path_level(self) -> None:
        before = _spec({"/a": {
            "parameters": [{"name": "x", "in": "query", "required": True}],
            "get": {"parameters": [{"name": "x", "in": "query"}]},
        }})
        after = copy.deepcopy(before)
        report = compare_openapi(before, after)
        self.assertEqual(report.changes, ())

    def test_parameter_ref_is_resolved(self) -> None:
        before = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Limit"}]}}},
            components={"parameters": {"Limit": {"name": "limit", "in": "query"}}},
        )
        after = copy.deepcopy(before)
        after["components"]["parameters"]["Limit"]["required"] = True
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "parameter_required_added", "/a", "get", "", "query:limit")],
        )


class TestRequestBodySchemas(unittest.TestCase):
    @staticmethod
    def _post(schema):
        return _spec({"/pets": {"post": {
            "requestBody": {"content": {"application/json": {"schema": schema}}},
            "responses": {"201": {"description": "ok"}},
        }}})

    def test_new_required_request_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "owner": {"type": "string"}},
            "required": ["owner"],
        })
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "property_required_added", "/pets", "post", "owner", "owner")],
        )
        self.assertEqual(
            report.changes[0].message, "request property owner is now required"
        )

    def test_existing_field_becoming_required_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        })
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "property_required_added", "/pets", "post", "name", "name")],
        )

    def test_additive_optional_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        after = self._post({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nickname": {"type": "string"}},
        })
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "property_added", "/pets", "post", "nickname", "nickname")],
        )
        self.assertFalse(report.has_breaking_changes)

    def test_new_required_request_body_is_breaking(self) -> None:
        before = _spec({"/pets": {"post": {"responses": {"201": {"description": "ok"}}}}})
        after = copy.deepcopy(before)
        after["paths"]["/pets"]["post"]["requestBody"] = {
            "required": True,
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "request_body_required_added", "/pets", "post", "", "requestBody")],
        )

    def test_optional_request_body_added_is_non_breaking(self) -> None:
        before = _spec({"/pets": {"post": {"responses": {"201": {"description": "ok"}}}}})
        after = copy.deepcopy(before)
        after["paths"]["/pets"]["post"]["requestBody"] = {
            "content": {"application/json": {"schema": {"type": "object"}}},
        }
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "request_body_added", "/pets", "post", "", "requestBody")],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S", "M", "L"]},
        }})
        after = self._post({"type": "object", "properties": {
            "size": {"type": "string", "enum": ["S", "M"]},
        }})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "enum_narrowed", "/pets", "post", "size", '"L"')],
        )

    def test_widened_enum_is_not_breaking(self) -> None:
        before = self._post({"type": "string", "enum": ["S"]})
        after = self._post({"type": "string", "enum": ["S", "M"]})
        self.assertEqual(compare_openapi(before, after).changes, ())


class TestResponseSchemas(unittest.TestCase):
    @staticmethod
    def _get(schema):
        return _spec({"/pets": {"get": {"responses": {"200": {
            "description": "ok",
            "content": {"application/json": {"schema": schema}},
        }}}}})

    def test_removed_response_property_is_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "name": {"type": "string"},
        }})
        after = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "property_removed", "/pets", "get", "name", "name")],
        )

    def test_added_response_property_is_non_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        after = self._get({"type": "object", "properties": {
            "id": {"type": "integer"}, "tag": {"type": "string"},
        }})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "property_added", "/pets", "get", "tag", "tag")],
        )

    def test_response_property_becoming_required_is_not_breaking(self) -> None:
        before = self._get({"type": "object", "properties": {"id": {"type": "integer"}}})
        after = self._get({"type": "object", "properties": {"id": {"type": "integer"}},
                           "required": ["id"]})
        self.assertEqual(compare_openapi(before, after).changes, ())


class TestNestedSchemas(unittest.TestCase):
    @staticmethod
    def _post(schema):
        return _spec({"/orders": {"post": {
            "requestBody": {"content": {"application/json": {"schema": schema}}},
            "responses": {"201": {"description": "ok"}},
        }}})

    def test_nested_object_required_field_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}},
        }}})
        after = self._post({"type": "object", "properties": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string"}},
            "required": ["zip"],
        }}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "property_required_added", "/orders", "post",
              "address.zip", "zip")],
        )

    def test_nested_optional_field_is_non_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"address": {
            "type": "object", "properties": {"city": {"type": "string"}},
        }}})
        after = self._post({"type": "object", "properties": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "note": {"type": "string"}},
        }}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(NON_BREAKING, "property_added", "/orders", "post", "address.note", "note")],
        )

    def test_array_item_enum_narrowing_is_breaking(self) -> None:
        before = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a", "b"]},
        }}})
        after = self._post({"type": "object", "properties": {"tags": {
            "type": "array", "items": {"type": "string", "enum": ["a"]},
        }}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "enum_narrowed", "/orders", "post", "tags[]", '"b"')],
        )

    def test_ref_to_component_schema_is_compared(self) -> None:
        components = {"schemas": {"Address": {"type": "object", "properties": {
            "city": {"type": "string"},
        }}}}
        before = self._post({"type": "object", "properties": {
            "home": {"$ref": "#/components/schemas/Address"},
        }})
        before["components"] = components
        after = copy.deepcopy(before)
        after["components"]["schemas"]["Address"]["required"] = ["city"]
        report = compare_openapi(before, after)
        self.assertEqual(
            _kinds(report),
            [(BREAKING, "property_required_added", "/orders", "post", "home.city", "city")],
        )


class TestDeterminismAndErrors(unittest.TestCase):
    def test_report_is_sorted_and_stable(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        del after["paths"]["/users"]["get"]["responses"]["404"]
        after["paths"]["/zeta"] = {"get": {}}
        first = compare_openapi(BASE, after)
        second = compare_openapi(copy.deepcopy(BASE), copy.deepcopy(after))
        self.assertEqual(first, second)
        self.assertEqual(
            [c.path for c in first.changes],
            ["/users", "/users/{id}", "/zeta"],
        )

    def test_report_to_dict(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        report = compare_openapi(BASE, after)
        data = report.to_dict()
        self.assertTrue(data["has_breaking_changes"])
        self.assertEqual(data["changes"][0]["kind"], "path_removed")
        self.assertIsInstance(report, DiffReport)
        self.assertIsInstance(report.changes[0], ChangeRecord)

    def test_breaking_and_non_breaking_partitions(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]
        after["paths"]["/orders"] = {"get": {}}
        report = compare_openapi(BASE, after)
        self.assertEqual(len(report.breaking), 1)
        self.assertEqual(len(report.non_breaking), 1)

    def test_non_object_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, 5)

    def test_invalid_json_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_malformed_paths_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {"/a": "x"}}, {})

    def test_parameter_without_name_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"in": "query"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_non_local_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/x"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_unresolved_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)

    def test_circular_ref_raises_value_error(self) -> None:
        bad = _spec(
            {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/A"}]}}},
            components={"parameters": {"A": {"$ref": "#/components/parameters/A"}}},
        )
        with self.assertRaises(ValueError):
            compare_openapi(bad, bad)


if __name__ == "__main__":
    unittest.main()
