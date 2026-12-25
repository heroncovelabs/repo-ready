import copy
import json
import unittest

from repo_ready.openapi_diff_d25o6a_062 import (
    BREAKING,
    NON_BREAKING,
    compare_openapi,
)


def _spec(paths, **extra):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths, **extra}


def _body(properties, required=None, **schema_extra):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    schema.update(schema_extra)
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def _response(properties, required=None):
    schema = {"type": "object", "properties": properties}
    if required is not None:
        schema["required"] = required
    return {"200": {"description": "ok", "content": {"application/json": {"schema": schema}}}}


BASE = _spec(
    {
        "/users": {
            "get": {"parameters": [{"name": "limit", "in": "query"}], "responses": {"200": {"description": "ok"}}},
            "post": {"responses": {"201": {"description": "created"}}},
        },
        "/users/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True}],
            "get": {"responses": {"200": {"description": "ok"}}},
            "delete": {"responses": {"204": {"description": "gone"}}},
        },
        "/health": {"get": {"responses": {"200": {"description": "ok"}}}},
    }
)


def _summary(report):
    return [(c.severity, c.kind, c.path, c.method, c.status, c.parameter, c.field) for c in report.changes]


class TestNoChanges(unittest.TestCase):
    def test_identical_documents(self) -> None:
        report = compare_openapi(BASE, copy.deepcopy(BASE))
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_empty_documents(self) -> None:
        report = compare_openapi({}, {})
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_json_text_inputs_are_accepted(self) -> None:
        report = compare_openapi(json.dumps(BASE), json.dumps(BASE))
        self.assertEqual(report.changes, ())


class TestBreakingRemovals(unittest.TestCase):
    def test_removed_path_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        report = compare_openapi(BASE, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "path_removed", "/health", None, None, None, None)],
        )

    def test_removed_method_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users/{id}"]["delete"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "operation_removed", "/users/{id}", "delete", None, None, None)],
        )

    def test_removed_response_status_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/users"]["post"]["responses"]["201"]
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "response_removed", "/users", "post", "201", None, None)],
        )

    def test_removed_response_property_is_breaking(self) -> None:
        before = _spec({"/a": {"get": {"responses": _response({"id": {"type": "string"}, "name": {"type": "string"}})}}})
        after = _spec({"/a": {"get": {"responses": _response({"id": {"type": "string"}})}}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "field_removed", "/a", "get", "200", None, "name")],
        )


class TestAdditiveChanges(unittest.TestCase):
    def test_added_path_method_and_response_are_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/orders"] = {"get": {"responses": {"200": {"description": "ok"}}}}
        after["paths"]["/health"]["head"] = {"responses": {"200": {"description": "ok"}}}
        after["paths"]["/users"]["post"]["responses"]["400"] = {"description": "bad"}
        report = compare_openapi(BASE, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [
                (NON_BREAKING, "operation_added", "/health", "head", None, None, None),
                (NON_BREAKING, "operation_added", "/orders", "get", None, None, None),
                (NON_BREAKING, "response_added", "/users", "post", "400", None, None),
            ],
        )

    def test_added_optional_parameter_is_non_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = compare_openapi(BASE, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [(NON_BREAKING, "optional_parameter_added", "/users", "get", None, "query:q", None)],
        )

    def test_optional_request_field_added_is_non_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}}, ["name"])}})
        after = _spec({"/a": {"post": _body({"name": {"type": "string"}, "note": {"type": "string"}}, ["name"])}})
        report = compare_openapi(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [(NON_BREAKING, "optional_field_added", "/a", "post", None, None, "note")],
        )

    def test_parameter_becoming_optional_or_removed_is_non_breaking(self) -> None:
        before = _spec({"/a": {"get": {"parameters": [
            {"name": "x", "in": "query", "required": True},
            {"name": "y", "in": "header", "required": True},
        ]}}})
        after = _spec({"/a": {"get": {"parameters": [{"name": "x", "in": "query"}]}}})
        report = compare_openapi(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [
                (NON_BREAKING, "parameter_removed", "/a", "get", None, "header:y", None),
                (NON_BREAKING, "parameter_became_optional", "/a", "get", None, "query:x", None),
            ],
        )

    def test_widened_enum_is_non_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"color": {"type": "string", "enum": ["red"]}})}})
        after = _spec({"/a": {"post": _body({"color": {"type": "string", "enum": ["red", "blue"]}})}})
        report = compare_openapi(before, after)
        self.assertFalse(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [(NON_BREAKING, "enum_widened", "/a", "post", None, None, "color")],
        )


class TestNewlyRequired(unittest.TestCase):
    def test_new_required_query_parameter_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"].append({"name": "token", "in": "query", "required": True})
        report = compare_openapi(BASE, after)
        self.assertTrue(report.has_breaking_changes)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "required_parameter_added", "/users", "get", None, "query:token", None)],
        )

    def test_optional_parameter_becoming_required_is_breaking(self) -> None:
        after = copy.deepcopy(BASE)
        after["paths"]["/users"]["get"]["parameters"][0]["required"] = True
        report = compare_openapi(BASE, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "parameter_became_required", "/users", "get", None, "query:limit", None)],
        )

    def test_required_request_field_added_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}}, ["name"])}})
        after = _spec({"/a": {"post": _body({"name": {"type": "string"}, "sku": {"type": "string"}}, ["name", "sku"])}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "required_field_added", "/a", "post", None, None, "sku")],
        )

    def test_existing_optional_field_becoming_required_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"name": {"type": "string"}}, [])}})
        after = _spec({"/a": {"post": _body({"name": {"type": "string"}}, ["name"])}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "field_became_required", "/a", "post", None, None, "name")],
        )

    def test_narrowed_enum_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({"color": {"type": "string", "enum": ["red", "blue"]}})}})
        after = _spec({"/a": {"post": _body({"color": {"type": "string", "enum": ["red"]}})}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "enum_narrowed", "/a", "post", None, None, "color")],
        )


class TestNestedSchemas(unittest.TestCase):
    def test_nested_object_field_removed_and_added(self) -> None:
        before = _spec({"/a": {"post": _body({
            "address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"},
            }},
        })}})
        after = _spec({"/a": {"post": _body({
            "address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "country": {"type": "string"},
            }},
        })}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [
                (BREAKING, "field_removed", "/a", "post", None, None, "address.city"),
                (NON_BREAKING, "optional_field_added", "/a", "post", None, None, "address.country"),
            ],
        )

    def test_nested_required_field_added_is_breaking(self) -> None:
        before = _spec({"/a": {"post": _body({
            "address": {"type": "object", "properties": {"zip": {"type": "string"}}},
        })}})
        after = _spec({"/a": {"post": _body({
            "address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "line": {"type": "string"},
            }, "required": ["line"]},
        })}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "required_field_added", "/a", "post", None, None, "address.line")],
        )

    def test_array_item_schema_diff_uses_brackets(self) -> None:
        before = _spec({"/a": {"post": _body({
            "tags": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "label": {"type": "string"},
            }}},
        })}})
        after = _spec({"/a": {"post": _body({
            "tags": {"type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"},
            }}},
        })}})
        report = compare_openapi(before, after)
        self.assertEqual(
            _summary(report),
            [(BREAKING, "field_removed", "/a", "post", None, None, "tags[].label")],
        )

    def test_ref_resolved_schema_is_compared(self) -> None:
        def doc(required):
            return _spec(
                {"/a": {"post": {"requestBody": {"content": {"application/json": {
                    "schema": {"$ref": "#/components/schemas/User"}}}}}}},
                components={"schemas": {"User": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
                    "required": required,
                }}},
            )
        report = compare_openapi(doc([]), doc(["age"]))
        self.assertEqual(
            _summary(report),
            [(BREAKING, "field_became_required", "/a", "post", None, None, "age")],
        )


class TestMalformedInput(unittest.TestCase):
    def test_non_mapping_document_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            compare_openapi([], {})
        with self.assertRaises(TypeError):
            compare_openapi({}, 5)

    def test_invalid_json_text_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi("{not json", {})

    def test_paths_must_be_object(self) -> None:
        with self.assertRaises(ValueError):
            compare_openapi({"paths": []}, {})

    def test_unresolvable_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"post": {"requestBody": {"content": {"application/json": {
            "schema": {"$ref": "#/components/schemas/Missing"}}}}}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, _spec({}))

    def test_remote_ref_raises_value_error(self) -> None:
        bad = _spec({"/a": {"get": {"parameters": [{"$ref": "http://x/y.json"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(bad, _spec({}))


class TestReportShape(unittest.TestCase):
    def test_changes_sorted_and_breaking_property(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        after["paths"]["/users"]["get"]["parameters"].append({"name": "q", "in": "query"})
        report = compare_openapi(BASE, after)
        self.assertEqual(len(report.breaking), 1)
        self.assertEqual(report.breaking[0].kind, "path_removed")
        self.assertEqual(
            [c.path for c in report.changes], sorted(c.path for c in report.changes)
        )
        self.assertEqual(report.to_dict()["has_breaking_changes"], True)

    def test_to_dict_of_record(self) -> None:
        after = copy.deepcopy(BASE)
        del after["paths"]["/health"]
        record = compare_openapi(BASE, after).changes[0].to_dict()
        self.assertEqual(record["kind"], "path_removed")
        self.assertEqual(record["severity"], BREAKING)
        self.assertIsNone(record["method"])


if __name__ == "__main__":
    unittest.main()
