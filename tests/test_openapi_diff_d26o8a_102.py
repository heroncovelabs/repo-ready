import copy
import unittest

from repo_ready.openapi_diff_d26o8a_102 import (
    BREAKING,
    ENUM_NARROWED,
    NON_BREAKING,
    OPERATION_REMOVED,
    PARAMETER_ADDED_REQUIRED,
    PARAMETER_ADDED_OPTIONAL,
    PATH_REMOVED,
    REQUEST_FIELD_ADDED_OPTIONAL,
    REQUEST_FIELD_ADDED_REQUIRED,
    RESPONSE_FIELD_REMOVED,
    RESPONSE_REMOVED,
    compare_openapi,
)


def doc(paths):
    return {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}, "paths": paths}


def pets_get(extra=None):
    op = {
        "responses": {
            "200": {
                "description": "ok",
                "content": {
                    "application/json": {
                        "schema": {
                            "type": "object",
                            "properties": {"id": {"type": "integer"}, "name": {"type": "string"}},
                        }
                    }
                },
            }
        }
    }
    if extra:
        op.update(extra)
    return op


def kinds(result):
    return [(c.kind, c.severity, c.path, c.method, c.subject) for c in result.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = doc({"/pets": {"get": pets_get()}})
        result = compare_openapi(base, copy.deepcopy(base))
        self.assertEqual(result.changes, ())
        self.assertFalse(result.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = doc({"/pets": {"get": pets_get()}, "/owners": {"get": pets_get()}})
        cand = doc({"/pets": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(PATH_REMOVED, BREAKING, "/owners", "", "/owners")])
        self.assertTrue(result.has_breaking_changes)

    def test_removed_operation_is_breaking(self):
        base = doc({"/pets": {"get": pets_get(), "delete": {"responses": {"204": {"description": "x"}}}}})
        cand = doc({"/pets": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(OPERATION_REMOVED, BREAKING, "/pets", "delete", "delete")])
        self.assertTrue(result.has_breaking_changes)

    def test_added_path_and_operation_are_non_breaking(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = doc({"/pets": {"get": pets_get(), "post": {"responses": {"201": {"description": "x"}}}},
                    "/owners": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        self.assertEqual(
            kinds(result),
            [
                ("path-added", NON_BREAKING, "/owners", "", "/owners"),
                ("operation-added", NON_BREAKING, "/pets", "post", "post"),
            ],
        )
        self.assertFalse(result.has_breaking_changes)

    def test_removed_response_status_is_breaking(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/pets"]["get"]["responses"]["200"]
        cand["paths"]["/pets"]["get"]["responses"]["404"] = {"description": "nf"}
        result = compare_openapi(base, cand)
        # Records sort by (path, method, location, kind, subject), so
        # "response-added" precedes "response-removed".
        self.assertEqual(
            kinds(result),
            [
                ("response-added", NON_BREAKING, "/pets", "get", "404"),
                ("response-removed", BREAKING, "/pets", "get", "200"),
            ],
        )


class TestParameters(unittest.TestCase):
    def test_newly_required_query_param_is_breaking(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["get"]["parameters"] = [
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}
        ]
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(PARAMETER_ADDED_REQUIRED, BREAKING, "/pets", "get", "query:limit")])

    def test_newly_optional_param_is_non_breaking(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["get"]["parameters"] = [
            {"name": "sort", "in": "query", "schema": {"type": "string"}}
        ]
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(PARAMETER_ADDED_OPTIONAL, NON_BREAKING, "/pets", "get", "query:sort")])
        self.assertFalse(result.has_breaking_changes)

    def test_existing_param_becoming_required_is_breaking(self):
        base = doc({"/pets": {"get": pets_get({"parameters": [
            {"name": "q", "in": "query", "schema": {"type": "string"}}]})}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets"]["get"]["parameters"][0]["required"] = True
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [("parameter-became-required", BREAKING, "/pets", "get", "query:q")])

    def test_removed_param_is_breaking(self):
        base = doc({"/pets": {"get": pets_get({"parameters": [
            {"name": "q", "in": "query", "schema": {"type": "string"}}]})}})
        cand = doc({"/pets": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [("parameter-removed", BREAKING, "/pets", "get", "query:q")])

    def test_path_parameter_is_always_required(self):
        base = doc({"/pets/{id}": {"get": pets_get()}})
        cand = copy.deepcopy(base)
        cand["paths"]["/pets/{id}"]["get"]["parameters"] = [
            {"name": "id", "in": "path", "schema": {"type": "integer"}}
        ]
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(PARAMETER_ADDED_REQUIRED, BREAKING, "/pets/{id}", "get", "path:id")])


class TestRequestSchemas(unittest.TestCase):
    def _post(self, schema):
        return doc({"/pets": {"post": {
            "requestBody": {"content": {"application/json": {"schema": schema}}},
            "responses": {"201": {"description": "ok"}},
        }}})

    def test_additive_optional_field_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]})
        cand = self._post({"type": "object", "properties": {
            "name": {"type": "string"}, "tag": {"type": "string"}}, "required": ["name"]})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(REQUEST_FIELD_ADDED_OPTIONAL, NON_BREAKING, "/pets", "post", "tag")])
        self.assertFalse(result.has_breaking_changes)

    def test_new_required_field_is_breaking(self):
        base = self._post({"type": "object", "properties": {"name": {"type": "string"}}})
        cand = self._post({"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"}}, "required": ["age"]})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(REQUEST_FIELD_ADDED_REQUIRED, BREAKING, "/pets", "post", "age")])
        self.assertTrue(result.has_breaking_changes)

    def test_nested_object_required_field_is_breaking_with_dotted_name(self):
        base = self._post({"type": "object", "properties": {"owner": {
            "type": "object", "properties": {"name": {"type": "string"}}}}})
        cand = self._post({"type": "object", "properties": {"owner": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"]}}})
        result = compare_openapi(base, cand)
        self.assertEqual(
            kinds(result),
            [(REQUEST_FIELD_ADDED_REQUIRED, BREAKING, "/pets", "post", "owner.email")],
        )

    def test_nested_enum_narrowing_is_breaking(self):
        base = self._post({"type": "object", "properties": {"kind": {
            "type": "object", "properties": {"size": {"type": "string", "enum": ["s", "m", "l"]}}}}})
        cand = self._post({"type": "object", "properties": {"kind": {
            "type": "object", "properties": {"size": {"type": "string", "enum": ["s", "m"]}}}}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(ENUM_NARROWED, BREAKING, "/pets", "post", "kind.size")])
        self.assertIn("'l'", result.changes[0].message)

    def test_enum_widening_is_non_breaking(self):
        base = self._post({"type": "object", "properties": {"size": {"type": "string", "enum": ["s"]}}})
        cand = self._post({"type": "object", "properties": {"size": {"type": "string", "enum": ["s", "xl"]}}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [("enum-widened", NON_BREAKING, "/pets", "post", "size")])
        self.assertFalse(result.has_breaking_changes)


class TestResponseSchemas(unittest.TestCase):
    def test_removed_response_property_is_breaking(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = copy.deepcopy(base)
        del cand["paths"]["/pets"]["get"]["responses"]["200"]["content"]["application/json"][
            "schema"]["properties"]["name"]
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(RESPONSE_FIELD_REMOVED, BREAKING, "/pets", "get", "name")])
        self.assertTrue(result.has_breaking_changes)

    def test_nested_response_property_removed_is_breaking(self):
        def with_owner(props):
            return doc({"/pets": {"get": {"responses": {"200": {"description": "ok", "content": {
                "application/json": {"schema": {"type": "object", "properties": {"owner": {
                    "type": "object", "properties": props}}}}}}}}}})
        base = with_owner({"name": {"type": "string"}, "age": {"type": "integer"}})
        cand = with_owner({"name": {"type": "string"}})
        result = compare_openapi(base, cand)
        self.assertEqual(kinds(result), [(RESPONSE_FIELD_REMOVED, BREAKING, "/pets", "get", "owner.age")])


class TestOrderingAndValidation(unittest.TestCase):
    def test_changes_are_sorted_deterministically(self):
        base = doc({
            "/b": {"get": pets_get()},
            "/a": {"get": pets_get(), "put": {"responses": {"200": {"description": "x"}}}},
        })
        cand = doc({"/a": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        # /a keeps GET and loses PUT (operation-level); /b is removed entirely
        # (path-level, empty method).  Sorted by path, then method.
        self.assertEqual(
            [(c.path, c.method) for c in result.changes],
            [("/a", "put"), ("/b", "")],
        )
        self.assertEqual(result, compare_openapi(base, cand))

    def test_breaking_and_non_breaking_views(self):
        base = doc({"/pets": {"get": pets_get()}})
        cand = doc({"/pets": {"get": pets_get()}, "/new": {"get": pets_get()}})
        result = compare_openapi(base, cand)
        self.assertEqual(result.breaking, ())
        self.assertEqual(len(result.non_breaking), 1)

    def test_non_mapping_document_is_rejected(self):
        with self.assertRaises(TypeError):
            compare_openapi([], doc({}))
        with self.assertRaises(TypeError):
            compare_openapi(doc({}), None)

    def test_missing_or_non_3x_version_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_openapi({"paths": {}}, doc({}))
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "2.0", "paths": {}}, doc({}))

    def test_missing_paths_is_rejected(self):
        with self.assertRaises(ValueError):
            compare_openapi({"openapi": "3.0.0"}, doc({}))
        with self.assertRaises(ValueError):
            compare_openapi(doc({}), {"openapi": "3.0.0", "paths": []})


if __name__ == "__main__":
    unittest.main()
