import unittest

from repo_ready.openapi_diff_d24a6_144 import (
    BREAKING,
    NON_BREAKING,
    ChangeRecord,
    compare_openapi,
)


def doc(paths=None, **extra):
    out = {"openapi": "3.0.3", "info": {"title": "t", "version": "1"}}
    if paths is not None:
        out["paths"] = paths
    out.update(extra)
    return out


def kinds(report):
    return [(c.severity, c.kind) for c in report.changes]


class TestPathsAndOperations(unittest.TestCase):
    def test_identical_documents_have_no_changes(self):
        base = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, base)
        self.assertEqual(report.changes, ())
        self.assertFalse(report.has_breaking_changes)

    def test_removed_path_is_breaking(self):
        base = doc({"/a": {"get": {}}, "/b": {"get": {}}})
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "path_removed")
        self.assertEqual(change.path, "/b")
        self.assertIsNone(change.method)
        self.assertTrue(report.has_breaking_changes)

    def test_added_path_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {}}, "/new": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "path_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_removed_method_is_breaking(self):
        base = doc({"/a": {"get": {}, "delete": {}}})
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.changes), 1)
        self.assertEqual(report.changes[0].kind, "operation_removed")
        self.assertEqual(report.changes[0].method, "delete")
        self.assertEqual(report.changes[0].message, "operation DELETE /a was removed")

    def test_added_method_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {}, "post": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "operation_added")])

    def test_missing_paths_section_is_empty(self):
        report = compare_openapi(doc(), doc({"/a": {"get": {}}}))
        self.assertEqual(kinds(report), [(NON_BREAKING, "path_added")])


class TestParameters(unittest.TestCase):
    def test_new_required_parameter_is_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True, "schema": {"type": "string"}}
        ]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(len(report.changes), 1)
        change = report.changes[0]
        self.assertEqual(change.severity, BREAKING)
        self.assertEqual(change.kind, "required_parameter_added")
        self.assertEqual(change.subject, "query:q")

    def test_optional_parameter_became_required_is_breaking(self):
        base = doc({"/a": {"get": {"parameters": [
            {"name": "limit", "in": "query", "schema": {"type": "integer"}}
        ]}}})
        cand = doc({"/a": {"get": {"parameters": [
            {"name": "limit", "in": "query", "required": True, "schema": {"type": "integer"}}
        ]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "required_parameter_added")])

    def test_new_optional_parameter_is_non_breaking(self):
        base = doc({"/a": {"get": {}}})
        cand = doc({"/a": {"get": {"parameters": [
            {"name": "page", "in": "query", "schema": {"type": "integer"}}
        ]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_parameter_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_path_parameter_is_always_required(self):
        base = doc({"/a/{id}": {"get": {}}})
        cand = doc({"/a/{id}": {"get": {"parameters": [
            {"name": "id", "in": "path", "schema": {"type": "string"}}
        ]}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "required_parameter_added")])

    def test_required_parameter_removed_is_not_reported(self):
        base = doc({"/a": {"get": {"parameters": [
            {"name": "q", "in": "query", "required": True}
        ]}}})
        cand = doc({"/a": {"get": {}}})
        self.assertEqual(compare_openapi(base, cand).changes, ())

    def test_ref_parameter_is_resolved(self):
        base = doc({"/a": {"get": {}}})
        cand = {
            "paths": {"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Q"}]}}},
            "components": {"parameters": {"Q": {"name": "q", "in": "query", "required": True}}},
        }
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].subject, "query:q")
        self.assertEqual(report.changes[0].severity, BREAKING)


class TestRequestSchemas(unittest.TestCase):
    @staticmethod
    def body(schema):
        return {"requestBody": {"content": {"application/json": {"schema": schema}}}}

    def test_new_required_field_is_breaking(self):
        base = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["email"]})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "required_field_added")])
        self.assertEqual(report.changes[0].subject, "email")

    def test_new_optional_field_is_non_breaking(self):
        base = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"name": {"type": "string"}, "nick": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "optional_field_added")])
        self.assertFalse(report.has_breaking_changes)

    def test_existing_field_became_required_is_breaking(self):
        base = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}},
            "required": ["name"]})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "required_field_added")])

    def test_removed_request_field_is_breaking(self):
        base = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"name": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "request_field_removed")])
        self.assertEqual(report.changes[0].subject, "age")

    def test_enum_narrowed_is_breaking_and_widened_is_not(self):
        base = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"color": {"enum": ["red", "green"]}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object", "properties": {"color": {"enum": ["red", "blue"]}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            kinds(report),
            [(BREAKING, "enum_narrowed"), (NON_BREAKING, "enum_widened")],
        )
        self.assertEqual(report.changes[0].subject, "color")
        self.assertIn("'green'", report.changes[0].message)
        self.assertIn("'blue'", report.changes[1].message)

    def test_nested_object_field_diff(self):
        base = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {
                "zip": {"type": "string"}}}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"address": {"type": "object", "properties": {
                "zip": {"type": "string"}, "city": {"type": "string"}},
                "required": ["city"]}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "required_field_added")])
        self.assertEqual(report.changes[0].subject, "address.city")

    def test_nested_enum_narrowed_reported_once(self):
        base = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"meta": {"type": "object", "properties": {
                "kind": {"enum": ["a", "b"]}}}}})}})
        cand = doc({"/u": {"post": self.body({
            "type": "object",
            "properties": {"meta": {"type": "object", "properties": {
                "kind": {"enum": ["a"]}}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "enum_narrowed")])
        self.assertEqual(report.changes[0].subject, "meta.kind")


class TestResponses(unittest.TestCase):
    @staticmethod
    def resp(schema=None):
        obj = {"description": "ok"}
        if schema is not None:
            obj["content"] = {"application/json": {"schema": schema}}
        return {"responses": {"200": obj}}

    def test_removed_status_code_is_breaking(self):
        base = doc({"/a": {"get": {"responses": {
            "200": {"description": "ok"}, "404": {"description": "nf"}}}}})
        cand = doc({"/a": {"get": {"responses": {"200": {"description": "ok"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "response_status_removed")])
        self.assertEqual(report.changes[0].subject, "404")

    def test_added_status_code_is_non_breaking(self):
        base = doc({"/a": {"get": self.resp()}})
        cand = doc({"/a": {"get": {"responses": {
            "200": {"description": "ok"}, "201": {"description": "made"}}}}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "response_status_added")])

    def test_removed_response_property_is_breaking(self):
        base = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"id": {"type": "string"}, "name": {"type": "string"}}})}})
        cand = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"id": {"type": "string"}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "response_property_removed")])
        self.assertEqual(report.changes[0].subject, "name")

    def test_added_response_property_is_non_breaking(self):
        base = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"id": {"type": "string"}}})}})
        cand = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"id": {"type": "string"}, "tags": {"type": "array"}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(NON_BREAKING, "response_property_added")])

    def test_nested_removed_response_property_uses_dotted_subject(self):
        base = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"user": {"type": "object", "properties": {
                "id": {"type": "string"}, "email": {"type": "string"}}}}})}})
        cand = doc({"/a": {"get": self.resp({
            "type": "object", "properties": {"user": {"type": "object", "properties": {
                "id": {"type": "string"}}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(kinds(report), [(BREAKING, "response_property_removed")])
        self.assertEqual(report.changes[0].subject, "user.email")

    def test_array_items_diff_uses_brackets(self):
        base = doc({"/a": {"get": self.resp({
            "type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "old": {"type": "string"}}}})}})
        cand = doc({"/a": {"get": self.resp({
            "type": "array", "items": {"type": "object", "properties": {
                "id": {"type": "string"}}}})}})
        report = compare_openapi(base, cand)
        self.assertEqual(report.changes[0].subject, "[].old")


class TestRecordsAndErrors(unittest.TestCase):
    def test_changes_are_sorted_and_deterministic(self):
        base = doc({
            "/b": {"get": {}},
            "/a": {"delete": {}, "get": {}},
        })
        cand = doc({"/a": {"get": {}}})
        report = compare_openapi(base, cand)
        self.assertEqual(
            [(c.path, c.method, c.kind) for c in report.changes],
            [("/a", "delete", "operation_removed"), ("/b", None, "path_removed")],
        )
        self.assertEqual(report, compare_openapi(base, cand))

    def test_to_dict_has_all_fields(self):
        change = ChangeRecord(BREAKING, "path_removed", "/x", None, "/x", "gone")
        self.assertEqual(
            change.to_dict(),
            {"severity": BREAKING, "kind": "path_removed", "path": "/x",
             "method": None, "subject": "/x", "message": "gone"},
        )

    def test_non_mapping_documents_raise_type_error(self):
        with self.assertRaises(TypeError):
            compare_openapi("{}", doc())
        with self.assertRaises(TypeError):
            compare_openapi(doc(), None)

    def test_malformed_paths_raise_value_error(self):
        with self.assertRaises(ValueError):
            compare_openapi(doc(["x"]), doc())

    def test_non_local_ref_raises_value_error(self):
        base = doc({"/a": {"get": {"parameters": [{"$ref": "other.yaml#/p"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_unresolved_ref_raises_value_error(self):
        base = doc({"/a": {"get": {"parameters": [{"$ref": "#/components/parameters/Nope"}]}}})
        with self.assertRaises(ValueError):
            compare_openapi(base, base)

    def test_circular_ref_raises_value_error(self):
        base = {"paths": {"/a": {"get": {"parameters": [{"$ref": "#/loop"}]}}},
                "loop": {"$ref": "#/loop"}}
        with self.assertRaises(ValueError):
            compare_openapi(base, base)


if __name__ == "__main__":
    unittest.main()
