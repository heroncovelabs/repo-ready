"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a supported subset of a
``base`` and a ``candidate`` document and returns a :class:`DiffResult`:

* paths and HTTP methods: removed ones are breaking, added ones are not;
* parameters, identified by location (``in``) and name: a new required
  parameter, or an optional one that became required, is breaking;
* request bodies: a body that became required is breaking, and every JSON
  schema under ``content`` is compared field by field;
* responses, by status code: a removed status code is breaking, and the
  schemas under ``content`` are compared field by field.

Schemas are compared recursively through ``properties`` and ``items``.  The
direction matters: clients *send* request schemas and *read* response
schemas, so

* in requests, a new required field, an optional field that became required
  and a narrowed ``enum`` are breaking, while new optional fields, removed
  fields and widened enums are not;
* in responses, a removed property, a property that is no longer required,
  a narrowed ``enum`` and a widened ``enum`` are breaking, while new
  properties are not.

A changed ``type`` and a removed media type are breaking in both directions.
Local ``$ref`` pointers such as ``#/components/schemas/User`` are resolved,
and recursive schemas are compared only once per pair of references.

Changes are sorted by path, method in :data:`HTTP_METHODS` order, location
and kind, so the result depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["HTTP_METHODS", "ApiChange", "DiffResult", "diff_openapi"]

#: Keys of an OpenAPI path item that declare operations.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")
_METHOD_ORDER = {method: index for index, method in enumerate(HTTP_METHODS)}


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``method`` is the lower-case HTTP method, or ``""`` for a change to a
    whole path.  ``location`` names what changed inside the operation, for
    example ``"parameter query:limit"``, ``"response 200"`` or
    ``"request application/json $.user.email"``; it is ``""`` for added or
    removed paths and operations.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def sort_key(self) -> tuple[str, int, str, str]:
        return (self.path, _METHOD_ORDER.get(self.method, -1), self.location, self.kind)


@dataclass(frozen=True)
class DiffResult:
    """The sorted changes and whether any of them breaks existing clients."""

    changes: tuple[ApiChange, ...]
    has_breaking_changes: bool

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)


def _mapping(node: object, label: str) -> Mapping:
    if node is None:
        return {}
    if not isinstance(node, Mapping):
        raise ValueError(f"{label} must be an object, got {type(node).__name__}")
    return node


def _resolve(document: Mapping, node: object, label: str) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last pointer."""
    seen: set[str] = set()
    ref = None
    while isinstance(node, Mapping) and "$ref" in node:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            raise ValueError(f"{label}: only local $ref pointers are supported, got {ref!r}")
        if ref in seen:
            raise ValueError(f"{label}: circular $ref {ref!r}")
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            token = token.replace("~1", "/").replace("~0", "~")
            if not isinstance(node, Mapping) or token not in node:
                raise ValueError(f"{label}: unresolved $ref {ref!r}")
            node = node[token]
    return _mapping(node, label), ref


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(
        self, kind: str, breaking: bool, path: str, method: str, location: str, detail: str
    ) -> None:
        route = f"{method.upper()} {path}" if method else path
        message = f"{route} {location}: {detail}" if location else f"{route}: {detail}"
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def diff_paths(self) -> None:
        base_paths = _mapping(self.base.get("paths"), "base paths")
        candidate_paths = _mapping(self.candidate.get("paths"), "candidate paths")
        for path in sorted(base_paths.keys() | candidate_paths.keys()):
            if path not in candidate_paths:
                self.add("path_removed", True, path, "", "", "path was removed")
            elif path not in base_paths:
                self.add("path_added", False, path, "", "", "path was added")
            else:
                self._diff_path_item(path, base_paths[path], candidate_paths[path])

    def _diff_path_item(self, path: str, base_item: object, candidate_item: object) -> None:
        base_item, _ = _resolve(self.base, base_item, f"base {path}")
        candidate_item, _ = _resolve(self.candidate, candidate_item, f"candidate {path}")
        for method in HTTP_METHODS:
            if method in base_item and method not in candidate_item:
                self.add("operation_removed", True, path, method, "", "operation was removed")
            elif method in candidate_item and method not in base_item:
                self.add("operation_added", False, path, method, "", "operation was added")
            elif method in base_item:
                self._diff_operation(path, method, base_item, candidate_item)

    def _diff_operation(
        self, path: str, method: str, base_item: Mapping, candidate_item: Mapping
    ) -> None:
        base_operation = _mapping(base_item[method], f"base {method} {path}")
        candidate_operation = _mapping(candidate_item[method], f"candidate {method} {path}")
        self._diff_parameters(path, method, base_item, base_operation, candidate_item,
                              candidate_operation)
        self._diff_request_body(path, method, base_operation, candidate_operation)
        self._diff_responses(path, method, base_operation, candidate_operation)

    def _parameters(
        self, document: Mapping, item: Mapping, operation: Mapping, label: str
    ) -> dict[tuple[str, str], bool]:
        """Map each effective parameter's ``(location, name)`` to whether it is required."""
        result: dict[tuple[str, str], bool] = {}
        for declared in (item.get("parameters"), operation.get("parameters")):
            if declared is None:
                continue
            if not isinstance(declared, list):
                raise ValueError(f"{label}: 'parameters' must be an array")
            for entry in declared:
                parameter, _ = _resolve(document, entry, label)
                name, location = parameter.get("name"), parameter.get("in")
                if not isinstance(name, str) or not isinstance(location, str):
                    raise ValueError(f"{label}: parameter needs string 'name' and 'in'")
                result[(location, name)] = location == "path" or parameter.get("required") is True
        return result

    def _diff_parameters(
        self,
        path: str,
        method: str,
        base_item: Mapping,
        base_operation: Mapping,
        candidate_item: Mapping,
        candidate_operation: Mapping,
    ) -> None:
        base = self._parameters(self.base, base_item, base_operation, f"base {method} {path}")
        candidate = self._parameters(
            self.candidate, candidate_item, candidate_operation, f"candidate {method} {path}"
        )
        for key in sorted(base.keys() | candidate.keys()):
            location = f"parameter {key[0]}:{key[1]}"
            if key not in candidate:
                self.add("parameter_removed", False, path, method, location, "parameter was removed")
            elif key not in base:
                if candidate[key]:
                    self.add("required_parameter_added", True, path, method, location,
                             "required parameter was added")
                else:
                    self.add("optional_parameter_added", False, path, method, location,
                             "optional parameter was added")
            elif candidate[key] and not base[key]:
                self.add("parameter_became_required", True, path, method, location,
                         "parameter became required")
            elif base[key] and not candidate[key]:
                self.add("parameter_became_optional", False, path, method, location,
                         "parameter became optional")

    def _diff_request_body(
        self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        base_body, _ = _resolve(self.base, base_operation.get("requestBody"),
                                f"base {method} {path} requestBody")
        candidate_body, _ = _resolve(self.candidate, candidate_operation.get("requestBody"),
                                     f"candidate {method} {path} requestBody")
        if candidate_body.get("required") is True and base_body.get("required") is not True:
            self.add("request_body_became_required", True, path, method, "request",
                     "request body became required")
        self._diff_content(path, method, "request", base_body.get("content"),
                           candidate_body.get("content"), request=True)

    def _diff_responses(
        self, path: str, method: str, base_operation: Mapping, candidate_operation: Mapping
    ) -> None:
        # Status codes may be written as integers when a document comes from YAML.
        base = {
            str(status): response for status, response in
            _mapping(base_operation.get("responses"), f"base {method} {path} responses").items()
        }
        candidate = {
            str(status): response for status, response in
            _mapping(candidate_operation.get("responses"),
                     f"candidate {method} {path} responses").items()
        }
        for status in sorted(base.keys() | candidate.keys()):
            location = f"response {status}"
            base_response = base.get(status)
            candidate_response = candidate.get(status)
            if candidate_response is None:
                self.add("response_removed", True, path, method, location,
                         "response status code was removed")
            elif base_response is None:
                self.add("response_added", False, path, method, location,
                         "response status code was added")
            else:
                base_response, _ = _resolve(self.base, base_response, f"base {location}")
                candidate_response, _ = _resolve(self.candidate, candidate_response,
                                                 f"candidate {location}")
                self._diff_content(path, method, location, base_response.get("content"),
                                   candidate_response.get("content"), request=False)

    def _diff_content(
        self,
        path: str,
        method: str,
        prefix: str,
        base_content: object,
        candidate_content: object,
        request: bool,
    ) -> None:
        base = _mapping(base_content, f"base {prefix} content")
        candidate = _mapping(candidate_content, f"candidate {prefix} content")
        for media_type in sorted(base.keys() | candidate.keys()):
            location = f"{prefix} {media_type}"
            if media_type not in candidate:
                self.add("media_type_removed", True, path, method, location,
                         "media type was removed")
            elif media_type not in base:
                self.add("media_type_added", False, path, method, location,
                         "media type was added")
            else:
                base_media = _mapping(base[media_type], f"base {location}")
                candidate_media = _mapping(candidate[media_type], f"candidate {location}")
                self._diff_schema(path, method, location, "$", base_media.get("schema"),
                                  candidate_media.get("schema"), request, frozenset())

    def _diff_schema(
        self,
        path: str,
        method: str,
        prefix: str,
        pointer: str,
        base_schema: object,
        candidate_schema: object,
        request: bool,
        seen: frozenset[tuple[str, str]],
    ) -> None:
        location = f"{prefix} {pointer}"
        base, base_ref = _resolve(self.base, base_schema, f"base {location}")
        candidate, candidate_ref = _resolve(self.candidate, candidate_schema,
                                            f"candidate {location}")
        if base_ref is not None and candidate_ref is not None:
            if (base_ref, candidate_ref) in seen:
                return
            seen = seen | {(base_ref, candidate_ref)}

        if base.get("type") != candidate.get("type"):
            self.add("type_changed", True, path, method, location,
                     f"type changed from {base.get('type')!r} to {candidate.get('type')!r}")
            return
        self._diff_enum(path, method, location, base.get("enum"), candidate.get("enum"), request)

        base_properties = _mapping(base.get("properties"), f"base {location} properties")
        candidate_properties = _mapping(candidate.get("properties"),
                                        f"candidate {location} properties")
        base_required = set(base.get("required") or ())
        candidate_required = set(candidate.get("required") or ())
        for name in sorted(base_properties.keys() | candidate_properties.keys()):
            child = f"{prefix} {pointer}.{name}"
            if name not in candidate_properties:
                self.add("property_removed", not request, path, method, child,
                         "property was removed")
            elif name not in base_properties:
                if request and name in candidate_required:
                    self.add("required_property_added", True, path, method, child,
                             "required property was added")
                else:
                    self.add("optional_property_added", False, path, method, child,
                             "optional property was added")
            else:
                was_required, is_required = name in base_required, name in candidate_required
                if is_required and not was_required:
                    self.add("property_became_required", request, path, method, child,
                             "property became required")
                elif was_required and not is_required:
                    self.add("property_became_optional", not request, path, method, child,
                             "property became optional")
                self._diff_schema(path, method, prefix, f"{pointer}.{name}",
                                  base_properties[name], candidate_properties[name],
                                  request, seen)

        if "items" in base and "items" in candidate:
            self._diff_schema(path, method, prefix, f"{pointer}[]", base["items"],
                              candidate["items"], request, seen)

    def _diff_enum(
        self,
        path: str,
        method: str,
        location: str,
        base_enum: object,
        candidate_enum: object,
        request: bool,
    ) -> None:
        """Report narrowed and widened enums; a missing ``enum`` allows any value."""
        if base_enum == candidate_enum:
            return
        if candidate_enum is not None:
            if base_enum is None:
                self.add("enum_narrowed", True, path, method, location, "enum was introduced")
            else:
                removed = [value for value in base_enum if value not in candidate_enum]
                if removed:
                    self.add("enum_narrowed", True, path, method, location,
                             f"enum values removed: {sorted(map(repr, removed))}")
        if base_enum is not None:
            if candidate_enum is None:
                self.add("enum_widened", not request, path, method, location, "enum was removed")
            else:
                added = [value for value in candidate_enum if value not in base_enum]
                if added:
                    self.add("enum_widened", not request, path, method, location,
                             f"enum values added: {sorted(map(repr, added))}")


def diff_openapi(base: Mapping, candidate: Mapping) -> DiffResult:
    """Compare OpenAPI 3.x document ``candidate`` against ``base``.

    Args:
        base: The currently published document, as a mapping.
        candidate: The proposed document, as a mapping.

    Returns:
        The changes sorted by path, method, location and kind, with
        ``has_breaking_changes`` set when any of them is breaking.

    Raises:
        TypeError: When a document is not a mapping.
        ValueError: When a part of a document that is compared is malformed,
            or a ``$ref`` is not local, is circular or cannot be resolved.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.diff_paths()
    changes = tuple(sorted(differ.changes, key=ApiChange.sort_key))
    return DiffResult(changes, any(change.breaking for change in changes))
