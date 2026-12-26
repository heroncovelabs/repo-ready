"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
document (already parsed into dicts) and returns an :class:`OpenApiDiffReport`
holding one :class:`ApiChange` per difference plus a ``has_breaking_changes``
gate verdict.

Only a subset of OpenAPI is compared:

* ``paths`` and their HTTP operations (``get``, ``post``, ...);
* operation and path-level ``parameters``, keyed by ``in`` and ``name``;
* ``requestBody`` (``required`` flag, media types and their schemas);
* ``responses`` status codes and their media-type schemas.

Schemas are compared through ``properties``, ``required``, ``type``, ``enum``
and array ``items``, recursing into nested objects.  Local ``$ref`` pointers
(``#/components/...``) are resolved; cyclic and external references are not
followed.

A change is *breaking* when a client written against the base document may
stop working against the candidate:

* removed paths, operations, parameters, request media types, request
  properties, response status codes, response media types or response
  properties;
* parameters, request bodies or request properties that became required,
  including newly added required ones;
* narrowed enums anywhere, and widened enums in responses (clients may
  receive values they do not know);
* changed schema types.

Additive optional parameters and properties, new operations, new status
codes and relaxed requirements are non-breaking.

Changes are sorted by path, method, location and kind, so the result depends
only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ApiChange",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised under a path item, in reporting order.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ApiChange:
    """One difference between the base and candidate documents.

    ``path`` is the URL template (``/pets/{id}``), ``method`` the lower-case
    HTTP method or ``""`` for a whole path, and ``location`` a slash-separated
    pointer inside the operation such as
    ``requestBody/application/json/properties/name``.
    """

    path: str
    method: str
    location: str
    kind: str
    breaking: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class OpenApiDiffReport:
    """The sorted changes found by :func:`diff_openapi`."""

    changes: tuple[ApiChange, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ApiChange, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "changes": [change.to_dict() for change in self.changes],
            "has_breaking_changes": self.has_breaking_changes,
        }


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _join(*parts: str) -> str:
    return "/".join(part for part in parts if part)


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ApiChange] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ApiChange(path, method, location, kind, breaking, message))

    def resolve(self, document: Mapping, node: object, seen: frozenset[str] = frozenset()) -> tuple[Mapping, frozenset[str]]:
        """Follow local ``$ref`` pointers; ``seen`` guards against cycles."""
        node = _mapping(node)
        while isinstance(node.get("$ref"), str) and node["$ref"].startswith("#/") and node["$ref"] not in seen:
            ref = node["$ref"]
            seen = seen | {ref}
            target: object = document
            for token in ref[2:].split("/"):
                target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
            node = _mapping(target)
        return node, seen

    def compare(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add(path, "", "", "path_removed", True, f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add(path, "", "", "path_added", False, f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.compare_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def compare_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for method in HTTP_METHODS:
            label = f"{method.upper()} {path}"
            if method in old_item and method not in new_item:
                self.add(path, method, "", "operation_removed", True, f"{label} was removed")
            elif method not in old_item and method in new_item:
                self.add(path, method, "", "operation_added", False, f"{label} was added")
            elif method in old_item:
                old_op, new_op = _mapping(old_item[method]), _mapping(new_item[method])
                self.compare_parameters(path, method, old_item, old_op, new_item, new_op)
                self.compare_request_body(path, method, old_op, new_op)
                self.compare_responses(path, method, old_op, new_op)

    def parameters(self, document: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Path-level parameters overridden by operation-level ones."""
        found: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter, _ = self.resolve(document, raw)
            found[(str(parameter.get("in", "")), str(parameter.get("name", "")))] = parameter
        return found

    def compare_parameters(
        self, path: str, method: str, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = _join("parameters", *key)
            label = f"{key[0]} parameter {key[1]!r}"
            if key not in new_params:
                self.add(path, method, location, "parameter_removed", True, f"{label} was removed")
                continue
            new_required = new_params[key].get("required") is True
            if key not in old_params:
                if new_required:
                    self.add(path, method, location, "parameter_required_added", True, f"required {label} was added")
                else:
                    self.add(path, method, location, "parameter_added", False, f"optional {label} was added")
                continue
            old_required = old_params[key].get("required") is True
            if new_required and not old_required:
                self.add(path, method, location, "parameter_became_required", True, f"{label} is now required")
            elif old_required and not new_required:
                self.add(path, method, location, "parameter_became_optional", False, f"{label} is no longer required")
            self.compare_schema(
                path, method, _join(location, "schema"),
                old_params[key].get("schema"), new_params[key].get("schema"), request=True,
            )

    def compare_request_body(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        old_body, _ = self.resolve(self.base, old_op.get("requestBody"))
        new_body, _ = self.resolve(self.candidate, new_op.get("requestBody"))
        old_required, new_required = old_body.get("required") is True, new_body.get("required") is True
        if new_required and not old_required:
            self.add(path, method, "requestBody", "request_body_became_required", True, "request body is now required")
        elif old_required and not new_required:
            self.add(path, method, "requestBody", "request_body_became_optional", False, "request body is no longer required")
        self.compare_content(path, method, "requestBody", old_body, new_body, request=True)

    def compare_responses(self, path: str, method: str, old_op: Mapping, new_op: Mapping) -> None:
        # YAML loaders often produce integer status codes; normalise them to strings.
        old_responses = {str(status): value for status, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(status): value for status, value in _mapping(new_op.get("responses")).items()}
        for status in sorted(set(old_responses) | set(new_responses)):
            location = _join("responses", status)
            old_response, new_response = old_responses.get(status), new_responses.get(status)
            if new_response is None:
                self.add(path, method, location, "response_removed", True, f"response {status} was removed")
            elif old_response is None:
                self.add(path, method, location, "response_added", False, f"response {status} was added")
            else:
                old_resolved, _ = self.resolve(self.base, old_response)
                new_resolved, _ = self.resolve(self.candidate, new_response)
                self.compare_content(path, method, location, old_resolved, new_resolved, request=False)

    def compare_content(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping, *, request: bool
    ) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = _join(location, media_type)
            if media_type not in new_content:
                self.add(path, method, media_location, "media_type_removed", True, f"{media_type} was removed")
            elif media_type not in old_content:
                self.add(path, method, media_location, "media_type_added", False, f"{media_type} was added")
            else:
                self.compare_schema(
                    path, method, media_location,
                    _mapping(old_content[media_type]).get("schema"),
                    _mapping(new_content[media_type]).get("schema"),
                    request=request,
                )

    def compare_schema(
        self, path: str, method: str, location: str, old_raw: object, new_raw: object, *,
        request: bool, old_seen: frozenset[str] = frozenset(), new_seen: frozenset[str] = frozenset(),
    ) -> None:
        if old_raw is None or new_raw is None:
            return
        old, old_seen = self.resolve(self.base, old_raw, old_seen)
        new, new_seen = self.resolve(self.candidate, new_raw, new_seen)
        if "$ref" in old or "$ref" in new:
            # A cyclic or non-local reference: stop rather than recurse forever.
            return

        old_type, new_type = old.get("type"), new.get("type")
        if old_type is not None and new_type is not None and _canonical(old_type) != _canonical(new_type):
            self.add(
                path, method, location, "type_changed", True,
                f"type changed from {_canonical(old_type)} to {_canonical(new_type)}",
            )

        self.compare_enum(path, method, location, old.get("enum"), new.get("enum"), request=request)
        self.compare_properties(path, method, location, old, new, request, old_seen, new_seen)
        if old.get("items") is not None and new.get("items") is not None:
            self.compare_schema(
                path, method, _join(location, "items"), old["items"], new["items"],
                request=request, old_seen=old_seen, new_seen=new_seen,
            )

    def compare_enum(
        self, path: str, method: str, location: str, old_enum: object, new_enum: object, *, request: bool
    ) -> None:
        if not isinstance(old_enum, list) and not isinstance(new_enum, list):
            return
        if not isinstance(new_enum, list):
            self.add(path, method, location, "enum_removed", not request, "enum restriction was removed")
            return
        if not isinstance(old_enum, list):
            self.add(path, method, location, "enum_narrowed", True, "enum restriction was introduced")
            return
        old_values = {_canonical(value) for value in old_enum}
        new_values = {_canonical(value) for value in new_enum}
        if old_values - new_values:
            dropped = ", ".join(sorted(old_values - new_values))
            self.add(path, method, location, "enum_narrowed", True, f"enum dropped {dropped}")
        if new_values - old_values:
            added = ", ".join(sorted(new_values - old_values))
            self.add(path, method, location, "enum_widened", not request, f"enum added {added}")

    def compare_properties(
        self, path: str, method: str, location: str, old: Mapping, new: Mapping,
        request: bool, old_seen: frozenset[str], new_seen: frozenset[str],
    ) -> None:
        old_properties, new_properties = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        side = "request" if request else "response"
        for name in sorted(set(old_properties) | set(new_properties)):
            property_location = _join(location, "properties", name)
            if name not in new_properties:
                self.add(
                    path, method, property_location, f"{side}_property_removed", True,
                    f"{side} property {name!r} was removed",
                )
            elif name not in old_properties:
                if request and name in new_required:
                    self.add(
                        path, method, property_location, "request_property_required_added", True,
                        f"required request property {name!r} was added",
                    )
                else:
                    self.add(
                        path, method, property_location, f"{side}_property_added", False,
                        f"{side} property {name!r} was added",
                    )
            else:
                if request and name in new_required and name not in old_required:
                    self.add(
                        path, method, property_location, "request_property_became_required", True,
                        f"request property {name!r} is now required",
                    )
                self.compare_schema(
                    path, method, property_location, old_properties[name], new_properties[name],
                    request=request, old_seen=old_seen, new_seen=new_seen,
                )


def _sort_key(change: ApiChange) -> tuple:
    method_order = HTTP_METHODS.index(change.method) + 1 if change.method else 0
    return (change.path, method_order, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Classify the changes from the ``base`` to the ``candidate`` document.

    Args:
        base: The currently published OpenAPI 3.x document as a dict.
        candidate: The proposed OpenAPI 3.x document as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is the gate verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
