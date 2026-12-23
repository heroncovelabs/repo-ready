"""Compare two OpenAPI 3.x documents and classify each change as breaking or not.

Pure standard library.  :func:`diff_openapi` walks a *base* and a *candidate*
document (already parsed into dicts) and returns an :class:`OpenApiDiff`
holding one :class:`ChangeRecord` per change plus the
:attr:`OpenApiDiff.has_breaking_changes` gate verdict.

The supported subset is:

* endpoints -- every HTTP method under every entry in ``paths``;
* parameters -- path-level and operation-level, keyed by ``in`` and ``name``;
* request bodies -- ``required`` and the schema of each media type;
* responses -- status codes and the schema of each media type.

Schemas are compared recursively through ``properties`` and ``items``, and
local ``$ref`` pointers (``#/components/...``) are followed, with recursive
references visited once.  A change is *breaking* when a client written
against the base document may stop working with the candidate:

* removed endpoints, parameters, request media types, status codes and
  response media types;
* new required parameters, request fields or request bodies, and existing
  ones that became required;
* request enums that lost values (or gained an enum) and response enums
  that gained values (or lost their enum);
* removed schema properties, response properties that stopped being
  required, and changed schema ``type``.

Everything else reported -- added endpoints, optional parameters, optional
request fields, response properties and the reverse of the cases above -- is
non-breaking.  Records are sorted by path, method, location and kind, so the
result depends only on the documents' contents.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = ["HTTP_METHODS", "ChangeRecord", "OpenApiDiff", "diff_openapi"]

#: Operation keys of an OpenAPI path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One change between the base and candidate documents.

    ``location`` points inside the operation, for example
    ``parameters/query/limit`` or
    ``requestBody/application/json/properties/user/properties/name``; it is
    empty for endpoint-level changes.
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
class OpenApiDiff:
    """The sorted change records produced by :func:`diff_openapi`."""

    changes: tuple[ChangeRecord, ...]

    @property
    def has_breaking_changes(self) -> bool:
        return any(change.breaking for change in self.changes)

    @property
    def breaking_changes(self) -> tuple[ChangeRecord, ...]:
        return tuple(change for change in self.changes if change.breaking)

    def to_dict(self) -> dict[str, object]:
        return {
            "has_breaking_changes": self.has_breaking_changes,
            "changes": [change.to_dict() for change in self.changes],
        }


def _mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _resolve(document: Mapping, node: object) -> tuple[Mapping, str | None]:
    """Follow local ``$ref`` pointers; return the target and the last ref."""
    ref = None
    seen: set[str] = set()
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#/") or ref in seen:
            return {}, ref
        seen.add(ref)
        node = document
        for token in ref[2:].split("/"):
            node = _mapping(node).get(token.replace("~1", "/").replace("~0", "~"))
    return _mapping(node), ref


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []
        self.path = ""
        self.method = ""

    def add(self, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ChangeRecord(self.path, self.method, location, kind, breaking, message))

    def compare_paths(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) | set(new_paths)):
            old_item, _ = _resolve(self.base, old_paths.get(path))
            new_item, _ = _resolve(self.candidate, new_paths.get(path))
            for method in HTTP_METHODS:
                self.path, self.method = path, method
                old_op, new_op = old_item.get(method), new_item.get(method)
                if old_op is None and new_op is None:
                    continue
                if new_op is None:
                    self.add("", "endpoint_removed", True, f"{method.upper()} {path} was removed")
                elif old_op is None:
                    self.add("", "endpoint_added", False, f"{method.upper()} {path} was added")
                else:
                    self.compare_parameters(old_item, _mapping(old_op), new_item, _mapping(new_op))
                    self.compare_request_body(_mapping(old_op), _mapping(new_op))
                    self.compare_responses(_mapping(old_op), _mapping(new_op))

    @staticmethod
    def parameters(document: Mapping, path_item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(path_item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter, _ = _resolve(document, raw)
            if isinstance(parameter.get("name"), str) and isinstance(parameter.get("in"), str):
                merged[(parameter["in"], parameter["name"])] = parameter
        return merged

    def compare_parameters(self, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameters/{key[0]}/{key[1]}"
            label = f"{key[0]} parameter {key[1]!r}"
            old, new = old_params.get(key), new_params.get(key)
            if new is None:
                self.add(location, "parameter_removed", True, f"{label} was removed")
                continue
            new_required = new.get("required") is True
            if old is None:
                state = "required" if new_required else "optional"
                self.add(location, "parameter_added", new_required, f"{state} {label} was added")
                continue
            old_required = old.get("required") is True
            if new_required and not old_required:
                self.add(location, "parameter_required_added", True, f"{label} is now required")
            elif old_required and not new_required:
                self.add(location, "parameter_required_removed", False, f"{label} is no longer required")
            self.compare_schema(old.get("schema"), new.get("schema"), location, request=True)

    def compare_request_body(self, old_op: Mapping, new_op: Mapping) -> None:
        if "requestBody" not in old_op and "requestBody" not in new_op:
            return
        old, _ = _resolve(self.base, old_op.get("requestBody"))
        new, _ = _resolve(self.candidate, new_op.get("requestBody"))
        new_required = new.get("required") is True
        if "requestBody" not in new_op:
            self.add("requestBody", "request_body_removed", True, "request body was removed")
            return
        if "requestBody" not in old_op:
            state = "required" if new_required else "optional"
            self.add("requestBody", "request_body_added", new_required, f"{state} request body was added")
            return
        if new_required and old.get("required") is not True:
            self.add("requestBody", "request_body_required_added", True, "request body is now required")
        self.compare_content(old, new, "requestBody", request=True)

    def compare_responses(self, old_op: Mapping, new_op: Mapping) -> None:
        old_responses = {str(code): value for code, value in _mapping(old_op.get("responses")).items()}
        new_responses = {str(code): value for code, value in _mapping(new_op.get("responses")).items()}
        for code in sorted(set(old_responses) | set(new_responses)):
            location = f"responses/{code}"
            if code not in new_responses:
                self.add(location, "response_removed", True, f"response {code} was removed")
            elif code not in old_responses:
                self.add(location, "response_added", False, f"response {code} was added")
            else:
                old, _ = _resolve(self.base, old_responses[code])
                new, _ = _resolve(self.candidate, new_responses[code])
                self.compare_content(old, new, location, request=False)

    def compare_content(self, old: Mapping, new: Mapping, location: str, *, request: bool) -> None:
        old_content, new_content = _mapping(old.get("content")), _mapping(new.get("content"))
        for media_type in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}/{media_type}"
            if media_type not in new_content:
                self.add(media_location, "media_type_removed", True, f"media type {media_type} was removed")
            elif media_type not in old_content:
                self.add(media_location, "media_type_added", False, f"media type {media_type} was added")
            else:
                old_schema = _mapping(old_content[media_type]).get("schema")
                new_schema = _mapping(new_content[media_type]).get("schema")
                self.compare_schema(old_schema, new_schema, media_location, request=request)

    def compare_schema(
        self,
        old_node: object,
        new_node: object,
        location: str,
        *,
        request: bool,
        visiting: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        old, old_ref = _resolve(self.base, old_node)
        new, new_ref = _resolve(self.candidate, new_node)
        if old_ref and new_ref:
            if (old_ref, new_ref) in visiting:
                return
            visiting = visiting | {(old_ref, new_ref)}

        if old.get("type") != new.get("type"):
            self.add(
                location, "type_changed", True,
                f"type changed from {old.get('type')!r} to {new.get('type')!r}",
            )
        self.compare_enum(old, new, location, request=request)

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required = set(old.get("required") or ())
        new_required = set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            prop_location = f"{location}/properties/{name}"
            if name not in new_props:
                self.add(prop_location, "property_removed", True, f"property {name!r} was removed")
            elif name not in old_props:
                required = request and name in new_required
                state = "required" if name in new_required else "optional"
                self.add(prop_location, "property_added", required, f"{state} property {name!r} was added")
            else:
                if name in new_required and name not in old_required:
                    self.add(prop_location, "required_added", request, f"property {name!r} is now required")
                elif name in old_required and name not in new_required:
                    self.add(
                        prop_location, "required_removed", not request,
                        f"property {name!r} is no longer required",
                    )
                self.compare_schema(
                    old_props[name], new_props[name], prop_location, request=request, visiting=visiting
                )

        if "items" in old and "items" in new:
            self.compare_schema(old["items"], new["items"], f"{location}/items", request=request, visiting=visiting)

    def compare_enum(self, old: Mapping, new: Mapping, location: str, *, request: bool) -> None:
        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is None and new_enum is None:
            return
        old_values = None if old_enum is None else {_canonical(value) for value in old_enum}
        new_values = None if new_enum is None else {_canonical(value) for value in new_enum}
        # A missing enum allows every value.
        narrowed = new_values is not None and (old_values is None or bool(old_values - new_values))
        widened = old_values is not None and (new_values is None or bool(new_values - old_values))
        if narrowed:
            dropped = "" if old_values is None else f": dropped {', '.join(sorted(old_values - new_values))}"
            self.add(location, "enum_narrowed", request, f"enum narrowed{dropped}")
        if widened:
            added = "" if new_values is None else f": added {', '.join(sorted(new_values - old_values))}"
            self.add(location, "enum_widened", not request, f"enum widened{added}")


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiff:
    """Compare ``base`` with ``candidate`` and classify every change.

    Args:
        base: The current OpenAPI 3.x document, parsed into a dict.
        candidate: The proposed document, in the same form.

    Returns:
        An :class:`OpenApiDiff` whose ``changes`` are sorted by path, method,
        location and kind, and whose ``has_breaking_changes`` is the gate
        verdict.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, document in (("base", base), ("candidate", candidate)):
        if not isinstance(document, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(document).__name__}")
    differ = _Differ(base, candidate)
    differ.compare_paths()
    changes = sorted(differ.changes, key=lambda c: (c.path, c.method, c.location, c.kind))
    return OpenApiDiff(tuple(changes))
