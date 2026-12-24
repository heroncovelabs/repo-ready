"""Compare two OpenAPI 3.x documents and flag breaking API changes.

Pure standard library.  :func:`diff_openapi` walks a base and a candidate
spec (already-parsed dicts) and returns an :class:`OpenApiDiffReport` with
one :class:`ChangeRecord` per difference and a ``has_breaking_changes``
verdict suitable for a CI gate.

The subset of OpenAPI that is compared:

* ``paths``: removed paths and operations are breaking, added ones are not.
* HTTP methods under each path (``get``, ``post``, ...).
* ``parameters`` (path-level and operation-level, keyed by ``in`` and
  ``name``): a removed parameter, a new required parameter or an existing
  parameter becoming required is breaking.  Parameter schemas are compared
  like request schemas.
* ``requestBody``: per media type, the schema is walked recursively through
  ``properties`` and ``items``.  Removed fields, newly required fields,
  narrowed enums and type changes are breaking; new optional fields and
  widened enums are not.
* ``responses``: removed status codes and media types are breaking.  Per
  media type, removed response properties, properties that stop being
  required, narrowed enums and type changes are breaking; added properties
  are not.

Local ``$ref`` pointers (``#/...``) are resolved against their own document;
a reference cycle stops the walk at the repeated schema.

Records are sorted by ``(path, method, location, kind)``, so the result
depends only on the documents' contents.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

__all__ = [
    "HTTP_METHODS",
    "ChangeRecord",
    "OpenApiDiffReport",
    "diff_openapi",
]

#: Operation keys recognised under a path item.
HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


@dataclass(frozen=True)
class ChangeRecord:
    """One difference between the base and candidate specs.

    ``method`` is the upper-case HTTP method, or ``""`` for a path-level
    change.  ``location`` pinpoints the change inside the operation, for
    example ``requestBody[application/json].address.city``.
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


def _resolve(spec: Mapping, node: object, seen: frozenset[str]) -> tuple[Mapping, frozenset[str]]:
    """Follow local ``$ref`` pointers, returning the target and refs visited."""
    node = _mapping(node)
    while isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if ref in seen or not ref.startswith("#/"):
            return {}, seen
        seen = seen | {ref}
        target: object = spec
        for token in ref[2:].split("/"):
            target = _mapping(target).get(token.replace("~1", "/").replace("~0", "~"))
        node = _mapping(target)
    return node, seen


class _Differ:
    def __init__(self, base: Mapping, candidate: Mapping) -> None:
        self.base = base
        self.candidate = candidate
        self.changes: list[ChangeRecord] = []

    def add(self, path: str, method: str, location: str, kind: str, breaking: bool, message: str) -> None:
        self.changes.append(ChangeRecord(path, method, location, kind, breaking, message))

    def diff(self) -> None:
        old_paths = _mapping(self.base.get("paths"))
        new_paths = _mapping(self.candidate.get("paths"))
        for path in sorted(set(old_paths) - set(new_paths)):
            self.add(path, "", "", "path_removed", True, f"path {path} was removed")
        for path in sorted(set(new_paths) - set(old_paths)):
            self.add(path, "", "", "path_added", False, f"path {path} was added")
        for path in sorted(set(old_paths) & set(new_paths)):
            self.diff_path(path, _mapping(old_paths[path]), _mapping(new_paths[path]))

    def diff_path(self, path: str, old_item: Mapping, new_item: Mapping) -> None:
        for name in HTTP_METHODS:
            method = name.upper()
            in_old, in_new = name in old_item, name in new_item
            if in_old and not in_new:
                self.add(path, method, "", "operation_removed", True, f"{method} {path} was removed")
            elif in_new and not in_old:
                self.add(path, method, "", "operation_added", False, f"{method} {path} was added")
            elif in_old and in_new:
                old_op, new_op = _mapping(old_item[name]), _mapping(new_item[name])
                self.diff_parameters(path, method, old_item, old_op, new_item, new_op)
                self.diff_request_body(path, method, old_op.get("requestBody"), new_op.get("requestBody"))
                self.diff_responses(path, method, _mapping(old_op.get("responses")), _mapping(new_op.get("responses")))

    def parameters(self, spec: Mapping, item: Mapping, operation: Mapping) -> dict[tuple[str, str], Mapping]:
        """Merge path-level and operation-level parameters; the operation wins."""
        merged: dict[tuple[str, str], Mapping] = {}
        for raw in [*(item.get("parameters") or ()), *(operation.get("parameters") or ())]:
            parameter, _ = _resolve(spec, raw, frozenset())
            if "name" in parameter:
                merged[(str(parameter.get("in", "")), str(parameter["name"]))] = parameter
        return merged

    def diff_parameters(
        self, path: str, method: str, old_item: Mapping, old_op: Mapping, new_item: Mapping, new_op: Mapping
    ) -> None:
        old_params = self.parameters(self.base, old_item, old_op)
        new_params = self.parameters(self.candidate, new_item, new_op)
        for key in sorted(set(old_params) | set(new_params)):
            location = f"parameters[{key[0]}:{key[1]}]"
            old, new = old_params.get(key), new_params.get(key)
            old_required = bool(old and (old.get("required") or key[0] == "path"))
            new_required = bool(new and (new.get("required") or key[0] == "path"))
            if new is None:
                self.add(path, method, location, "parameter_removed", True, f"parameter {key[1]!r} was removed")
            elif old is None:
                state = "required" if new_required else "optional"
                self.add(
                    path, method, location, "parameter_added", new_required,
                    f"{state} parameter {key[1]!r} was added",
                )
            else:
                if new_required and not old_required:
                    self.add(
                        path, method, location, "parameter_became_required", True,
                        f"parameter {key[1]!r} is now required",
                    )
                elif old_required and not new_required:
                    self.add(
                        path, method, location, "parameter_became_optional", False,
                        f"parameter {key[1]!r} is no longer required",
                    )
                self.diff_schema(path, method, location, old.get("schema"), new.get("schema"), "request")

    def diff_request_body(self, path: str, method: str, old_raw: object, new_raw: object) -> None:
        if old_raw is None and new_raw is None:
            return
        old_body, _ = _resolve(self.base, old_raw, frozenset())
        new_body, _ = _resolve(self.candidate, new_raw, frozenset())
        old_required, new_required = bool(old_body.get("required")), bool(new_body.get("required"))
        if new_raw is None:
            self.add(path, method, "requestBody", "request_body_removed", True, "request body was removed")
            return
        if old_raw is None:
            state = "required" if new_required else "optional"
            self.add(path, method, "requestBody", "request_body_added", new_required, f"{state} request body was added")
            return
        if new_required and not old_required:
            self.add(path, method, "requestBody", "request_body_became_required", True, "request body is now required")
        self.diff_content(path, method, "requestBody", old_body, new_body, "request")

    def diff_responses(self, path: str, method: str, old_responses: Mapping, new_responses: Mapping) -> None:
        old_codes = {str(code): code for code in old_responses}
        new_codes = {str(code): code for code in new_responses}
        for code in sorted(set(old_codes) | set(new_codes)):
            location = f"responses[{code}]"
            if code not in new_codes:
                self.add(path, method, location, "response_removed", True, f"response {code} was removed")
            elif code not in old_codes:
                self.add(path, method, location, "response_added", False, f"response {code} was added")
            else:
                old_response, _ = _resolve(self.base, old_responses[old_codes[code]], frozenset())
                new_response, _ = _resolve(self.candidate, new_responses[new_codes[code]], frozenset())
                self.diff_content(path, method, location, old_response, new_response, "response")

    def diff_content(
        self, path: str, method: str, location: str, old_owner: Mapping, new_owner: Mapping, direction: str
    ) -> None:
        old_content = _mapping(old_owner.get("content"))
        new_content = _mapping(new_owner.get("content"))
        for media in sorted(set(old_content) | set(new_content)):
            media_location = f"{location}[{media}]"
            if media not in new_content:
                self.add(path, method, media_location, "media_type_removed", True, f"media type {media} was removed")
            elif media not in old_content:
                self.add(path, method, media_location, "media_type_added", False, f"media type {media} was added")
            else:
                self.diff_schema(
                    path, method, media_location,
                    _mapping(old_content[media]).get("schema"), _mapping(new_content[media]).get("schema"),
                    direction,
                )

    def diff_schema(
        self, path: str, method: str, location: str, old_raw: object, new_raw: object, direction: str
    ) -> None:
        self.walk_schema(path, method, location, old_raw, new_raw, direction, frozenset(), frozenset())

    def walk_schema(
        self,
        path: str,
        method: str,
        location: str,
        old_raw: object,
        new_raw: object,
        direction: str,
        old_seen: frozenset[str],
        new_seen: frozenset[str],
    ) -> None:
        old, old_seen = _resolve(self.base, old_raw, old_seen)
        new, new_seen = _resolve(self.candidate, new_raw, new_seen)
        if not old or not new:
            return
        request = direction == "request"

        if "type" in old and "type" in new and old["type"] != new["type"]:
            self.add(
                path, method, location, "type_changed", True,
                f"{location} type changed from {old['type']!r} to {new['type']!r}",
            )

        old_enum, new_enum = old.get("enum"), new.get("enum")
        if old_enum is not None or new_enum is not None:
            old_values = None if old_enum is None else {repr(value) for value in old_enum}
            new_values = None if new_enum is None else {repr(value) for value in new_enum}
            if new_values is not None and (old_values is None or old_values - new_values):
                dropped = sorted(old_values - new_values) if old_values is not None else []
                detail = f"dropped {', '.join(dropped)}" if dropped else "is now restricted to an enum"
                self.add(path, method, location, "enum_narrowed", True, f"{location} enum {detail}")
            if old_values is not None and (new_values is None or new_values - old_values):
                added = sorted(new_values - old_values) if new_values is not None else []
                detail = f"added {', '.join(added)}" if added else "is no longer restricted"
                self.add(path, method, location, "enum_widened", False, f"{location} enum {detail}")

        old_props, new_props = _mapping(old.get("properties")), _mapping(new.get("properties"))
        old_required, new_required = set(old.get("required") or ()), set(new.get("required") or ())
        for name in sorted(set(old_props) | set(new_props)):
            field = f"{location}.{name}"
            if name not in new_props:
                self.add(path, method, field, "field_removed", True, f"{direction} field {field} was removed")
            elif name not in old_props:
                required = name in new_required
                state = "required" if required else "optional"
                self.add(
                    path, method, field, "field_added", request and required,
                    f"{state} {direction} field {field} was added",
                )
            else:
                if name in new_required and name not in old_required:
                    self.add(
                        path, method, field, "field_became_required", request,
                        f"{direction} field {field} is now required",
                    )
                elif name in old_required and name not in new_required:
                    self.add(
                        path, method, field, "field_became_optional", not request,
                        f"{direction} field {field} is no longer required",
                    )
                self.walk_schema(
                    path, method, field, old_props[name], new_props[name], direction, old_seen, new_seen
                )

        if "items" in old and "items" in new:
            self.walk_schema(
                path, method, f"{location}[]", old["items"], new["items"], direction, old_seen, new_seen
            )


def _sort_key(change: ChangeRecord) -> tuple[str, str, str, str]:
    return (change.path, change.method, change.location, change.kind)


def diff_openapi(base: Mapping, candidate: Mapping) -> OpenApiDiffReport:
    """Compare ``candidate`` against ``base`` and classify every change.

    Args:
        base: The currently published OpenAPI 3.x document, as a dict.
        candidate: The proposed OpenAPI 3.x document, as a dict.

    Returns:
        A report whose ``changes`` are sorted by path, method, location and
        kind, and whose ``has_breaking_changes`` is ``True`` when any change
        may break existing clients.

    Raises:
        TypeError: When either document is not a mapping.
    """
    for label, spec in (("base", base), ("candidate", candidate)):
        if not isinstance(spec, Mapping):
            raise TypeError(f"{label} must be a mapping, got {type(spec).__name__}")
    differ = _Differ(base, candidate)
    differ.diff()
    return OpenApiDiffReport(tuple(sorted(differ.changes, key=_sort_key)))
