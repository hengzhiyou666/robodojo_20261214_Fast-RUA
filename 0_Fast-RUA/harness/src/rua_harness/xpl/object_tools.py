"""Object-level function calls for the managed RGB policy.

ObjectTools(session, dispatch=None).schemas() exposes the accepted arguments. call(name, arguments)
returns a JSON string and dispatches observations through the session's picture
callback. IDs refer to measured Things within this session, never mask indices.
User-correctable errors raise CallFailed. Episode termination propagates as Stop.
"""
from __future__ import annotations

from copy import deepcopy
import json
from math import dist, isfinite

import numpy as np

from ..kernel.host import CallFailed
from ..robot.results import Thing
from ..runtime.task_constraints import parse_lift_height
from .scene_review import SceneReview


_FIELDS = {
    "arm": {"type": "string", "enum": ["left", "right"]},
    "text": {"type": "string", "description": "Object noun phrase."},
    "query": {"type": "string", "description": "Optional noun phrase. Omit to repeat recent searches."},
    "object_id": {"type": "integer", "minimum": 1},
    "source_id": {"type": "integer", "minimum": 1},
    "destination_id": {"type": "integer", "minimum": 1, "description": "ID of the support."},
    "target_id": {"type": "integer", "minimum": 1},
    "relation": {"type": "string", "enum": ["on", "inside", "slot", "beside", "aligned", "hang"],
                 "description": "on by default. slot requires a visible opening and floor. "
                                "aligned matches long axes on top. beside uses clear adjacent table space."},
    "orientation": {"type": "string", "enum": ["auto", "preserve", "upright", "align"],
                    "description": "Preserve the current rotation, keep an upright source upright, "
                                   "or align measured long axes."},
    "features": {"type": "boolean", "description": "Request a local depth estimate of axis and opening."},
    "wait_steps": {"type": "integer", "minimum": 1, "maximum": 50,
                   "description": "Advance this many control steps while holding still. Omit for no wait."},
    "mode": {"type": "string", "enum": ["push", "press", "tap"]},
    "direction": {"type": "string", "enum": ["x+", "x-", "y+", "y-", "down"]},
    "distance_m": {"type": "number", "exclusiveMinimum": 0, "maximum": .03,
                   "description": "Maximum travel from surface in metres. push <= .03, press <= .008, tap <= .004."},
    "lift_height_m": {"type": "number", "exclusiveMinimum": 0,
                      "description": "Minimum upward travel from the grasp in metres. Omit for the planned lift."},
    "grasp_mode": {"type": "string", "enum": ["auto", "rim", "pinch"], "default": "auto",
                   "description": "Confirm a visibly open interior for rim or auto on wide round objects. "
                                  "Use pinch for compact objects."},
    "action": {"type": "string", "enum": ["inspect", "open", "home", "release_here"]},
    "confirm": {"type": "boolean", "default": False},
    "needs_correction": {"type": "boolean", "default": False,
                         "description": "Only after observing a failed placement. Reopen the group for repair."},
}


_AUTO_ARM = {"type": "string", "enum": ["auto", "left", "right"], "default": "auto",
             "description": "Prefer auto to select a free arm using source and path geometry."}


def _function(name, description, required=(), optional=()):
    fields = {key: _FIELDS[key] for key in (*required, *optional)}
    if "arm" in optional:
        fields["arm"] = _AUTO_ARM
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "required": list(required),
                       "properties": fields,
                       "additionalProperties": False}}}


_FUNCTIONS = [
    _function("find_objects", "Find and measure visible instances. Use returned object IDs for actions.",
              ("text",)),
    _function("scan_scene", "Move empty hands out of the head view where possible, then search and "
              "return current object IDs and a labeled image. Use when arms obscure the scene.",
              optional=("query",)),
    _function("pick_and_place", "Transfer a measured object onto a different support. Remeasures the "
              "support, plans an oblique grasp, lifts, places and retreats. Check the result.",
              ("source_id", "destination_id"), ("arm", "grasp_mode", "relation", "orientation")),
    _function("inspect_object", "Use a free wrist for a close oblique view and measure again.",
              ("object_id",), ("arm", "features")),
    _function("measure_object", "Measure position, size and top in metres. Repeated failed reads can trigger one oblique inspection.", ("object_id",), ("features",)),
    _function("observe_scene", "Read head and wrist views. Waiting consumes the episode budget.",
              optional=("wait_steps",)),
    _function("contact_move", "Short empty-hand push along a table axis, or press/tap down. Check effect visually.",
              ("target_id", "arm", "mode", "direction", "distance_m")),
    _function("align_and_insert", "Fit a held object into a measured upward slot, release and retreat. Verify afterwards.",
              ("destination_id", "arm"), ("orientation",)),
    _function("pick_object", "Grasp and lift for inspection. Supply a support to preplan placement.",
              ("source_id",), ("arm", "destination_id", "grasp_mode", "lift_height_m", "relation", "orientation")),
    _function("verify_grasp", "Check gripper feedback and inspect views after lifting.", ("arm",)),
    _function("place_object", "Place an active grasp. Omit destination_id to reuse its measured goal.",
              ("arm",), ("destination_id", "relation", "orientation")),
    _function("verify_placement", "Inspect the target after placement and remeasure its visible top.",
              ("destination_id",), ("needs_correction", "source_id", "relation")),
    _function("recover", "Inspect a hand, open an empty gripper after a miss, or return a free arm home. "
              "For an interrupted grasp, "
              "release_here requires a safe support below, visual inspection and confirm=true.",
              ("arm", "action"), ("confirm",)),
]
_PARAMS = {item["function"]["name"]: item["function"]["parameters"] for item in _FUNCTIONS}


def _validate(name, arguments):
    spec = _PARAMS.get(name) if isinstance(name, str) else None
    if spec is None or not isinstance(arguments, dict):
        raise CallFailed("ValueError", "Select an object tool and pass a JSON object.")
    missing = set(spec["required"]) - arguments.keys()
    if missing or arguments.keys() - spec["properties"].keys():
        raise CallFailed("ValueError", f"{name} requires {spec['required']}. "
                         f"Allowed fields: {list(spec['properties'])}.")
    args = dict(arguments)
    for key, value in args.items():
        field = spec["properties"][key]
        if field["type"] == "integer":
            # Some chat templates transmit numeric function arguments as strings.
            if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 12:
                value = args[key] = int(value)
            if key == "wait_steps" and (type(value) is not int or not 1 <= value <= field["maximum"]):
                raise CallFailed("ValueError", "Use 1 to 50 wait_steps, or omit to read immediately.")
            if type(value) is not int or value < 1:
                raise CallFailed("ValueError", f"Use a positive measured {key} from find_objects.")
        elif key in ("lift_height_m", "distance_m"):
            try:
                args[key] = parse_lift_height(value)
            except ValueError as exc:
                raise CallFailed("ValueError", str(exc).replace("lift_height_m", key)) from None
        elif field["type"] == "boolean":
            if isinstance(value, str) and value.lower() in ("true", "false"):
                value = args[key] = value.lower() == "true"
            if type(value) is not bool:
                raise CallFailed("ValueError", f"{key} must be a boolean.")
        elif not isinstance(value, str) or not value.strip() or ("enum" in field and value not in field["enum"]):
            raise CallFailed("ValueError", f"Invalid {key}. Expected {field.get('enum', 'non-empty text')}.")
    if "source_id" in args and args["source_id"] == args.get("destination_id"):
        raise CallFailed("ValueError", "Select distinct source_id and destination_id.")
    if name == "contact_move":
        limit = {"push": .03, "press": .008, "tap": .004}[args["mode"]]
        if args["distance_m"] > limit or (args["mode"] == "push") == (args["direction"] == "down"):
            raise CallFailed("ValueError", "Use a horizontal push or downward press/tap within its travel limit.")
    if name == "pick_object" and "destination_id" not in args and ("relation" in args or "orientation" in args):
        raise CallFailed("ValueError", "Supply destination_id to preplan a particular placement.")
    return args


def _describe(obj: Thing):
    # Scene warnings may contain Python-only recovery instructions. Keep the
    # observed uncertainty while naming the operations available in this API.
    warning = obj.warning
    if warning and "robot." in warning:
        warning = warning.split("robot.", 1)[0].rsplit(" - ", 1)[0].partition(": check with")[0]
        warning = warning.rstrip(" .,") + ". Use inspect_object for a fresh view."
    error = obj.err_mm if obj.err_mm is not None and isfinite(obj.err_mm) else None
    return dict(object_id=obj.id, center_m=obj.center_xyz, size_m=obj.size, top_m=obj.top,
                support_z_m=obj.on_z if obj.on_z is not None and isfinite(obj.on_z) else None, frame=obj.seq,
                on=obj.on, views=obj.views, err_mm=error, warning=warning)


def _number(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unexpected object tool result {type(value).__name__}")


class ObjectTools:
    def __init__(self, session, dispatch=None):
        # The model server only reads schemas and has no vision dependencies.
        from .arm_selector import ArmSelector

        self.session = session
        self.dispatch = dispatch or session.dispatch
        self.selector = ArmSelector(session)
        self.review = SceneReview(session.host)
        self._ambiguous = self.review.ambiguous

    @staticmethod
    def schemas() -> list[dict]:
        return deepcopy(_FUNCTIONS)

    @staticmethod
    def matching_names(arguments: dict) -> list[str]:
        """Match the complete argument object, including types and required fields."""
        matches = []
        for name in _PARAMS:
            try:
                _validate(name, arguments)
            except CallFailed:
                continue
            matches.append(name)
        return matches

    def call(self, name: str, arguments: dict) -> str:
        result = self._run(name, **_validate(name, arguments))
        return json.dumps(result, default=_number, allow_nan=False, separators=(",", ":"))

    def _dispatch(self, name, *args, **kwargs):
        return self.dispatch(name, args, kwargs)

    def _current(self, obj):
        snap = self.session.host.snap
        return (obj.found and obj.seq == snap.seq and obj.step == snap.step
                and obj.center_xyz is not None and obj.size is not None and obj.top is not None
                and all(mask.seq == snap.seq and (cam not in obj.frame_ids or obj.frame_ids[cam] == mask.frame_id)
                        for cam, mask in obj.masks.items())
                and all(map(isfinite, (*obj.center, *obj.size, obj.top))) and min(obj.size) > 0)

    def _object(self, key, *, refresh=False):
        if key in self._ambiguous:
            raise CallFailed("NotFound", f"Ambiguous object_id {key}. Reselect it with find_objects.")
        previous = next((o for o in self.session.host._things() if o.id == key), None)
        if previous is None:
            raise CallFailed("NotFound", f"Unknown object_id {key}. Use find_objects.")
        if not refresh and key not in self.review.missing_ids and self._current(previous):
            return previous
        try:
            obj = self._dispatch("measure", previous)
        except CallFailed:
            self.review.lost(previous)
            raise
        if not self._current(obj):
            self.review.lost(previous)
            raise CallFailed("NotFound", f"No current measurement of {key}. Its last position is search-only. "
                             "Use find_objects or scan_scene to reacquire it.")
        # Tracking may fall back to the nearest instance of the same label.
        # Require explicit reselection rather than silently moving to a neighbour.
        if (obj.id != key or not self.review.consistent(obj) or (
                previous.found and previous.center_xyz is not None and previous.size
                and dist(previous.center[:2], obj.center[:2]) > max(previous.size[:2]) / 2)):
            # Scene.measure already updated its cache. Retrying the same ID must
            # not bypass the identity check via the current-observation path.
            self._ambiguous.add(key)
            raise CallFailed("NotFound", f"Object {key} moved or is ambiguous. Check find_objects.")
        self.review.recovered(key)
        return obj

    def _find(self, text, *, remember=True, overlay=True):
        if remember:
            self.review.searched(text.strip())
        objects = {}
        disputed = set()
        missed = 0
        for mask in self._dispatch("find", "head", text.strip()):
            try:
                obj = self._dispatch("measure", mask)
            except CallFailed as exc:
                if exc.kind != "NotFound":
                    raise
                missed += 1
                continue
            if obj.id > 0 and self._current(obj):
                if not self.review.consistent(obj):
                    disputed.add(obj.id)
                    missed += 1
                    continue
                if obj.id in objects:
                    disputed.add(obj.id)
                    missed += 1
                objects[obj.id] = obj
            else:
                if obj.id > 0:
                    previous = next((o for o in self.session.host._things() if o.id == obj.id), obj)
                    self.review.lost(previous)
                    if obj.id in objects:
                        disputed.add(obj.id)
                missed += 1
        for key in disputed:
            if objects.pop(key, None) is not None:
                missed += 1
        self._ambiguous.update(disputed)
        if objects:
            if overlay:
                self._dispatch("look", "head", masks=list(objects.values()))
            self._ambiguous.difference_update(objects)
            for key in objects:
                self.review.recovered(key)
        return dict(objects=[_describe(obj) for obj in objects.values()], unmeasured=missed)

    def scan_scene(self, query=None):
        from .scene_scan import scan_scene

        if query is not None:
            query = _validate("scan_scene", {"query": query})["query"].strip()
        return scan_scene(self, query)

    def _measurement(self, object_id, features):
        obj = self._object(object_id, refresh=True)
        result = _describe(obj)
        if features:
            from .placement import describe_features
            result["features"] = describe_features(self.session.host, obj)
        return result

    def _run(self, name, *, arm=None, object_id=None, source_id=None, destination_id=None,
             grasp_mode="auto", lift_height_m=None, text=None, query=None, action=None, confirm=False,
             needs_correction=False, features=False, wait_steps=None, relation=None, orientation=None,
             target_id=None, mode=None, direction=None, distance_m=None):
        if name == "find_objects":
            return self._find(text)
        if name == "scan_scene":
            return self.scan_scene(query)
        if name == "observe_scene":
            before = self.session.host.snap.step
            if wait_steps is not None:
                limit = getattr(self.session.host.snap, "step_limit", None)
                if limit is not None and before is not None and before + wait_steps >= limit:
                    raise CallFailed("NotExecuted", "Not enough steps to wait and observe.")
                self._dispatch("wait", wait_steps)
            self._dispatch("look", "all", tile=True)
            return dict(status="views_attached", before_step=before, step=self.session.host.snap.step)
        if name == "contact_move":
            from .contact_move import contact_move
            return contact_move(self, target_id=target_id, arm=arm, mode=mode,
                                direction=direction, distance_m=distance_m)
        if name == "measure_object":
            return self._measurement(object_id, features)
        if name == "inspect_object":
            source = self._object(object_id)
            if arm in (None, "auto"):
                arm = self.selector.select(source, inspect=True)
            view = self._dispatch("side_view", arm, source)
            return dict(view=view, object=self._measurement(object_id, features))
        if name == "verify_placement":
            from .verify_relation import verify_relation
            self._dispatch("look", "all", tile=True)
            support = self._object(destination_id, refresh=True)
            return dict(support=_describe(support),
                        **verify_relation(self, support, relation=relation, source_id=source_id),
                        needs_correction=needs_correction,
                        status="Inspect the views for alignment and stability. Height alone is insufficient.")
        if name in ("pick_object", "pick_and_place", "place_object", "align_and_insert"):
            destination = self._object(destination_id) if destination_id is not None else None
            placement = {}
            if name == "align_and_insert":
                relation = "slot"
            if relation:
                placement["relation"] = relation
            if orientation:
                placement["orientation"] = orientation
            if name in ("place_object", "align_and_insert"):
                return self._dispatch("place", arm, destination, **placement)
            source = self._object(source_id)
            if destination is not None:
                from ..runtime.context_manager.progress_guard import same_outline
                from ..runtime.tool_feedback import DISTINCT_TARGETS
                if same_outline(source, destination):
                    raise CallFailed("NotExecuted", DISTINCT_TARGETS)
            options = dict(grasp_mode=grasp_mode)
            if lift_height_m is not None:
                options["lift_height_m"] = lift_height_m
            if arm in (None, "auto"):
                arm = self.selector.select(source, destination, **options)
            return self._dispatch(name, arm, source, destination, **options, **placement)
        if name == "recover" and action == "release_here":
            if not confirm:
                raise CallFailed("NotExecuted", "Inspect the support and set confirm=true for release_here.")
            return self._dispatch("release_here", arm, confirm=True)
        if name == "recover" and action in ("open", "home"):
            if self._dispatch("state").arms[arm].holding is not False:
                raise CallFailed("NotExecuted", "Only a free arm can open or return home. Inspect the load.")
            if action == "open":
                self._dispatch("gripper", arm, "open")
            else:
                from .return_home import return_arm_home
                return_arm_home(self.session, self.dispatch, arm)
        self._dispatch("look", ["head", f"{arm}_wrist"], tile=True)
        hand = self._dispatch("state").arms[arm]
        return dict(arm=arm, holding_estimate=hand.holding, opening=hand.gripper,
                    home_distance_m=hand.home_dist_m, home_turn_deg=hand.home_turn_deg,
                    status="Check the attached views before moving.")
